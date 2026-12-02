"""Audio capture (arecord + energy VAD), playback, and synthesized chimes."""

from __future__ import annotations

import collections
import math
import os
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path
from typing import Callable

import numpy as np


class AudioCaptureError(RuntimeError):
    """Raised when microphone recording fails."""


class AudioPlaybackError(RuntimeError):
    """Raised when audio playback fails."""


def compute_rms(pcm_s16le: bytes) -> float:
    """Compute normalized RMS amplitude in [0.0, 1.0] for 16-bit signed PCM."""
    if not pcm_s16le:
        return 0.0
    samples = np.frombuffer(pcm_s16le, dtype=np.int16).astype(np.float32)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)) / 32768.0)


def pcm_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert 16-bit signed mono PCM bytes into float32 array in [-1.0, 1.0]."""
    if not pcm_bytes:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0


def _build_chime_wav(tones: list[tuple[float, float]], sample_rate: int = 16000, volume: float = 0.25) -> bytes:
    """Synthesize a gentle sine-wave chime into WAV bytes."""
    frames: list[np.ndarray] = []
    for freq, duration in tones:
        n = max(1, int(sample_rate * duration))
        t = np.linspace(0.0, duration, n, endpoint=False, dtype=np.float32)
        wave_data = np.sin(2.0 * math.pi * freq * t)
        # Apply smooth fade-in / fade-out to avoid audio pops
        fade_len = max(1, min(n // 5, int(sample_rate * 0.015)))
        envelope = np.ones(n, dtype=np.float32)
        envelope[:fade_len] = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        envelope[-fade_len:] = np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
        frames.append(wave_data * envelope * volume)

    audio = np.concatenate(frames) if frames else np.zeros(1, dtype=np.float32)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        return Path(tmp_path).read_bytes()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


class AudioRecorder:
    """Records 16kHz mono audio via `arecord` with energy-based VAD."""

    def __init__(
        self,
        sample_rate: int = 16000,
        input_device: str | None = None,
        vad_threshold: float | None = None,
        silence_duration: float = 1.2,
        min_speech_duration: float = 0.25,
        pre_roll_seconds: float = 0.45,
        chunk_ms: int = 50,
    ) -> None:
        self.sample_rate = sample_rate
        self.input_device = input_device
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration
        self.min_speech_duration = min_speech_duration
        self.pre_roll_seconds = pre_roll_seconds
        self.chunk_ms = chunk_ms
        self.chunk_samples = int(sample_rate * chunk_ms / 1000)
        self.chunk_bytes = self.chunk_samples * 2  # S16_LE mono

    def _arecord_cmd(self) -> list[str]:
        if not shutil.which("arecord"):
            raise AudioCaptureError("`arecord` not found. Please install `alsa-utils`.")
        cmd = [
            "arecord",
            "-q",
            "-f",
            "S16_LE",
            "-r",
            str(self.sample_rate),
            "-c",
            "1",
            "-t",
            "raw",
        ]
        if self.input_device:
            cmd.extend(["-D", self.input_device])
        return cmd

    def _spawn_arecord(self) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            self._arecord_cmd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    @staticmethod
    def _stop_proc(proc: subprocess.Popen[bytes]) -> str:
        err_text = ""
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1.5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1.5)
        if proc.stderr is not None:
            try:
                err_text = proc.stderr.read().decode("utf-8", errors="replace").strip()
            except Exception:
                pass
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass
        return err_text

    def _read_exact(self, proc: subprocess.Popen[bytes], nbytes: int) -> bytes:
        assert proc.stdout is not None
        buf = bytearray()
        while len(buf) < nbytes:
            chunk = proc.stdout.read(nbytes - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        return bytes(buf)

    def calibrate_noise_floor(self, seconds: float = 0.6) -> float:
        """Sample ambient noise and return an adaptive RMS speech threshold."""
        if self.vad_threshold is not None:
            return self.vad_threshold

        proc = self._spawn_arecord()
        num_chunks = max(4, int(seconds * 1000 / self.chunk_ms))
        rms_values: list[float] = []
        try:
            for _ in range(num_chunks):
                data = self._read_exact(proc, self.chunk_bytes)
                if len(data) < self.chunk_bytes:
                    break
                rms_values.append(compute_rms(data))
        finally:
            err = self._stop_proc(proc)

        if not rms_values:
            hint = f" (device={self.input_device!r})" if self.input_device else ""
            raise AudioCaptureError(
                f"Failed to read audio from microphone{hint}. {err or 'Check `--list-devices` or `--input-device`.'}"
            )

        ambient = float(np.median(rms_values))
        threshold = max(0.015, min(0.18, ambient * 2.6 + 0.01))
        self.vad_threshold = threshold
        return threshold

    def record_utterance(
        self,
        max_seconds: float = 12.0,
        wait_timeout: float | None = None,
        stop_event: threading.Event | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Listen for speech and return float32 audio once silence follows.

        Returns None if interrupted by stop_event, timed out waiting for speech,
        or audio was too brief to be speech.
        """
        threshold = self.vad_threshold if self.vad_threshold is not None else self.calibrate_noise_floor()
        pre_roll_chunks = max(1, int(self.pre_roll_seconds * 1000 / self.chunk_ms))
        silence_chunks_needed = max(2, int(self.silence_duration * 1000 / self.chunk_ms))
        min_speech_chunks = max(1, int(self.min_speech_duration * 1000 / self.chunk_ms))
        max_speech_chunks = max(min_speech_chunks + 1, int(max_seconds * 1000 / self.chunk_ms))
        max_wait_chunks = int(wait_timeout * 1000 / self.chunk_ms) if wait_timeout else None

        pre_roll: collections.deque[bytes] = collections.deque(maxlen=pre_roll_chunks)
        captured: list[bytes] = []
        speaking = False
        speech_chunks = 0
        voiced_chunks = 0
        silent_chunks = 0
        waited_chunks = 0

        proc = self._spawn_arecord()
        try:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None

                data = self._read_exact(proc, self.chunk_bytes)
                if len(data) < self.chunk_bytes:
                    err = self._stop_proc(proc)
                    if stop_event is not None and stop_event.is_set():
                        return None
                    raise AudioCaptureError(
                        f"Microphone stream ended unexpectedly. {err or 'Check `--list-devices` or `--input-device`.'}"
                    )

                rms = compute_rms(data)

                if not speaking:
                    pre_roll.append(data)
                    if rms >= threshold:
                        speaking = True
                        captured.extend(pre_roll)
                        speech_chunks = 1
                        voiced_chunks = 1
                        silent_chunks = 0
                        if on_speech_start is not None:
                            on_speech_start()
                    else:
                        waited_chunks += 1
                        if max_wait_chunks is not None and waited_chunks >= max_wait_chunks:
                            return None
                else:
                    captured.append(data)
                    speech_chunks += 1
                    if rms >= threshold * 0.75:
                        voiced_chunks += 1
                        silent_chunks = 0
                    else:
                        silent_chunks += 1

                    if silent_chunks >= silence_chunks_needed or speech_chunks >= max_speech_chunks:
                        break
        finally:
            self._stop_proc(proc)

        if voiced_chunks < min_speech_chunks:
            return None

        return pcm_bytes_to_float32(b"".join(captured))

    def record_until_stop(
        self,
        stop_event: threading.Event,
        max_seconds: float = 30.0,
    ) -> np.ndarray:
        """Record continuously until stop_event is set or max_seconds elapses."""
        max_chunks = max(1, int(max_seconds * 1000 / self.chunk_ms))
        captured: list[bytes] = []
        proc = self._spawn_arecord()
        try:
            for _ in range(max_chunks):
                if stop_event.is_set():
                    break
                data = self._read_exact(proc, self.chunk_bytes)
                if len(data) < self.chunk_bytes:
                    err = self._stop_proc(proc)
                    if not captured:
                        raise AudioCaptureError(
                            f"Failed to record audio. {err or 'Check `--list-devices` or `--input-device`.'}"
                        )
                    break
                captured.append(data)
        finally:
            self._stop_proc(proc)
        return pcm_bytes_to_float32(b"".join(captured))


class AudioPlayer:
    """Plays MP3/WAV audio using system audio tools with ALSA device support."""

    def __init__(self, output_device: str | None = None) -> None:
        self.output_device = output_device
        self._chime_cache: dict[str, bytes] = {}

    def play_file(self, path: str | Path) -> None:
        """Play an MP3 or WAV file synchronously."""
        file_path = str(path)
        suffix = Path(file_path).suffix.lower()

        if self.output_device:
            self._play_via_alsa(file_path, suffix, self.output_device)
            return

        if suffix == ".wav" and shutil.which("aplay"):
            res = subprocess.run(["aplay", "-q", file_path], capture_output=True, text=True)
            if res.returncode == 0:
                return

        if shutil.which("ffplay"):
            res = subprocess.run(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", file_path],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return

        if shutil.which("mpv"):
            res = subprocess.run(
                ["mpv", "--no-video", "--really-quiet", file_path],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return

        if shutil.which("pw-play"):
            res = subprocess.run(["pw-play", file_path], capture_output=True, text=True)
            if res.returncode == 0:
                return

        if shutil.which("ffmpeg") and shutil.which("aplay"):
            self._play_via_alsa(file_path, suffix, None)
            return

        raise AudioPlaybackError(
            "No working audio player found. Install `ffmpeg` (ffplay), `mpv`, or `alsa-utils` (aplay)."
        )

    @staticmethod
    def _play_via_alsa(file_path: str, suffix: str, device: str | None) -> None:
        if not shutil.which("aplay"):
            raise AudioPlaybackError("`aplay` is required when using an ALSA output device.")

        aplay_cmd = ["aplay", "-q"]
        if device:
            aplay_cmd.extend(["-D", device])

        if suffix == ".wav":
            res = subprocess.run([*aplay_cmd, file_path], capture_output=True, text=True)
            if res.returncode != 0:
                raise AudioPlaybackError(f"aplay failed: {res.stderr.strip()}")
            return

        if not shutil.which("ffmpeg"):
            raise AudioPlaybackError("`ffmpeg` is required to decode MP3 for ALSA playback.")

        ffmpeg_proc = subprocess.Popen(
            ["ffmpeg", "-loglevel", "error", "-i", file_path, "-f", "wav", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        aplay_proc = subprocess.Popen(
            aplay_cmd,
            stdin=ffmpeg_proc.stdout,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert ffmpeg_proc.stdout is not None
        ffmpeg_proc.stdout.close()
        _, aplay_err = aplay_proc.communicate()
        _, ffmpeg_err = ffmpeg_proc.communicate()
        if aplay_proc.returncode != 0:
            raise AudioPlaybackError(
                f"ALSA playback failed: {aplay_err.decode('utf-8', errors='replace').strip()}"
            )
        if ffmpeg_proc.returncode != 0:
            raise AudioPlaybackError(
                f"ffmpeg decode failed: {ffmpeg_err.decode('utf-8', errors='replace').strip()}"
            )

    def play_chime(self, kind: str = "wake") -> None:
        """Play a short non-intrusive feedback chime."""
        if kind not in self._chime_cache:
            if kind == "wake":
                tones = [(880.0, 0.08), (1174.66, 0.11)]
            elif kind == "done":
                tones = [(783.99, 0.09)]
            else:
                tones = [(523.25, 0.09), (392.0, 0.12)]
            self._chime_cache[kind] = _build_chime_wav(tones)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(self._chime_cache[kind])
            tmp_path = tmp.name
        try:
            self.play_file(tmp_path)
        except AudioPlaybackError:
            # Chime failure shouldn't crash the assistant
            pass
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def list_audio_devices() -> str:
    """Return a diagnostic summary of ALSA and PipeWire audio devices."""
    sections: list[str] = []
    for title, cmd in (
        ("ALSA Capture Devices (arecord -l)", ["arecord", "-l"]),
        ("ALSA Playback Devices (aplay -l)", ["aplay", "-l"]),
        ("PipeWire Status (wpctl status)", ["wpctl", "status"]),
    ):
        if not shutil.which(cmd[0]):
            continue
        res = subprocess.run(cmd, capture_output=True, text=True)
        body = (res.stdout or res.stderr).strip()
        if body:
            sections.append(f"=== {title} ===\n{body}")
    return "\n\n".join(sections) if sections else "No audio diagnostic tools found."
