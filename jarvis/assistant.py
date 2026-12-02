"""Main Jarvis assistant orchestrating wake word, STT, agy, and edge-tts."""

from __future__ import annotations

import queue
import sys
import threading
from typing import Callable

from jarvis.agy_client import AgyClient, AgyError
from jarvis.audio import AudioCaptureError, AudioPlaybackError, AudioPlayer, AudioRecorder
from jarvis.config import JarvisConfig
from jarvis.stt import WhisperSTT, extract_wake_command, is_exit_command, is_reset_command
from jarvis.tts import EdgeTTS, is_primarily_chinese


class _ExitRequested(Exception):
    """Internal signal to exit the interactive loop cleanly."""


class JarvisAssistant:
    """Coordinates voice/text input, agy responses, and edge-tts output."""

    def __init__(self, config: JarvisConfig) -> None:
        self.config = config
        self.player = AudioPlayer(output_device=config.output_device)
        self.tts = EdgeTTS(
            en_voice=config.en_voice,
            zh_voice=config.zh_voice,
            force_voice=config.force_voice,
            rate=config.tts_rate,
            pitch=config.tts_pitch,
            player=self.player,
        )
        self.agy = AgyClient(
            agy_bin=config.agy_bin,
            model=config.agy_model,
            effort=config.agy_effort,
            workdir=config.agy_workdir,
            timeout=config.agy_timeout,
            keep_context=config.agy_keep_context,
            auto_approve=config.agy_auto_approve,
            voice_style_prompt=config.voice_style_prompt,
        )
        self.recorder = AudioRecorder(
            sample_rate=config.sample_rate,
            input_device=config.input_device,
            vad_threshold=config.vad_threshold,
            silence_duration=config.silence_duration,
            min_speech_duration=config.min_speech_duration,
            pre_roll_seconds=config.pre_roll_seconds,
        )
        self.stt = WhisperSTT(
            model_size=config.whisper_model,
            device=config.whisper_device,
            compute_type=config.whisper_compute_type,
            language=config.stt_language,
        )

    def _say(self, text: str, *, clean_markdown: bool = True) -> None:
        if self.config.mute or not text.strip():
            return
        try:
            used_voice = self.tts.speak(text, clean_markdown=clean_markdown)
            if self.config.verbose and used_voice:
                print(f"[TTS] Spoke with {used_voice}")
        except AudioPlaybackError as exc:
            print(f"[Audio Warning] {exc}", file=sys.stderr)
        except Exception as exc:
            print(f"[TTS Warning] edge-tts failed: {exc}", file=sys.stderr)

    def _chime(self, kind: str) -> None:
        if self.config.play_chime and not self.config.mute:
            self.player.play_chime(kind)

    def _handle_slash_command(self, line: str) -> bool:
        """Handle interactive slash commands. Returns True if handled."""
        cmd = line.strip().lower()
        if cmd in ("/quit", "/exit", "quit", "exit"):
            raise _ExitRequested()

        if cmd == "/reset":
            self.agy.reset()
            print("[Jarvis] Conversation context cleared.")
            self._say("Started a new conversation.", clean_markdown=False)
            return True

        if cmd == "/mute":
            self.config.mute = True
            print("[Jarvis] Speech output muted.")
            return True

        if cmd == "/unmute":
            self.config.mute = False
            print("[Jarvis] Speech output enabled.")
            self._say("Voice output is back on.", clean_markdown=False)
            return True

        if cmd == "/voice":
            print(
                f"[Jarvis] EN voice: {self.config.en_voice} | "
                f"ZH voice: {self.config.zh_voice} | "
                f"Forced: {self.config.force_voice or 'auto'}"
            )
            return True

        if cmd == "/help":
            print(
                "Commands:\n"
                "  /reset   - Start a fresh agy conversation\n"
                "  /mute    - Mute edge-tts speech output\n"
                "  /unmute  - Re-enable edge-tts speech output\n"
                "  /voice   - Show current edge-tts voice settings\n"
                "  /quit    - Exit Jarvis"
            )
            return True

        return False

    def handle_question(self, question: str) -> str | None:
        """Send a question to agy, print the answer, and speak it with edge-tts."""
        text = question.strip()
        if not text:
            return None

        if self._handle_slash_command(text):
            return None

        if is_exit_command(text):
            bye = "再见，随时叫我。" if is_primarily_chinese(text) else "Goodbye. Call me anytime."
            print(f"[Jarvis] {bye}")
            self._say(bye, clean_markdown=False)
            raise _ExitRequested()

        if is_reset_command(text):
            self.agy.reset()
            msg = "好的，已开始新对话。" if is_primarily_chinese(text) else "Okay, started a new conversation."
            print(f"[Jarvis] {msg}")
            self._say(msg, clean_markdown=False)
            return msg

        print(f"\n[You] {text}")
        print("[Jarvis] Thinking with agy...", flush=True)
        try:
            resp = self.agy.ask(text)
        except AgyError as exc:
            print(f"[Jarvis Error] {exc}", file=sys.stderr)
            self._chime("error")
            return None

        answer = resp.text.strip()
        if not answer:
            print("[Jarvis] (Empty response from agy)")
            return ""

        meta = f" ({resp.duration_seconds:.1f}s)" if resp.duration_seconds else ""
        print(f"[Jarvis{meta}]\n{answer}\n")
        self._say(answer, clean_markdown=True)
        return answer

    def run_once(self, question: str) -> int:
        """Answer a single question and exit."""
        try:
            answer = self.handle_question(question)
            return 0 if answer is not None else 1
        except _ExitRequested:
            return 0

    def run_text_mode(self) -> int:
        """Text-only interactive mode (type questions, hear edge-tts replies)."""
        print("Jarvis is ready (text mode). Type your question or `/help` (`/quit` to exit).")
        while True:
            try:
                line = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[Jarvis] Goodbye.")
                return 0
            if not line:
                continue
            try:
                self.handle_question(line)
            except _ExitRequested:
                print("[Jarvis] Goodbye.")
                return 0

    def _prepare_voice_pipeline(self) -> bool:
        """Load Whisper STT and calibrate mic. Returns False if mic fails."""
        print(f"[Jarvis] Loading faster-whisper '{self.config.whisper_model}' model (first run downloads it)...", flush=True)
        self.stt.load()
        print("[Jarvis] Whisper model ready.")
        try:
            threshold = self.recorder.calibrate_noise_floor()
            print(f"[Jarvis] Microphone ready (VAD threshold={threshold:.4f}).")
            return True
        except AudioCaptureError as exc:
            print(f"[Mic Warning] {exc}", file=sys.stderr)
            print("[Jarvis] Falling back to text mode. Run `jarvis --list-devices` to check your mic.")
            return False

    def run_ptt_mode(self) -> int:
        """Push-to-talk mode: press Enter to record, or type a question directly."""
        if not self._prepare_voice_pipeline():
            return self.run_text_mode()

        print(
            "\nJarvis is ready (push-to-talk mode).\n"
            "  - Press [Enter] to start speaking, then [Enter] again to stop.\n"
            "  - Or type any question directly and press [Enter].\n"
            "  - Type `/help` for commands, `/quit` to exit.\n"
        )
        while True:
            try:
                line = input("Press [Enter] to talk or type > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n[Jarvis] Goodbye.")
                return 0

            if line:
                try:
                    self.handle_question(line)
                except _ExitRequested:
                    print("[Jarvis] Goodbye.")
                    return 0
                continue

            stop_event = threading.Event()
            self._chime("wake")
            print("[Jarvis] Recording... press [Enter] to stop.", flush=True)

            def _wait_enter() -> None:
                try:
                    input()
                except EOFError:
                    pass
                stop_event.set()

            waiter = threading.Thread(target=_wait_enter, daemon=True)
            waiter.start()
            try:
                audio = self.recorder.record_until_stop(stop_event, max_seconds=self.config.max_question_seconds)
            except AudioCaptureError as exc:
                print(f"[Mic Error] {exc}", file=sys.stderr)
                continue

            self._chime("done")
            if audio.size < self.config.sample_rate * 0.2:
                print("[Jarvis] Recording too short, please try again.")
                continue

            print("[Jarvis] Transcribing...", flush=True)
            text, lang = self.stt.transcribe(audio)
            if self.config.verbose:
                print(f"[STT lang={lang}] {text}")
            if not text:
                print("[Jarvis] Didn't catch that. Please try again.")
                continue

            try:
                self.handle_question(text)
            except _ExitRequested:
                print("[Jarvis] Goodbye.")
                return 0

    def run_wake_mode(self) -> int:
        """Hands-free wake-word mode with simultaneous terminal text fallback."""
        if not self._prepare_voice_pipeline():
            return self.run_text_mode()

        text_queue: queue.Queue[str] = queue.Queue()
        interrupt_event = threading.Event()
        shutdown_event = threading.Event()

        def _stdin_reader() -> None:
            while not shutdown_event.is_set():
                try:
                    line = sys.stdin.readline()
                except Exception:
                    break
                if not line:
                    break
                stripped = line.strip()
                if stripped:
                    text_queue.put(stripped)
                    interrupt_event.set()

        if sys.stdin.isatty():
            threading.Thread(target=_stdin_reader, daemon=True).start()

        print(
            "\nJarvis is listening! Say 'Jarvis ...' or '贾维斯 ...' to ask a question.\n"
            "  - Example: \"Hey Jarvis, how does asyncio work?\" or \"贾维斯，今天适合学点什么？\"\n"
            "  - Or just say \"Jarvis\", wait for the chime, then speak your question.\n"
            "  - You can also type a question or `/help` in this terminal at any time.\n"
            "  - Press Ctrl+C or say \"Jarvis, goodbye\" to exit.\n"
        )
        self._chime("wake")

        def _drain_text_queue() -> bool:
            handled = False
            while True:
                try:
                    typed = text_queue.get_nowait()
                except queue.Empty:
                    break
                handled = True
                self.handle_question(typed)
            interrupt_event.clear()
            return handled

        try:
            while True:
                if not text_queue.empty():
                    _drain_text_queue()
                    continue

                try:
                    audio = self.recorder.record_utterance(
                        max_seconds=self.config.max_wake_seconds,
                        stop_event=interrupt_event,
                    )
                except AudioCaptureError as exc:
                    print(f"[Mic Error] {exc}", file=sys.stderr)
                    print("[Jarvis] Switching to text mode.")
                    return self.run_text_mode()

                if interrupt_event.is_set():
                    _drain_text_queue()
                    continue

                if audio is None:
                    continue

                transcript, lang = self.stt.transcribe(audio)
                if not transcript:
                    continue
                if self.config.verbose:
                    print(f"[Heard lang={lang}] {transcript}")

                triggered, question = extract_wake_command(transcript, self.config.wake_words)
                if not triggered:
                    continue

                print(f"[Jarvis] Wake word detected! ({transcript})")
                if not question:
                    self._chime("wake")
                    print("[Jarvis] Yes? Listening for your question...", flush=True)
                    q_audio = self.recorder.record_utterance(
                        max_seconds=self.config.max_question_seconds,
                        wait_timeout=8.0,
                        stop_event=interrupt_event,
                    )
                    if interrupt_event.is_set():
                        _drain_text_queue()
                        continue
                    if q_audio is None:
                        print("[Jarvis] Timed out waiting for a question.")
                        continue
                    self._chime("done")
                    question, _ = self.stt.transcribe(q_audio)
                    if not question:
                        print("[Jarvis] Didn't catch that.")
                        continue
                else:
                    self._chime("done")

                self.handle_question(question)

        except (_ExitRequested, KeyboardInterrupt):
            print("\n[Jarvis] Shutting down. Goodbye.")
            return 0
        finally:
            shutdown_event.set()
            interrupt_event.set()

    def run(self) -> int:
        """Start Jarvis in the configured mode."""
        mode = self.config.mode.lower()
        if mode == "text":
            return self.run_text_mode()
        if mode == "ptt":
            return self.run_ptt_mode()
        return self.run_wake_mode()
