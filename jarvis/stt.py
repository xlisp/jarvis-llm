"""Local speech-to-text (faster-whisper) and wake-word detection."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Iterable

import numpy as np

from jarvis.audio import pcm_bytes_to_float32
from jarvis.config import DEFAULT_EXIT_PHRASES, DEFAULT_RESET_PHRASES, DEFAULT_WAKE_WORDS


_LEADING_PUNCT_RE = re.compile(r"^[\s,.;:!?，。；：！？、\-—~`'\"()（）\[\]【】]+")
_TRAILING_PUNCT_RE = re.compile(r"[\s,.;:!?，。；：！？、\-—~`'\"()（）\[\]【】]+$")


def _contains_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _normalize_for_match(text: str) -> str:
    cleaned = _LEADING_PUNCT_RE.sub("", text.strip())
    cleaned = _TRAILING_PUNCT_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).lower()


def extract_wake_command(
    text: str,
    wake_words: Iterable[str] = DEFAULT_WAKE_WORDS,
) -> tuple[bool, str]:
    """Check if text contains a wake word and return (triggered, remaining_question).

    Examples:
        "Hey Jarvis, what time is it?" -> (True, "what time is it?")
        "Jarvis." -> (True, "")
        "贾维斯，帮我解释一下Docker" -> (True, "帮我解释一下Docker")
        "What is the weather?" -> (False, "What is the weather?")
    """
    raw = text.strip()
    if not raw:
        return False, ""

    # Sort longest first so "hey jarvis" matches before "jarvis"
    sorted_wakes = sorted((w.strip() for w in wake_words if w.strip()), key=len, reverse=True)

    for wake in sorted_wakes:
        if _contains_cjk(wake):
            pattern = re.compile(re.escape(wake), re.IGNORECASE)
        else:
            pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(wake)}(?![A-Za-z0-9])", re.IGNORECASE)

        match = pattern.search(raw)
        if match:
            # Only treat as wake word if it appears near the start (allow short filler like "uh, ")
            prefix = _normalize_for_match(raw[: match.start()])
            if len(prefix) > 18:
                continue
            remainder = _LEADING_PUNCT_RE.sub("", raw[match.end() :]).strip()
            return True, remainder

    return False, raw


def is_reset_command(text: str, phrases: Iterable[str] = DEFAULT_RESET_PHRASES) -> bool:
    """Return True if utterance asks to reset/start a new conversation."""
    norm = _normalize_for_match(text)
    return any(norm == p.lower() or p.lower() in norm for p in phrases)


def is_exit_command(text: str, phrases: Iterable[str] = DEFAULT_EXIT_PHRASES) -> bool:
    """Return True if utterance asks Jarvis to exit."""
    norm = _normalize_for_match(text)
    if not norm:
        return False
    return any(norm == p.lower() for p in phrases)


class WhisperSTT:
    """Offline bilingual (EN/ZH) speech-to-text powered by faster-whisper."""

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        language: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self._model = None

    def load(self) -> None:
        """Load the Whisper model into memory (downloads on first run)."""
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
        )

    @staticmethod
    def _load_audio_file(path: str | Path, sample_rate: int = 16000) -> np.ndarray:
        """Decode any audio file into 16kHz mono float32 PCM via ffmpeg."""
        proc = subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-",
            ],
            capture_output=True,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to decode {path}: {err}")
        return pcm_bytes_to_float32(proc.stdout)

    def transcribe(
        self,
        audio: np.ndarray | str | Path,
        initial_prompt: str = "Jarvis, Hey Jarvis, 贾维斯. Bilingual English and Chinese voice assistant.",
    ) -> tuple[str, str]:
        """Transcribe audio and return (text, detected_language)."""
        self.load()
        assert self._model is not None

        if isinstance(audio, (str, Path)):
            audio_array = self._load_audio_file(audio)
        else:
            audio_array = audio

        segments, info = self._model.transcribe(
            audio_array,
            language=self.language,
            vad_filter=True,
            beam_size=3,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
        )
        parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
        text = " ".join(parts).strip()
        lang = getattr(info, "language", "") or ""
        return text, lang
