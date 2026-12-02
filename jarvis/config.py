"""Configuration models and defaults for Jarvis."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


DEFAULT_WAKE_WORDS: tuple[str, ...] = (
    "hey jarvis",
    "hi jarvis",
    "ok jarvis",
    "okay jarvis",
    "jarvis",
    "jarves",
    "jarvus",
    "javis",
    "嘿贾维斯",
    "你好贾维斯",
    "贾维斯",
    "加维斯",
    "嘉维斯",
    "角维斯",
    "甲维斯",
    "假维斯",
    "家维斯",
    "佳维斯",
    "查维斯",
    "贾威斯",
    "贾为斯",
)

DEFAULT_RESET_PHRASES: tuple[str, ...] = (
    "new conversation",
    "reset conversation",
    "start over",
    "clear context",
    "新对话",
    "重置对话",
    "重新开始",
)

DEFAULT_EXIT_PHRASES: tuple[str, ...] = (
    "goodbye",
    "bye jarvis",
    "stop listening",
    "shut down",
    "exit",
    "退出",
    "再见",
    "关机",
)


@dataclass
class JarvisConfig:
    """Runtime settings for Jarvis."""

    # Interaction mode: "wake", "ptt", "text"
    mode: str = "wake"

    # Wake words
    wake_words: tuple[str, ...] = field(default_factory=lambda: DEFAULT_WAKE_WORDS)

    # Whisper STT settings
    whisper_model: str = os.getenv("JARVIS_WHISPER_MODEL", "base")
    whisper_device: str = os.getenv("JARVIS_WHISPER_DEVICE", "cpu")
    whisper_compute_type: str = os.getenv("JARVIS_WHISPER_COMPUTE", "int8")
    stt_language: str | None = os.getenv("JARVIS_STT_LANGUAGE") or None  # None = auto EN/ZH

    # Audio capture / VAD settings
    sample_rate: int = 16000
    input_device: str | None = os.getenv("JARVIS_INPUT_DEVICE") or None
    output_device: str | None = os.getenv("JARVIS_OUTPUT_DEVICE") or None
    vad_threshold: float | None = None  # None = auto-calibrate ambient noise floor
    silence_duration: float = 1.2
    min_speech_duration: float = 0.25
    max_wake_seconds: float = 7.0
    max_question_seconds: float = 18.0
    pre_roll_seconds: float = 0.45

    # Edge TTS settings
    en_voice: str = os.getenv("JARVIS_EN_VOICE", "en-GB-RyanNeural")
    zh_voice: str = os.getenv("JARVIS_ZH_VOICE", "zh-CN-YunxiNeural")
    force_voice: str | None = os.getenv("JARVIS_VOICE") or None
    tts_rate: str = os.getenv("JARVIS_TTS_RATE", "+0%")
    tts_pitch: str = os.getenv("JARVIS_TTS_PITCH", "+0Hz")
    mute: bool = False
    play_chime: bool = True

    # agy CLI settings
    agy_bin: str = os.getenv("JARVIS_AGY_BIN", "agy")
    agy_model: str | None = os.getenv("JARVIS_AGY_MODEL") or None
    agy_effort: str | None = os.getenv("JARVIS_AGY_EFFORT") or None
    agy_workdir: str | None = os.getenv("JARVIS_AGY_WORKDIR") or None
    agy_timeout: int = 120
    agy_keep_context: bool = True
    agy_auto_approve: bool = False
    voice_style_prompt: bool = True

    # Misc
    verbose: bool = False
