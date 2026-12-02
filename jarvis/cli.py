"""Command-line interface for Jarvis."""

from __future__ import annotations

import argparse
import asyncio
import sys

from jarvis import __version__
from jarvis.assistant import JarvisAssistant
from jarvis.audio import list_audio_devices
from jarvis.config import DEFAULT_WAKE_WORDS, JarvisConfig


def _list_edge_voices(lang_filter: str | None = None) -> str:
    import edge_tts

    voices = asyncio.run(edge_tts.list_voices())
    lines: list[str] = []
    for v in voices:
        short_name = v.get("ShortName", "")
        locale = v.get("Locale", "")
        gender = v.get("Gender", "")
        if lang_filter and not locale.lower().startswith(lang_filter.lower()):
            continue
        lines.append(f"{short_name:<32} {locale:<10} {gender}")
    return "\n".join(sorted(lines))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis",
        description="Jarvis bilingual voice assistant powered by Antigravity CLI (agy), faster-whisper, and edge-tts.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    # Modes & quick ask
    parser.add_argument(
        "--mode",
        choices=("wake", "ptt", "text"),
        default="wake",
        help="Interaction mode: 'wake' (hands-free wake word + text fallback), 'ptt' (push-to-talk), or 'text' (default: wake).",
    )
    parser.add_argument(
        "--ask",
        metavar="QUESTION",
        help="Ask Jarvis a single question, speak the reply with edge-tts, and exit.",
    )
    parser.add_argument(
        "--wake-word",
        action="append",
        dest="wake_words",
        help="Add a custom wake word (repeatable). Defaults include 'Jarvis', 'Hey Jarvis', '贾维斯'.",
    )

    # Whisper STT options
    stt_group = parser.add_argument_group("Speech-to-Text (faster-whisper)")
    stt_group.add_argument(
        "--whisper-model",
        default=JarvisConfig.whisper_model,
        help="Whisper model size: tiny, base, small, medium, large-v3 (default: base).",
    )
    stt_group.add_argument(
        "--stt-language",
        default=JarvisConfig.stt_language,
        help="Force Whisper language code (e.g. 'en' or 'zh'). Default: auto-detect EN/ZH.",
    )
    stt_group.add_argument(
        "--vad-threshold",
        type=float,
        default=None,
        help="Fixed RMS energy threshold for speech detection (0.01-0.2). Default: auto-calibrate.",
    )
    stt_group.add_argument(
        "--silence-duration",
        type=float,
        default=JarvisConfig.silence_duration,
        help="Seconds of silence before ending an utterance (default: 1.2).",
    )

    # Edge TTS options
    tts_group = parser.add_argument_group("Text-to-Speech (edge-tts)")
    tts_group.add_argument(
        "--voice",
        default=JarvisConfig.force_voice,
        help="Force a single edge-tts voice (disables automatic EN/ZH switching).",
    )
    tts_group.add_argument(
        "--en-voice",
        default=JarvisConfig.en_voice,
        help=f"English edge-tts voice (default: {JarvisConfig.en_voice}).",
    )
    tts_group.add_argument(
        "--zh-voice",
        default=JarvisConfig.zh_voice,
        help=f"Chinese edge-tts voice (default: {JarvisConfig.zh_voice}).",
    )
    tts_group.add_argument(
        "--rate",
        default=JarvisConfig.tts_rate,
        help="Speech rate adjustment for edge-tts, e.g. '+10%%' or '-5%%' (default: +0%%).",
    )
    tts_group.add_argument(
        "--pitch",
        default=JarvisConfig.tts_pitch,
        help="Pitch adjustment for edge-tts, e.g. '+2Hz' (default: +0Hz).",
    )
    tts_group.add_argument("--mute", action="store_true", help="Print responses without speaking.")
    tts_group.add_argument("--no-chime", action="store_true", help="Disable wake/ready audio chimes.")

    # Audio device options
    audio_group = parser.add_argument_group("Audio Devices")
    audio_group.add_argument(
        "--input-device",
        default=JarvisConfig.input_device,
        help="ALSA input device for arecord (e.g. 'plughw:CARD=XIAOMITHOR,DEV=1').",
    )
    audio_group.add_argument(
        "--output-device",
        default=JarvisConfig.output_device,
        help="ALSA output device for aplay (e.g. 'plughw:CARD=XIAOMITHOR,DEV=0').",
    )
    audio_group.add_argument(
        "--list-devices",
        action="store_true",
        help="List detected ALSA & PipeWire audio devices and exit.",
    )
    audio_group.add_argument(
        "--list-voices",
        nargs="?",
        const="",
        metavar="LANG",
        help="List available edge-tts voices (optionally filtered by prefix like 'en' or 'zh') and exit.",
    )

    # agy CLI options
    agy_group = parser.add_argument_group("Antigravity CLI (agy)")
    agy_group.add_argument(
        "--agy-bin",
        default=JarvisConfig.agy_bin,
        help="Path or binary name for agy (default: agy).",
    )
    agy_group.add_argument(
        "--agy-model",
        default=JarvisConfig.agy_model,
        help="Optional model override passed to `agy --model`.",
    )
    agy_group.add_argument(
        "--agy-effort",
        default=JarvisConfig.agy_effort,
        help="Optional reasoning effort passed to `agy --effort` (low|medium|high).",
    )
    agy_group.add_argument(
        "--agy-workdir",
        default=JarvisConfig.agy_workdir,
        help="Working directory used when calling `agy`.",
    )
    agy_group.add_argument(
        "--agy-timeout",
        type=int,
        default=JarvisConfig.agy_timeout,
        help="Timeout in seconds for each `agy` call (default: 120).",
    )
    agy_group.add_argument(
        "--no-context",
        action="store_true",
        help="Do not reuse the agy conversation across turns.",
    )
    agy_group.add_argument(
        "--agy-auto-approve",
        action="store_true",
        help="Pass `--dangerously-skip-permissions` to agy (use with caution).",
    )
    agy_group.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print extra debug info (heard transcripts, voices used).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_devices:
        print(list_audio_devices())
        return 0

    if args.list_voices is not None:
        print(_list_edge_voices(args.list_voices or None))
        return 0

    wake_words = DEFAULT_WAKE_WORDS
    if args.wake_words:
        wake_words = tuple(args.wake_words) + DEFAULT_WAKE_WORDS

    config = JarvisConfig(
        mode=args.mode,
        wake_words=wake_words,
        whisper_model=args.whisper_model,
        stt_language=args.stt_language,
        vad_threshold=args.vad_threshold,
        silence_duration=args.silence_duration,
        en_voice=args.en_voice,
        zh_voice=args.zh_voice,
        force_voice=args.voice,
        tts_rate=args.rate,
        tts_pitch=args.pitch,
        mute=args.mute,
        play_chime=not args.no_chime,
        input_device=args.input_device,
        output_device=args.output_device,
        agy_bin=args.agy_bin,
        agy_model=args.agy_model,
        agy_effort=args.agy_effort,
        agy_workdir=args.agy_workdir,
        agy_timeout=args.agy_timeout,
        agy_keep_context=not args.no_context,
        agy_auto_approve=args.agy_auto_approve,
        verbose=args.verbose,
    )

    assistant = JarvisAssistant(config)
    if args.ask:
        return assistant.run_once(args.ask)
    return assistant.run()


if __name__ == "__main__":
    sys.exit(main())
