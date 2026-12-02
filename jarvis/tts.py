"""Microsoft edge-tts bilingual synthesis and markdown-to-speech cleaning."""

from __future__ import annotations

import asyncio
import os
import re
import tempfile
from pathlib import Path

import edge_tts

from jarvis.audio import AudioPlayer


_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_RAW_URL_RE = re.compile(r"https?://\S+")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_BLOCKQUOTE_RE = re.compile(r"^\s*>\s?", re.MULTILINE)
_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_HRULE_RE = re.compile(r"^\s*([-*_]){3,}\s*$", re.MULTILINE)
_EMPHASIS_RE = re.compile(r"(\*\*|__|\*|~~)")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|[\s:|-]*$", re.MULTILINE)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{2,}")


def is_primarily_chinese(text: str) -> bool:
    """Return True if text should be spoken with a Chinese TTS voice."""
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    if cjk_count == 0:
        return False
    if cjk_count >= 4:
        return True
    latin_count = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    return cjk_count / max(1, cjk_count + latin_count) >= 0.15


def select_voice(
    text: str,
    en_voice: str = "en-GB-RyanNeural",
    zh_voice: str = "zh-CN-YunxiNeural",
    force_voice: str | None = None,
) -> str:
    """Pick the best edge-tts voice for the given text."""
    if force_voice:
        return force_voice
    return zh_voice if is_primarily_chinese(text) else en_voice


def clean_text_for_speech(text: str, max_chars: int = 2500) -> str:
    """Strip markdown/code noise so edge-tts sounds crisp and natural."""
    if not text:
        return ""

    zh = is_primarily_chinese(text)
    code_placeholder = " 代码已显示在屏幕上。" if zh else " I have printed the code on screen."

    cleaned = _CODE_BLOCK_RE.sub(code_placeholder, text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _RAW_URL_RE.sub("", cleaned)
    cleaned = _TABLE_SEP_RE.sub("", cleaned)
    cleaned = _HRULE_RE.sub("", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _BLOCKQUOTE_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _EMPHASIS_RE.sub("", cleaned)
    cleaned = cleaned.replace("|", ", ")
    cleaned = _MULTI_NEWLINE_RE.sub("\n", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    joiner = "。" if zh else " "
    result = joiner.join(lines)
    # Clean duplicate punctuation created by joining
    result = re.sub(r"([。！？.!?])[。]+", r"\1", result)
    result = result.strip()

    if len(result) > max_chars:
        suffix = "…… 完整内容已显示在屏幕上。" if zh else "... The full response is printed on screen."
        result = result[:max_chars].rstrip() + suffix

    return result


class EdgeTTS:
    """Synthesizes and plays speech using Microsoft edge-tts."""

    def __init__(
        self,
        en_voice: str = "en-GB-RyanNeural",
        zh_voice: str = "zh-CN-YunxiNeural",
        force_voice: str | None = None,
        rate: str = "+0%",
        pitch: str = "+0Hz",
        player: AudioPlayer | None = None,
    ) -> None:
        self.en_voice = en_voice
        self.zh_voice = zh_voice
        self.force_voice = force_voice
        self.rate = rate
        self.pitch = pitch
        self.player = player or AudioPlayer()

    async def _synthesize_async(self, text: str, output_path: str, voice: str) -> None:
        communicate = edge_tts.Communicate(
            text=text,
            voice=voice,
            rate=self.rate,
            pitch=self.pitch,
        )
        await communicate.save(output_path)

    def synthesize_to_file(
        self,
        text: str,
        output_path: str | Path,
        voice: str | None = None,
        clean_markdown: bool = True,
    ) -> tuple[str, str]:
        """Synthesize text to an MP3 file. Returns (spoken_text, used_voice)."""
        spoken = clean_text_for_speech(text) if clean_markdown else text.strip()
        if not spoken:
            return "", ""
        chosen_voice = voice or select_voice(
            spoken,
            en_voice=self.en_voice,
            zh_voice=self.zh_voice,
            force_voice=self.force_voice,
        )
        asyncio.run(self._synthesize_async(spoken, str(output_path), chosen_voice))
        return spoken, chosen_voice

    def speak(self, text: str, voice: str | None = None, clean_markdown: bool = True) -> str:
        """Synthesize text with edge-tts and play it immediately. Returns voice used."""
        spoken = clean_text_for_speech(text) if clean_markdown else text.strip()
        if not spoken:
            return ""
        chosen_voice = voice or select_voice(
            spoken,
            en_voice=self.en_voice,
            zh_voice=self.zh_voice,
            force_voice=self.force_voice,
        )

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            asyncio.run(self._synthesize_async(spoken, tmp_path, chosen_voice))
            self.player.play_file(tmp_path)
            return chosen_voice
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
