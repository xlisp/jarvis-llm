"""Unit tests for Jarvis core helpers."""

from __future__ import annotations

import unittest

from jarvis.agy_client import AgyError, parse_agy_json_output
from jarvis.stt import extract_wake_command, is_exit_command, is_reset_command
from jarvis.tts import clean_text_for_speech, is_primarily_chinese, select_voice


class TestWakeWordExtraction(unittest.TestCase):
    def test_english_inline_question(self) -> None:
        triggered, remainder = extract_wake_command("Hey Jarvis, what time is it?")
        self.assertTrue(triggered)
        self.assertEqual(remainder, "what time is it?")

    def test_english_wake_only(self) -> None:
        triggered, remainder = extract_wake_command("Jarvis.")
        self.assertTrue(triggered)
        self.assertEqual(remainder, "")

    def test_chinese_inline_question(self) -> None:
        triggered, remainder = extract_wake_command("贾维斯，今天北京天气怎么样？")
        self.assertTrue(triggered)
        self.assertEqual(remainder, "今天北京天气怎么样？")

    def test_chinese_homophone_wake_word(self) -> None:
        triggered, remainder = extract_wake_command("角维斯，你好")
        self.assertTrue(triggered)
        self.assertEqual(remainder, "你好")

    def test_chinese_wake_only(self) -> None:
        triggered, remainder = extract_wake_command("你好贾维斯！")
        self.assertTrue(triggered)
        self.assertEqual(remainder, "")

    def test_no_wake_word(self) -> None:
        triggered, remainder = extract_wake_command("Please summarize this file.")
        self.assertFalse(triggered)
        self.assertEqual(remainder, "Please summarize this file.")

    def test_wake_word_too_late_in_sentence(self) -> None:
        triggered, _ = extract_wake_command(
            "I was telling my friend earlier today about Jarvis from the movie."
        )
        self.assertFalse(triggered)

    def test_reset_and_exit_phrases(self) -> None:
        self.assertTrue(is_reset_command("start a new conversation"))
        self.assertTrue(is_reset_command("新对话"))
        self.assertFalse(is_reset_command("tell me a joke"))
        self.assertTrue(is_exit_command("Goodbye!"))
        self.assertTrue(is_exit_command("退出"))
        self.assertFalse(is_exit_command("goodbye my friend how are you"))


class TestTTSHelpers(unittest.TestCase):
    def test_language_and_voice_selection(self) -> None:
        self.assertFalse(is_primarily_chinese("Hello, I am Jarvis."))
        self.assertTrue(is_primarily_chinese("你好，我是贾维斯。"))
        self.assertTrue(is_primarily_chinese("用 Python 写一个快速排序"))

        self.assertEqual(select_voice("Hello world"), "en-GB-RyanNeural")
        self.assertEqual(select_voice("你好世界"), "zh-CN-YunxiNeural")
        self.assertEqual(select_voice("你好世界", force_voice="en-US-GuyNeural"), "en-US-GuyNeural")

    def test_markdown_cleaning_english(self) -> None:
        raw = "# Title\nHere is **bold** text and [a link](https://example.com).\n```python\nprint(1)\n```\nDone!"
        cleaned = clean_text_for_speech(raw)
        self.assertNotIn("```", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://example.com", cleaned)
        self.assertIn("a link", cleaned)
        self.assertIn("printed the code on screen", cleaned)

    def test_markdown_cleaning_chinese(self) -> None:
        raw = "## 示例\n这是 `Python` 代码：\n```python\nprint('hi')\n```"
        cleaned = clean_text_for_speech(raw)
        self.assertIn("代码已显示在屏幕上", cleaned)
        self.assertNotIn("```", cleaned)


class TestAgyJsonParsing(unittest.TestCase):
    def test_parse_valid_json(self) -> None:
        sample = (
            '{"conversation_id":"abc-123","status":"SUCCESS","response":"Hello!\\n","duration_seconds":2.5}\n'
        )
        resp = parse_agy_json_output(sample)
        self.assertEqual(resp.text, "Hello!")
        self.assertEqual(resp.conversation_id, "abc-123")
        self.assertEqual(resp.duration_seconds, 2.5)

    def test_parse_json_with_noise_prefix(self) -> None:
        sample = 'Warning: something\n{"conversation_id":"id1","status":"SUCCESS","response":"OK"}\n'
        resp = parse_agy_json_output(sample)
        self.assertEqual(resp.text, "OK")
        self.assertEqual(resp.conversation_id, "id1")

    def test_parse_error_status_raises(self) -> None:
        sample = '{"status":"ERROR","error":"auth failed"}'
        with self.assertRaises(AgyError):
            parse_agy_json_output(sample)

    def test_parse_plain_text_fallback(self) -> None:
        resp = parse_agy_json_output("Just plain output")
        self.assertEqual(resp.text, "Just plain output")


if __name__ == "__main__":
    unittest.main()
