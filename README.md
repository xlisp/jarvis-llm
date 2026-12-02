# Jarvis (powered by `agy` + `faster-whisper` + `edge-tts`)

A bilingual (English & Chinese) Jarvis voice assistant that listens for your wake word (`Jarvis` / `Hey Jarvis` / `贾维斯`), transcribes speech locally with `faster-whisper`, asks the Antigravity CLI (`agy`) to answer your question, and speaks the reply aloud using Microsoft `edge-tts`.

```
➜  jarvis git:(master) .venv/bin/jarvis 
[Jarvis] Loading faster-whisper 'base' model (first run downloads it)...
[Jarvis] Whisper model ready.
[Jarvis] Microphone ready (VAD threshold=0.0150).

Jarvis is listening! Say 'Jarvis ...' or '贾维斯 ...' to ask a question.
  - Example: "Hey Jarvis, how does asyncio work?" or "贾维斯，今天适合学点什么？"
  - Or just say "Jarvis", wait for the chime, then speak your question.
  - You can also type a question or `/help` in this terminal at any time.
  - Press Ctrl+C or say "Jarvis, goodbye" to exit.

```

## Features

- **Hands-free wake word (`wake` mode, default)**: Say `"Hey Jarvis, ..."` or `"贾维斯，..."` in one sentence, or just say `"Jarvis"` and wait for the chime before asking your question. You can also type questions or commands in the terminal at any time.
- **Push-to-talk (`ptt` mode)** and **Text (`text` mode)** fallbacks, plus one-shot `--ask`.
- **Offline bilingual STT (`faster-whisper`)**: Runs locally on CPU with no API key required, supporting English and Chinese.
- **Antigravity CLI (`agy`) integration**: Uses `agy -p --output-format json` and automatically preserves `conversation_id` across turns for multi-turn memory (say `"new conversation"` / `"新对话"` or type `/reset` to start fresh).
- **Bilingual `edge-tts` voice output**: Automatically selects an English voice (`en-GB-RyanNeural`) or Chinese voice (`zh-CN-YunxiNeural`) based on the reply language, while cleaning markdown/code blocks so responses sound natural when spoken.

## Quick Start

```bash
cd /home/ubuntu/pypro/jarvis

# 1. Run hands-free wake-word mode (default) + terminal text fallback
.venv/bin/jarvis

# 2. Or push-to-talk mode (press Enter to speak, or type directly)
.venv/bin/jarvis --mode ptt

# 3. Or text input with edge-tts voice output
.venv/bin/jarvis --mode text

# 4. Or one-shot question
.venv/bin/jarvis --ask "Explain Python decorators in two sentences"
```

You can also run it via `main.py`:

```bash
.venv/bin/python main.py
```

## Useful Options

```bash
# List detected ALSA / PipeWire microphones and speakers
.venv/bin/jarvis --list-devices

# Specify ALSA capture / playback devices directly (useful if PipeWire defaults to Dummy Output)
.venv/bin/jarvis --input-device plughw:CARD=XIAOMITHOR,DEV=1 --output-device plughw:CARD=XIAOMITHOR,DEV=0

# List available edge-tts voices (filter by language prefix, e.g. en or zh)
.venv/bin/jarvis --list-voices zh
.venv/bin/jarvis --list-voices en

# Customize voices, speed, or Whisper model size (tiny, base, small, medium)
.venv/bin/jarvis --en-voice en-GB-RyanNeural --zh-voice zh-CN-XiaoxiaoNeural --rate +10% --whisper-model base

# Pass extra agy options (e.g. model, effort, working directory)
.venv/bin/jarvis --agy-workdir /path/to/repo --agy-effort medium
```

## Interactive Commands

While Jarvis is running (in `wake`, `ptt`, or `text` mode), you can type:

- `/reset` — Clear the current `agy` conversation context and start fresh (or say `"Jarvis, new conversation"` / `"贾维斯，新对话"`).
- `/mute` / `/unmute` — Mute or re-enable `edge-tts` audio playback.
- `/voice` — Show active voice configuration.
- `/help` — Show available commands.
- `/quit` — Exit Jarvis (or say `"Jarvis, goodbye"` / `"贾维斯，退出"`).

## Development & Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```
