# OpenCode Voice Flow (Deepgram STT + MiniMax TTS)

This gives you a simple loop:

1. Record your voice from the mic
2. Transcribe with Deepgram STT
3. Send transcript to `opencode`
4. Speak the answer with MiniMax TTS

It also includes a live TV translation mode for events like the Oscars:

1. Capture short rolling audio chunks from your system/audio input
2. Transcribe each chunk with Deepgram
3. Translate in near real time with MiniMax (for example English -> Spanish)

## Requirements

- macOS
- `opencode` installed and authenticated
- `ffmpeg` installed (`brew install ffmpeg`)
- Python 3.9+
- Deepgram API key
- MiniMax API key

## Setup

```bash
cd /Users/luisrosal/opencode-voice-flow
cp .env.example .env
```

Edit `.env` and set at least:

- `DEEPGRAM_API_KEY`
- `MINIMAX_API_KEY`

For bilingual speech (Spanish + English), keep:

- `DEEPGRAM_DETECT_LANGUAGE=true`
- `DEEPGRAM_LANGUAGE=` (empty)

Long recordings are supported. On stop, the script automatically splits long audio into chunks and transcribes each chunk, then merges the transcript.

- `DEEPGRAM_CHUNK_SECONDS=300` (default 5 minutes per chunk)
- You can speak for 15-20+ minutes; transcription may take longer to finish after stopping.

If needed, set `OPENCODE_MODEL` explicitly.

## Run

```bash
python3 voice_opencode.py
```

Default is push-to-talk:

- Press Enter to start recording
- Press Enter again to stop and transcribe

Type `/quit` to exit.

## Live Oscars Translator (Deepgram + MiniMax)

Run this to get rolling subtitles in terminal:

```bash
python3 /Users/luisrosal/opencode-voice-flow/oscars_live_translate.py
```

What it does:

- Records in short segments (default 3s)
- Sends each completed chunk to Deepgram STT
- Sends transcript to MiniMax text API for translation
- Prints timestamped source and translated lines continuously

Recommended `.env` values:

- `DEEPGRAM_API_KEY=...`
- `MINIMAX_API_KEY=...`
- `MINIMAX_TRANSLATE_API_URL=https://api.minimax.io/v1/text/chatcompletion_v2`
- `MINIMAX_TRANSLATE_MODEL=MiniMax-M2.5`
- `LIVE_SOURCE_LANGUAGE=en`
- `LIVE_TARGET_LANGUAGE=es`
- `LIVE_SEGMENT_SECONDS=3`

Audio input tips:

- If you want TV audio (not your mic), route system audio into a virtual device like BlackHole and set `AUDIO_DEVICE_INDEX` or `AUDIO_DEVICE_NAME`.
- Default `AUDIO_DEVICE_NAME` match can include `BlackHole` so the script auto-picks it if present.

## Fullscreen Frontend Overlay (MacBook)

There is now a browser frontend for full-screen subtitles.

Run:

```bash
python3 /Users/luisrosal/opencode-voice-flow/oscars_live_overlay.py
```

Then:

- It auto-opens your browser to `http://127.0.0.1:8765`
- Press `Ctrl+Cmd+F` in the browser for fullscreen on your MacBook Pro

The page streams captions live using server-sent events and shows both source line and Spanish translation.

### Free local mode (no API keys)

The overlay now supports offline local mode by default (`LIVE_MODE=local`), using:

- `faster-whisper` for STT
- HuggingFace MarianMT (`transformers`) for translation

`argostranslate` is also supported as an optional engine, but Python 3.14 can break its spaCy/pydantic stack. HF is the stable default.

Install once:

```bash
cd /Users/luisrosal/opencode-voice-flow
python3 -m venv .venv
.venv/bin/python -m pip install faster-whisper transformers sentencepiece
```

Then run the same command:

```bash
/Users/luisrosal/opencode-voice-flow/.venv/bin/python /Users/luisrosal/opencode-voice-flow/oscars_live_overlay.py
```

Local mode env knobs:

- `LOCAL_WHISPER_MODEL=small` (try `base` for faster, `medium` for better quality)
- `LOCAL_WHISPER_DEVICE=auto`
- `LOCAL_WHISPER_COMPUTE_TYPE=int8`
- `LOCAL_WHISPER_LANGUAGE=en`
- `LOCAL_TRANSLATOR_ENGINE=hf`
- `LOCAL_HF_MODEL=Helsinki-NLP/opus-mt-en-es`

Optional Argos settings:

- `LOCAL_ARGOS_AUTO_INSTALL=true`

Cloud mode is still available with keys by setting `LIVE_MODE=cloud`.

### Deepgram + Argos mode

If you want Deepgram STT with Argos translation specifically:

- Set `LIVE_MODE=deepgram_argos`
- Set `LIVE_STT_PROVIDER=deepgram`
- Set `LIVE_TRANSLATION_PROVIDER=argos`

Because Argos has Python 3.14 compatibility issues on macOS, this mode uses a Python 3.13 venv (`.venv313`) automatically when present.

Streaming mode (recommended) now uses Deepgram WebSocket live transcription with endpointing + interim support:

- `DEEPGRAM_USE_STREAMING=true`
- `DEEPGRAM_INTERIM_RESULTS=true`
- `DEEPGRAM_ENDPOINTING_MS=300`

Latency note: near-zero is not physically possible with cloud STT, but streaming mode is significantly faster and more stable than chunked uploads.

## Global STT to Clipboard (recommended)

Use this when you want to stay inside your normal `opencode` terminal (tmux, Terminal, VSCode, etc.) and only dictate text.

```bash
python3 /Users/luisrosal/opencode-voice-flow/transcribe_toggle_clipboard.py
```

Behavior:

- First run: starts recording
- Second run: stops recording, transcribes with Deepgram, copies transcript to clipboard

Then paste into your active terminal with Cmd+V.

### Global hotkey with Hammerspoon

This repo includes a Hammerspoon handler that captures and swallows `Shift+Space`, so it should not insert a space while toggling recording.

1. Install Hammerspoon
2. Add `hammerspoon_hotkey.lua` contents into `~/.hammerspoon/init.lua`
3. Reload Hammerspoon config

Now press `Shift+Space` anywhere:

- Press once to start recording
- Press again to stop and copy transcript

If you prefer fixed-length capture, set `RECORD_SECONDS=7` (or any number) in `.env`.

Audio device selection:

- On launch, the script lists audio devices and asks which one to use.
- Press Enter to accept the suggested default, or type another index.
- `AUDIO_DEVICE_INDEX` in `.env` sets the suggested default.
- If `AUDIO_DEVICE_INDEX` is empty, `AUDIO_DEVICE_NAME` is used (first name match wins). Default order is `Razer Seiren Mini,MacBook Pro Microphone`.

## Notes

- If recording fails, check microphone permissions for Terminal.
- If audio device index `0` does not work, list devices with:

```bash
ffmpeg -f avfoundation -list_devices true -i ""
```

Then set `AUDIO_DEVICE_INDEX` in `.env`.
- If `opencode` fails with model errors, set `OPENCODE_MODEL` in `.env`.
- If MiniMax TTS returns insufficient balance (`status_code=1008`), the script now falls back to macOS `say` by default. You can disable this with `TTS_FALLBACK_SAY=false`.
