#!/usr/bin/env python3
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Tuple


def load_dotenv(dotenv_path: Path) -> None:
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required env var: {name}")
    return value


def run_ffmpeg_record(wav_path: Path, seconds: int, audio_device_index: str) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed. Install with: brew install ffmpeg")
    cmd = [
        "ffmpeg",
        "-f",
        "avfoundation",
        "-i",
        f":{audio_device_index}",
        "-t",
        str(seconds),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-y",
        str(wav_path),
        "-loglevel",
        "error",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"Recording failed. {details}")


def list_avfoundation_audio_devices() -> List[Tuple[str, str]]:
    if not shutil.which("ffmpeg"):
        return []
    cmd = ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    output = f"{completed.stdout}\n{completed.stderr}"

    devices: List[Tuple[str, str]] = []
    in_audio_section = False
    for line in output.splitlines():
        if "AVFoundation audio devices:" in line:
            in_audio_section = True
            continue
        if "AVFoundation video devices:" in line:
            in_audio_section = False
            continue
        if not in_audio_section:
            continue
        m = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if m:
            devices.append((m.group(1), m.group(2).strip()))
    return devices


def parse_preferred_device_names(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def pick_audio_device_index(requested_index: str, preferred_names: list[str]) -> Tuple[str, str]:
    devices = list_avfoundation_audio_devices()
    if not devices:
        idx = requested_index or "0"
        return idx, "(unknown device)"

    if requested_index:
        for idx, name in devices:
            if idx == requested_index:
                return idx, name
        raise RuntimeError(
            f"AUDIO_DEVICE_INDEX={requested_index} not found. Available: "
            + ", ".join([f"{i}:{n}" for i, n in devices])
        )

    for preferred in preferred_names:
        needle = preferred.lower()
        for idx, name in devices:
            if needle in name.lower():
                return idx, name

    preferred_words = ["microphone", "mic", "seiren", "headset", "airpods"]
    avoid_words = ["blackhole", "loom", "virtual", "iriun"]

    for idx, name in devices:
        lname = name.lower()
        if any(w in lname for w in preferred_words) and not any(w in lname for w in avoid_words):
            return idx, name

    for idx, name in devices:
        lname = name.lower()
        if not any(w in lname for w in avoid_words):
            return idx, name

    return devices[0]


def choose_audio_device_interactive(requested_index: str, preferred_names: list[str]) -> Tuple[str, str]:
    devices = list_avfoundation_audio_devices()
    if not devices:
        idx = requested_index or "0"
        print("Could not detect audio devices automatically; using fallback device index.")
        return idx, "(unknown device)"

    default_idx, default_name = pick_audio_device_index(requested_index, preferred_names)

    print("Available audio input devices:")
    for idx, name in devices:
        marker = " (default)" if idx == default_idx else ""
        print(f"  [{idx}] {name}{marker}")

    while True:
        choice = input(f"Select input device index (Enter for {default_idx}): ").strip()
        if not choice:
            return default_idx, default_name
        for idx, name in devices:
            if choice == idx:
                return idx, name
        print("Invalid device index. Try again.")


def run_ffmpeg_push_to_talk(wav_path: Path, audio_device_index: str) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is not installed. Install with: brew install ffmpeg")

    cmd = [
        "ffmpeg",
        "-f",
        "avfoundation",
        "-i",
        f":{audio_device_index}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-y",
        str(wav_path),
        "-loglevel",
        "error",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        input("Recording... press Enter to stop. ")
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)

    if proc.returncode not in (0, 255):
        raise RuntimeError(f"Recording failed with exit code {proc.returncode}")

    if not wav_path.exists() or wav_path.stat().st_size < 1024:
        raise RuntimeError("Recording is empty. Please try again.")


def deepgram_stt(wav_path: Path, api_key: str) -> str:
    url = "https://api.deepgram.com/v1/listen?model=nova-3&smart_format=true"
    audio_bytes = wav_path.read_bytes()
    req = urllib.request.Request(
        url,
        data=audio_bytes,
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "audio/wav",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Deepgram error {e.code}: {body}") from e

    try:
        return (
            payload["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
        )
    except Exception as e:
        raise RuntimeError(f"Unexpected Deepgram response: {json.dumps(payload)[:500]}") from e


ANSI_RE = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")


def ask_opencode(user_text: str, model: str, style_prefix: str) -> str:
    if not shutil.which("opencode"):
        raise RuntimeError("opencode is not installed or not on PATH")

    prompt = f"{style_prefix}\n\nUser said: {user_text}" if style_prefix else user_text
    cmd = ["opencode", "run", "--format", "json", prompt]
    if model:
        cmd.extend(["-m", model])

    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"opencode failed: {err}")

    raw = ANSI_RE.sub("", completed.stdout)
    text_chunks = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue

        event_type = event.get("type")
        if event_type == "text":
            part = event.get("part", {})
            content = part.get("text", "")
            if content:
                text_chunks.append(content)
        elif event_type == "message.part.updated":
            part = event.get("part", {})
            if part.get("type") == "text":
                content = part.get("text", "")
                if content:
                    text_chunks.append(content)
        elif event_type == "message.completed":
            message = event.get("message", {})
            for part in message.get("parts", []):
                if part.get("type") == "text" and part.get("text"):
                    text_chunks.append(part["text"])

    merged = "\n".join(text_chunks).strip()
    merged = re.sub(r"\n{3,}", "\n\n", merged)
    if not merged:
        raise RuntimeError(
            "opencode returned no text content. "
            "Check opencode auth/model config or set OPENCODE_MODEL in .env."
        )
    return merged


def normalize_for_speech(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", "", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def minimax_tts_to_file(text: str, api_key: str, api_url: str, model: str, voice_id: str, speed: float, emotion: str) -> Path:
    payload = {
        "model": model,
        "text": text,
        "stream": False,
        "output_format": "hex",
        "voice_setting": {
            "voice_id": voice_id,
            "speed": speed,
            "vol": 1,
            "pitch": 0,
            "emotion": emotion,
        },
        "audio_setting": {
            "sample_rate": 32000,
            "bitrate": 128000,
            "format": "mp3",
            "channel": 1,
        },
    }

    req = urllib.request.Request(
        api_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            response_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MiniMax error {e.code}: {body}") from e

    status_code = response_json.get("base_resp", {}).get("status_code")
    if status_code not in (None, 0):
        raise RuntimeError(f"MiniMax returned status_code={status_code}: {json.dumps(response_json)[:500]}")

    audio_data = response_json.get("data", {}).get("audio")
    if not audio_data:
        raise RuntimeError(f"MiniMax response missing audio: {json.dumps(response_json)[:500]}")

    out_file = Path(tempfile.mkdtemp(prefix="opencode-voice-")) / "reply.mp3"
    if isinstance(audio_data, str) and audio_data.startswith("http"):
        with urllib.request.urlopen(audio_data, timeout=60) as download:
            out_file.write_bytes(download.read())
    else:
        out_file.write_bytes(bytes.fromhex(audio_data))
    return out_file


def play_audio(audio_file: Path) -> None:
    if not shutil.which("afplay"):
        raise RuntimeError("afplay not found (macOS audio player)")
    completed = subprocess.run(["afplay", str(audio_file)], capture_output=True, text=True)
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"Playback failed: {err}")


def play_text_with_say(text: str, voice: str = "") -> None:
    if not shutil.which("say"):
        raise RuntimeError("say not found (macOS TTS)")
    cmd = ["say"]
    if voice:
        cmd.extend(["-v", voice])
    cmd.append(text)
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"say failed: {err}")


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")

    try:
        deepgram_api_key = require_env("DEEPGRAM_API_KEY")
        minimax_api_key = require_env("MINIMAX_API_KEY")
    except RuntimeError as e:
        print(f"Error: {e}")
        print("Copy .env.example to .env and set your API keys.")
        return 1

    minimax_url = os.getenv("MINIMAX_API_URL", "https://api.minimax.io/v1/t2a_v2")
    minimax_model = os.getenv("MINIMAX_MODEL", "speech-2.8-hd")
    minimax_voice_id = os.getenv("MINIMAX_VOICE_ID", "English_Insightful_Speaker")
    minimax_speed = float(os.getenv("MINIMAX_SPEED", "1.0"))
    minimax_emotion = os.getenv("MINIMAX_EMOTION", "calm")
    tts_fallback_say = os.getenv("TTS_FALLBACK_SAY", "true").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    say_voice = os.getenv("SAY_VOICE", "")

    opencode_model = os.getenv("OPENCODE_MODEL", "")
    style_prefix = os.getenv(
        "OPENCODE_STYLE_PREFIX",
        "Respond in a natural spoken style, 2-4 short sentences, no markdown.",
    )

    record_seconds_env = os.getenv("RECORD_SECONDS", "")
    record_seconds = int(record_seconds_env) if record_seconds_env.strip() else None
    requested_audio_device_index = os.getenv("AUDIO_DEVICE_INDEX", "").strip()
    preferred_names_raw = os.getenv("AUDIO_DEVICE_NAME", "Razer Seiren Mini,MacBook Pro Microphone")
    preferred_names = parse_preferred_device_names(preferred_names_raw)
    audio_device_index, audio_device_name = choose_audio_device_interactive(requested_audio_device_index, preferred_names)

    print("Voice loop ready.")
    print(f"Audio input: [{audio_device_index}] {audio_device_name}")
    if record_seconds is None:
        print("Push-to-talk mode: press Enter to start recording, press Enter again to stop.")
    else:
        print(f"Fixed mode: press Enter to record {record_seconds}s.")
    print("Type /quit then Enter to exit.")

    while True:
        user_cmd = input("\n> ").strip().lower()
        if user_cmd in {"/quit", "quit", "exit"}:
            print("Bye.")
            return 0

        with tempfile.TemporaryDirectory(prefix="opencode-input-") as tmp_dir:
            wav_path = Path(tmp_dir) / "input.wav"

            try:
                if record_seconds is None:
                    input("Press Enter to start recording. ")
                    run_ffmpeg_push_to_talk(wav_path, audio_device_index)
                else:
                    print(f"Recording for {record_seconds}s...")
                    run_ffmpeg_record(wav_path, record_seconds, audio_device_index)
                time.sleep(0.1)

                transcript = deepgram_stt(wav_path, deepgram_api_key)
                if not transcript:
                    print("I did not catch that. Try again.")
                    continue
                print(f"You: {transcript}")

                answer = ask_opencode(transcript, opencode_model, style_prefix)
                spoken_answer = normalize_for_speech(answer)
                print(f"OpenCode: {spoken_answer}")

                try:
                    audio_file = minimax_tts_to_file(
                        spoken_answer,
                        minimax_api_key,
                        minimax_url,
                        minimax_model,
                        minimax_voice_id,
                        minimax_speed,
                        minimax_emotion,
                    )
                    play_audio(audio_file)
                except Exception as tts_error:
                    if tts_fallback_say:
                        print(f"MiniMax TTS failed ({tts_error}). Falling back to macOS say.")
                        play_text_with_say(spoken_answer, say_voice)
                    else:
                        raise
            except KeyboardInterrupt:
                print("\nInterrupted.")
                return 0
            except Exception as e:
                print(f"Error: {e}")


if __name__ == "__main__":
    sys.exit(main())
