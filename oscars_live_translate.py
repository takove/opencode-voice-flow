#!/usr/bin/env python3
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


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


def parse_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "true" if default else "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def list_avfoundation_audio_devices() -> list[tuple[str, str]]:
    cmd = ["ffmpeg", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    output = f"{completed.stdout}\n{completed.stderr}"
    devices: list[tuple[str, str]] = []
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
        match = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if match:
            devices.append((match.group(1), match.group(2).strip()))
    return devices


def parse_preferred_device_names(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def pick_audio_device_index(requested_index: str, preferred_names: list[str]) -> tuple[str, str]:
    devices = list_avfoundation_audio_devices()
    if not devices:
        return requested_index or "0", "(unknown device)"

    if requested_index:
        for idx, name in devices:
            if idx == requested_index:
                return idx, name

    for preferred in preferred_names:
        needle = preferred.lower()
        for idx, name in devices:
            if needle in name.lower():
                return idx, name

    preferred_words = ["microphone", "mic", "seiren", "headset", "airpods", "blackhole"]
    for idx, name in devices:
        lname = name.lower()
        if any(word in lname for word in preferred_words):
            return idx, name

    return devices[0]


def deepgram_stt(
    wav_path: Path,
    api_key: str,
    model: str,
    smart_format: bool,
    detect_language: bool,
    language: str,
) -> str:
    params = {
        "model": model,
        "smart_format": "true" if smart_format else "false",
        "detect_language": "true" if detect_language else "false",
    }
    if language:
        params["language"] = language
    query = urllib.parse.urlencode(params)
    url = f"https://api.deepgram.com/v1/listen?{query}"

    req = urllib.request.Request(
        url,
        data=wav_path.read_bytes(),
        headers={
            "Authorization": f"Token {api_key}",
            "Content-Type": "audio/wav",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Deepgram error {err.code}: {body}") from err

    try:
        return payload["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
    except Exception as err:
        raise RuntimeError(f"Unexpected Deepgram response: {json.dumps(payload)[:500]}") from err


def minimax_translate(
    text: str,
    api_key: str,
    api_url: str,
    model: str,
    source_language: str,
    target_language: str,
) -> str:
    system_prompt = (
        "You are a live TV subtitle translator. "
        f"Translate from {source_language} to {target_language}. "
        "Keep names and awards exact. Keep tone natural. "
        "Output only the translated text, no notes."
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
        "temperature": 0.2,
        "stream": False,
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
        with urllib.request.urlopen(req, timeout=60) as resp:
            response_json = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"MiniMax error {err.code}: {body}") from err

    text_candidates = []
    if isinstance(response_json, dict):
        if isinstance(response_json.get("reply"), str):
            text_candidates.append(response_json["reply"])

        choices = response_json.get("choices")
        if isinstance(choices, list):
            for item in choices:
                if not isinstance(item, dict):
                    continue
                message = item.get("message", {})
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    text_candidates.append(message["content"])
                if isinstance(item.get("text"), str):
                    text_candidates.append(item["text"])

        if isinstance(response_json.get("output_text"), str):
            text_candidates.append(response_json["output_text"])

    for candidate in text_candidates:
        cleaned = candidate.strip()
        if cleaned:
            return cleaned
    raise RuntimeError(f"Unexpected MiniMax response: {json.dumps(response_json)[:500]}")


def now_stamp() -> str:
    return time.strftime("%H:%M:%S")


def start_segment_recorder(audio_device_index: str, segment_seconds: int, out_dir: Path) -> subprocess.Popen:
    chunk_pattern = out_dir / "chunk_%06d.wav"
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
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-reset_timestamps",
        "1",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(chunk_pattern),
        "-loglevel",
        "error",
    ]
    return subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def process_chunk(
    chunk_path: Path,
    deepgram_api_key: str,
    deepgram_model: str,
    deepgram_smart_format: bool,
    deepgram_detect_language: bool,
    deepgram_language: str,
    minimax_api_key: str,
    minimax_api_url: str,
    minimax_model: str,
    source_language: str,
    target_language: str,
    min_chars: int,
) -> None:
    transcript = deepgram_stt(
        chunk_path,
        deepgram_api_key,
        deepgram_model,
        deepgram_smart_format,
        deepgram_detect_language,
        deepgram_language,
    )
    if not transcript or len(transcript.strip()) < min_chars:
        return

    translated = minimax_translate(
        transcript,
        minimax_api_key,
        minimax_api_url,
        minimax_model,
        source_language,
        target_language,
    )
    stamp = now_stamp()
    print(f"[{stamp}] {source_language.upper()}: {transcript}")
    print(f"[{stamp}] {target_language.upper()}: {translated}\n")


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")

    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg is required. Install with: brew install ffmpeg")
        return 1

    try:
        deepgram_api_key = require_env("DEEPGRAM_API_KEY")
        minimax_api_key = require_env("MINIMAX_API_KEY")
    except RuntimeError as err:
        print(f"Error: {err}")
        print("Copy .env.example to .env and set your API keys.")
        return 1

    deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-3").strip() or "nova-3"
    deepgram_smart_format = parse_bool("DEEPGRAM_SMART_FORMAT", True)
    deepgram_detect_language = parse_bool("DEEPGRAM_DETECT_LANGUAGE", True)
    deepgram_language = os.getenv("DEEPGRAM_LANGUAGE", "").strip()

    minimax_api_url = os.getenv("MINIMAX_TRANSLATE_API_URL", "https://api.minimax.io/v1/text/chatcompletion_v2").strip()
    minimax_model = os.getenv("MINIMAX_TRANSLATE_MODEL", "MiniMax-M2.5").strip() or "MiniMax-M2.5"
    source_language = os.getenv("LIVE_SOURCE_LANGUAGE", "en").strip() or "en"
    target_language = os.getenv("LIVE_TARGET_LANGUAGE", "es").strip() or "es"
    segment_seconds = int(os.getenv("LIVE_SEGMENT_SECONDS", "3"))
    min_chars = int(os.getenv("LIVE_MIN_CHARS", "4"))

    requested_audio_device_index = os.getenv("AUDIO_DEVICE_INDEX", "").strip()
    preferred_names_raw = os.getenv("AUDIO_DEVICE_NAME", "BlackHole,MacBook Pro Microphone")
    preferred_names = parse_preferred_device_names(preferred_names_raw)
    audio_device_index, audio_device_name = pick_audio_device_index(requested_audio_device_index, preferred_names)

    print("Live Oscars translator ready.")
    print(f"Audio input: [{audio_device_index}] {audio_device_name}")
    print(f"Mode: {source_language} -> {target_language} every ~{segment_seconds}s")
    print("Press Ctrl+C to stop.\n")

    with tempfile.TemporaryDirectory(prefix="oscars-live-translate-") as tmp_dir:
        out_dir = Path(tmp_dir)
        recorder = start_segment_recorder(audio_device_index, segment_seconds, out_dir)
        processed: set[Path] = set()
        try:
            while True:
                chunks = sorted(out_dir.glob("chunk_*.wav"))
                if len(chunks) > 1:
                    ready = chunks[:-1]
                else:
                    ready = []

                for chunk in ready:
                    if chunk in processed:
                        continue
                    processed.add(chunk)
                    try:
                        process_chunk(
                            chunk,
                            deepgram_api_key,
                            deepgram_model,
                            deepgram_smart_format,
                            deepgram_detect_language,
                            deepgram_language,
                            minimax_api_key,
                            minimax_api_url,
                            minimax_model,
                            source_language,
                            target_language,
                            min_chars,
                        )
                    except Exception as err:
                        print(f"[{now_stamp()}] Chunk error: {err}")

                if recorder.poll() is not None:
                    print("Recorder stopped unexpectedly.")
                    return 1
                time.sleep(0.35)
        except KeyboardInterrupt:
            print("\nStopping...")
            if recorder.poll() is None:
                recorder.send_signal(signal.SIGINT)
                try:
                    recorder.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    recorder.terminate()

            for chunk in sorted(out_dir.glob("chunk_*.wav")):
                if chunk in processed:
                    continue
                if not chunk.exists() or chunk.stat().st_size < 1024:
                    continue
                try:
                    process_chunk(
                        chunk,
                        deepgram_api_key,
                        deepgram_model,
                        deepgram_smart_format,
                        deepgram_detect_language,
                        deepgram_language,
                        minimax_api_key,
                        minimax_api_url,
                        minimax_model,
                        source_language,
                        target_language,
                        min_chars,
                    )
                except Exception:
                    pass

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
