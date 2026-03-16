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
import urllib.parse
from pathlib import Path


STATE_FILE = Path.home() / ".opencode_voice_transcribe_state.json"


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


def notify(title: str, message: str) -> None:
    script = f"display notification {json.dumps(message)} with title {json.dumps(title)}"
    subprocess.run(["osascript", "-e", script], capture_output=True)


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
        m = re.search(r"\[(\d+)\]\s+(.+)$", line)
        if m:
            devices.append((m.group(1), m.group(2).strip()))
    return devices


def parse_preferred_device_names(raw: str) -> list[str]:
    names = [part.strip() for part in raw.split(",") if part.strip()]
    return names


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

    preferred_words = ["microphone", "mic", "seiren", "headset", "airpods"]
    avoid_words = ["blackhole", "loom", "virtual", "iriun"]
    for idx, name in devices:
        lname = name.lower()
        if any(w in lname for w in preferred_words) and not any(w in lname for w in avoid_words):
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
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Deepgram error {e.code}: {body}") from e

    try:
        return payload["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
    except Exception as e:
        raise RuntimeError(f"Unexpected Deepgram response: {json.dumps(payload)[:500]}") from e


def pbcopy(text: str) -> None:
    completed = subprocess.run(["pbcopy"], input=text, text=True, capture_output=True)
    if completed.returncode != 0:
        err = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"pbcopy failed: {err}")


def get_audio_duration_seconds(audio_path: Path) -> float:
    if not shutil.which("ffprobe"):
        return 0.0
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        return 0.0
    try:
        return float((completed.stdout or "0").strip())
    except ValueError:
        return 0.0


def split_audio_into_chunks(audio_path: Path, chunk_seconds: int) -> list[Path]:
    chunk_dir = Path(tempfile.mkdtemp(prefix="opencode-voice-chunks-"))
    chunk_pattern = chunk_dir / "chunk_%03d.wav"
    cmd = [
        "ffmpeg",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(chunk_pattern),
        "-loglevel",
        "error",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        details = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"Failed to split long recording: {details}")

    chunks = sorted(chunk_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError("No audio chunks were created")
    return chunks


def transcribe_audio_file(
    wav_path: Path,
    deepgram_api_key: str,
    deepgram_model: str,
    deepgram_smart_format: bool,
    deepgram_detect_language: bool,
    deepgram_language: str,
    chunk_seconds: int,
) -> str:
    duration = get_audio_duration_seconds(wav_path)
    if duration <= 0 or duration <= chunk_seconds:
        return deepgram_stt(
            wav_path,
            deepgram_api_key,
            deepgram_model,
            deepgram_smart_format,
            deepgram_detect_language,
            deepgram_language,
        )

    chunks = split_audio_into_chunks(wav_path, chunk_seconds)
    transcripts: list[str] = []
    total = len(chunks)
    for i, chunk in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{total}...")
        part = deepgram_stt(
            chunk,
            deepgram_api_key,
            deepgram_model,
            deepgram_smart_format,
            deepgram_detect_language,
            deepgram_language,
        )
        if part:
            transcripts.append(part)
    return "\n".join(transcripts).strip()


def load_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state), encoding="utf-8")


def clear_state() -> None:
    if STATE_FILE.exists():
        STATE_FILE.unlink()


def start_recording(audio_device_index: str, audio_device_name: str) -> int:
    wav_path = Path(tempfile.gettempdir()) / f"opencode-voice-{int(time.time() * 1000)}.wav"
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
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    save_state(
        {
            "pid": proc.pid,
            "wav_path": str(wav_path),
            "started_at": int(time.time()),
            "audio_device_index": audio_device_index,
            "audio_device_name": audio_device_name,
        }
    )
    print("EVENT:START")
    print(f"Recording started on [{audio_device_index}] {audio_device_name}")
    notify("Voice STT", "Recording started")
    return 0


def stop_recording_and_transcribe(
    deepgram_api_key: str,
    deepgram_model: str,
    deepgram_smart_format: bool,
    deepgram_detect_language: bool,
    deepgram_language: str,
    deepgram_chunk_seconds: int,
) -> int:
    state = load_state()
    pid = state.get("pid")
    wav_path = Path(state.get("wav_path", ""))
    if not pid or not wav_path:
        print("No active recording found.")
        clear_state()
        return 1

    try:
        os.kill(pid, signal.SIGINT)
    except ProcessLookupError:
        pass

    print("EVENT:STOP")
    notify("Voice STT", "Recording stopped")

    time.sleep(0.6)
    for _ in range(10):
        if wav_path.exists() and wav_path.stat().st_size > 1024:
            break
        time.sleep(0.15)

    clear_state()

    if not wav_path.exists() or wav_path.stat().st_size <= 1024:
        print("Recording empty or missing.")
        print("EVENT:ERROR")
        notify("Voice STT", "Recording empty")
        return 1

    transcript = transcribe_audio_file(
        wav_path,
        deepgram_api_key,
        deepgram_model,
        deepgram_smart_format,
        deepgram_detect_language,
        deepgram_language,
        deepgram_chunk_seconds,
    )
    if not transcript:
        print("No transcript detected.")
        print("EVENT:ERROR")
        notify("Voice STT", "No transcript detected")
        return 1

    pbcopy(transcript)
    print("EVENT:DONE")
    print(f"Copied to clipboard: {transcript}")
    notify("Voice STT", "Transcription done and copied")
    return 0


def main() -> int:
    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")

    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg is required. Install with: brew install ffmpeg")
        return 1

    if not shutil.which("pbcopy"):
        print("Error: pbcopy is required (macOS)")
        return 1

    deepgram_api_key = require_env("DEEPGRAM_API_KEY")
    deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-3").strip() or "nova-3"
    deepgram_smart_format = os.getenv("DEEPGRAM_SMART_FORMAT", "true").strip().lower() in {"1", "true", "yes", "on"}
    deepgram_detect_language = os.getenv("DEEPGRAM_DETECT_LANGUAGE", "true").strip().lower() in {"1", "true", "yes", "on"}
    deepgram_language = os.getenv("DEEPGRAM_LANGUAGE", "").strip()
    deepgram_chunk_seconds = int(os.getenv("DEEPGRAM_CHUNK_SECONDS", "300"))
    requested_audio_device_index = os.getenv("AUDIO_DEVICE_INDEX", "").strip()
    preferred_names_raw = os.getenv("AUDIO_DEVICE_NAME", "Razer Seiren Mini,MacBook Pro Microphone")
    preferred_names = parse_preferred_device_names(preferred_names_raw)
    audio_device_index, audio_device_name = pick_audio_device_index(requested_audio_device_index, preferred_names)

    state = load_state()
    if state.get("pid"):
        return stop_recording_and_transcribe(
            deepgram_api_key,
            deepgram_model,
            deepgram_smart_format,
            deepgram_detect_language,
            deepgram_language,
            deepgram_chunk_seconds,
        )
    return start_recording(audio_device_index, audio_device_name)


if __name__ == "__main__":
    sys.exit(main())
