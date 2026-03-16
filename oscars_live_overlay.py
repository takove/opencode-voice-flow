#!/usr/bin/env python3
import json
import importlib
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"


def _dotenv_value(name: str, default: str = "") -> str:
    path = BASE_DIR / ".env"
    if not path.exists():
        return default
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip('"').strip("'")
    return default


def _pick_preferred_venv_python() -> Path | None:
    mode = os.getenv("LIVE_MODE", "").strip().lower() or _dotenv_value("LIVE_MODE", "local").strip().lower()
    local_engine = os.getenv("LOCAL_TRANSLATOR_ENGINE", "").strip().lower() or _dotenv_value(
        "LOCAL_TRANSLATOR_ENGINE", "auto"
    ).strip().lower()

    wants_argos = mode == "deepgram_argos" or local_engine == "argos"
    if wants_argos:
        py313 = BASE_DIR / ".venv313" / "bin" / "python"
        if py313.exists():
            return py313

    default_venv = BASE_DIR / ".venv" / "bin" / "python"
    if default_venv.exists():
        return default_venv

    py313 = BASE_DIR / ".venv313" / "bin" / "python"
    if py313.exists():
        return py313
    return None


def maybe_reexec_into_project_venv() -> None:
    disable = os.getenv("LIVE_DISABLE_AUTO_VENV", "false").strip().lower() in {"1", "true", "yes", "on"}
    if disable:
        return

    venv_python = _pick_preferred_venv_python()
    if venv_python is None:
        return

    # If already in any virtual environment, keep current interpreter.
    if sys.prefix != sys.base_prefix:
        return

    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *sys.argv[1:]])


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

    text_candidates: list[str] = []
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


class CaptionStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._events: deque[dict[str, Any]] = deque(maxlen=400)
        self._next_id = 1

    def add(self, source_text: str, translated_text: str, source_language: str, target_language: str) -> None:
        with self._cond:
            event = {
                "id": self._next_id,
                "timestamp": now_stamp(),
                "source_language": source_language,
                "target_language": target_language,
                "source_text": source_text,
                "translated_text": translated_text,
            }
            self._next_id += 1
            self._events.append(event)
            self._cond.notify_all()

    def recent(self, n: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._events)[-n:]

    def wait_for_after(self, last_id: int, timeout: float) -> list[dict[str, Any]]:
        with self._cond:
            start = time.monotonic()
            while True:
                items = [ev for ev in self._events if int(ev.get("id", 0)) > last_id]
                if items:
                    return items
                elapsed = time.monotonic() - start
                remaining = timeout - elapsed
                if remaining <= 0:
                    return []
                self._cond.wait(timeout=remaining)


CAPTIONS = CaptionStore()


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class LocalWhisperTranscriber:
    def __init__(self, model_size: str, device: str, compute_type: str, language: str) -> None:
        self.language = language.strip() or None
        try:
            faster_whisper = importlib.import_module("faster_whisper")
        except Exception as err:
            raise RuntimeError(
                "Local mode requires faster-whisper. Install with: pip3 install faster-whisper"
            ) from err

        WhisperModel = getattr(faster_whisper, "WhisperModel")
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, wav_path: Path) -> str:
        segments, _ = self.model.transcribe(
            str(wav_path),
            beam_size=1,
            vad_filter=True,
            language=self.language,
            condition_on_previous_text=False,
            word_timestamps=False,
        )
        parts: list[str] = []
        for seg in segments:
            text = (getattr(seg, "text", "") or "").strip()
            if text:
                parts.append(text)
        return " ".join(parts).strip()


class LocalArgosTranslator:
    def __init__(self, from_code: str, to_code: str, auto_install: bool) -> None:
        logging.getLogger("stanza").setLevel(logging.ERROR)
        logging.getLogger("stanza.pipeline").setLevel(logging.ERROR)
        self.from_code = from_code
        self.to_code = to_code
        self.auto_install = auto_install
        self._translation = self._load_translation()

    def _load_translation(self) -> Any:
        try:
            argos_package = importlib.import_module("argostranslate.package")
            argos_translate = importlib.import_module("argostranslate.translate")
        except Exception as err:
            raise RuntimeError(
                "Local mode requires argostranslate. Install with: pip3 install argostranslate"
            ) from err

        installed_languages = argos_translate.get_installed_languages()
        from_lang = next((lang for lang in installed_languages if lang.code == self.from_code), None)
        to_lang = next((lang for lang in installed_languages if lang.code == self.to_code), None)

        if from_lang and to_lang:
            translation = from_lang.get_translation(to_lang)
            if translation is not None:
                return translation

        if not self.auto_install:
            raise RuntimeError(
                f"Argos language package missing for {self.from_code}->{self.to_code}. "
                "Set LOCAL_ARGOS_AUTO_INSTALL=true or install it manually."
            )

        argos_package.update_package_index()
        available = argos_package.get_available_packages()
        package = next(
            (
                p
                for p in available
                if getattr(p, "from_code", None) == self.from_code
                and getattr(p, "to_code", None) == self.to_code
            ),
            None,
        )
        if package is None:
            raise RuntimeError(f"No Argos package found for {self.from_code}->{self.to_code}")

        downloaded_path = package.download()
        argos_package.install_from_path(downloaded_path)

        installed_languages = argos_translate.get_installed_languages()
        from_lang = next((lang for lang in installed_languages if lang.code == self.from_code), None)
        to_lang = next((lang for lang in installed_languages if lang.code == self.to_code), None)
        if not from_lang or not to_lang:
            raise RuntimeError("Argos language installation succeeded but language lookup failed")
        translation = from_lang.get_translation(to_lang)
        if translation is None:
            raise RuntimeError("Argos translation object not available after install")
        return translation

    def translate(self, text: str) -> str:
        translated = self._translation.translate(text)
        return (translated or "").strip()


class LocalHFTranslator:
    def __init__(self, from_code: str, to_code: str, model_name: str = "") -> None:
        self.from_code = from_code
        self.to_code = to_code
        self.model_name = model_name.strip() or self._default_model_name(from_code, to_code)
        if not self.model_name:
            raise RuntimeError(
                f"No default HF model for {from_code}->{to_code}. Set LOCAL_HF_MODEL explicitly."
            )

        try:
            transformers = importlib.import_module("transformers")
        except Exception as err:
            raise RuntimeError(
                "HF fallback requires transformers. Install with: .venv/bin/python -m pip install transformers"
            ) from err

        AutoTokenizer = getattr(transformers, "AutoTokenizer")
        AutoModelForSeq2SeqLM = getattr(transformers, "AutoModelForSeq2SeqLM")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

    def _default_model_name(self, from_code: str, to_code: str) -> str:
        pairs = {
            ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
            ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
        }
        return pairs.get((from_code, to_code), "")

    def _translate_chunk(self, text: str) -> str:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        outputs = self.model.generate(
            **inputs,
            max_length=256,
            num_beams=1,
            do_sample=False,
            early_stopping=True,
        )
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return (decoded[0] if decoded else "").strip()

    def translate(self, text: str) -> str:
        clean = (text or "").strip()
        if not clean:
            return ""

        if len(clean) <= 240:
            return self._translate_chunk(clean)

        parts = re.split(r"(?<=[.!?])\s+", clean)
        translated_parts: list[str] = []
        for part in parts:
            segment = part.strip()
            if not segment:
                continue
            translated_parts.append(self._translate_chunk(segment))
        return " ".join([p for p in translated_parts if p]).strip()


class OverlayHandler(BaseHTTPRequestHandler):
    server_version = "OscarsOverlay/1.0"

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self._serve_index()
            return
        if self.path == "/health":
            self._write_json(200, {"ok": True})
            return
        if self.path == "/captions":
            self._write_json(200, {"items": CAPTIONS.recent(40)})
            return
        if self.path.startswith("/events"):
            self._serve_sse()
            return
        self.send_response(404)
        self.end_headers()

    def _serve_index(self) -> None:
        html_path = WEB_DIR / "oscars_overlay.html"
        if not html_path.exists():
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"Missing web/oscars_overlay.html")
            return
        body = html_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _serve_sse(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        params = urllib.parse.parse_qs(parsed.query)
        try:
            last_id = int(params.get("last_id", ["0"])[0])
        except ValueError:
            last_id = 0

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                events = CAPTIONS.wait_for_after(last_id, timeout=15)
                if not events:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue
                for ev in events:
                    ev_id = int(ev.get("id", 0))
                    payload = json.dumps(ev, ensure_ascii=False)
                    self.wfile.write(f"id: {ev_id}\n".encode("utf-8"))
                    self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_id = ev_id
        except (BrokenPipeError, ConnectionResetError):
            return

    def _write_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return


def start_segment_recorder(audio_device_index: str, segment_seconds: float, out_dir: Path) -> subprocess.Popen:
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
        f"{segment_seconds}",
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


def try_open_browser(url: str) -> None:
    if not shutil.which("open"):
        return
    subprocess.run(["open", url], capture_output=True)


def list_ready_chunks(out_dir: Path, processed: set[Path], stable_seconds: float) -> list[Path]:
    now = time.time()
    ready: list[Path] = []
    for chunk in sorted(out_dir.glob("chunk_*.wav")):
        if chunk in processed:
            continue
        try:
            stat = chunk.stat()
        except FileNotFoundError:
            continue
        if stat.st_size < 1024:
            continue
        if (now - stat.st_mtime) < stable_seconds:
            continue
        ready.append(chunk)
    return ready


def normalize_snippet(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


class DeepgramStreamingSTT:
    def __init__(
        self,
        api_key: str,
        model: str,
        smart_format: bool,
        detect_language: bool,
        language: str,
        audio_device_index: str,
        endpointing_ms: int,
        interim_results: bool,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.smart_format = smart_format
        self.detect_language = detect_language
        self.language = language
        self.audio_device_index = audio_device_index
        self.endpointing_ms = endpointing_ms
        self.interim_results = interim_results

        self._events: queue.Queue[dict[str, Any]] = queue.Queue()
        self._stop = threading.Event()
        self._ws = None
        self._ffmpeg_proc: subprocess.Popen | None = None
        self._rx_thread: threading.Thread | None = None
        self._tx_thread: threading.Thread | None = None
        self._started_at = 0.0
        self._last_rx_at = 0.0
        self._last_tx_at = 0.0

    def _build_url(self) -> str:
        params = {
            "model": self.model,
            "interim_results": "true" if self.interim_results else "false",
            "endpointing": str(self.endpointing_ms),
            "smart_format": "true" if self.smart_format else "false",
            "encoding": "linear16",
            "sample_rate": "16000",
            "channels": "1",
        }
        if self.detect_language:
            params["detect_language"] = "true"
        if self.language:
            params["language"] = self.language
        return f"wss://api.deepgram.com/v1/listen?{urllib.parse.urlencode(params)}"

    def start(self) -> None:
        try:
            websocket = importlib.import_module("websocket")
        except Exception as err:
            raise RuntimeError(
                "Streaming mode requires websocket-client. Install with: .venv313/bin/python -m pip install websocket-client"
            ) from err

        url = self._build_url()
        self._ws = websocket.create_connection(
            url,
            header=[f"Authorization: Token {self.api_key}"],
            timeout=2,
            enable_multithread=True,
        )

        cmd = [
            "ffmpeg",
            "-f",
            "avfoundation",
            "-i",
            f":{self.audio_device_index}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-loglevel",
            "error",
            "pipe:1",
        ]
        self._ffmpeg_proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        now = time.monotonic()
        self._started_at = now
        self._last_rx_at = now
        self._last_tx_at = now

        def rx_loop() -> None:
            if self._ws is None:
                return
            while not self._stop.is_set():
                try:
                    raw = self._ws.recv()
                except Exception:
                    return
                if not raw:
                    continue
                if isinstance(raw, bytes):
                    continue
                try:
                    msg = json.loads(raw)
                except Exception:
                    continue
                ch = msg.get("channel", {})
                alternatives = ch.get("alternatives", []) if isinstance(ch, dict) else []
                transcript = ""
                if alternatives and isinstance(alternatives[0], dict):
                    transcript = (alternatives[0].get("transcript") or "").strip()
                if not transcript:
                    continue
                self._events.put(
                    {
                        "transcript": transcript,
                        "is_final": bool(msg.get("is_final", False)),
                        "speech_final": bool(msg.get("speech_final", False)),
                    }
                )
                self._last_rx_at = time.monotonic()

        def tx_loop() -> None:
            if self._ws is None or self._ffmpeg_proc is None or self._ffmpeg_proc.stdout is None:
                return
            ABNF = websocket.ABNF
            while not self._stop.is_set():
                try:
                    chunk = self._ffmpeg_proc.stdout.read(3200)
                except Exception:
                    return
                if not chunk:
                    return
                try:
                    self._ws.send(chunk, opcode=ABNF.OPCODE_BINARY)
                    self._last_tx_at = time.monotonic()
                except Exception:
                    return

        self._rx_thread = threading.Thread(target=rx_loop, daemon=True)
        self._tx_thread = threading.Thread(target=tx_loop, daemon=True)
        self._rx_thread.start()
        self._tx_thread.start()

    def poll_events(self, max_items: int = 100) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for _ in range(max_items):
            try:
                items.append(self._events.get_nowait())
            except queue.Empty:
                break
        return items

    def stop(self) -> None:
        self._stop.set()
        if self._ffmpeg_proc is not None and self._ffmpeg_proc.poll() is None:
            self._ffmpeg_proc.send_signal(signal.SIGINT)
            try:
                self._ffmpeg_proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._ffmpeg_proc.terminate()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass

    def is_healthy(self, stale_seconds: float = 6.0) -> bool:
        if self._ffmpeg_proc is None:
            return False
        if self._ffmpeg_proc.poll() is not None:
            return False
        if self._rx_thread is None or not self._rx_thread.is_alive():
            return False
        if self._tx_thread is None or not self._tx_thread.is_alive():
            return False
        now = time.monotonic()
        # If we have not sent audio for too long, stream is likely broken.
        if (now - self._last_tx_at) > stale_seconds:
            return False
        return True


def run() -> int:
    load_dotenv(BASE_DIR / ".env")

    if not shutil.which("ffmpeg"):
        print("Error: ffmpeg is required. Install with: brew install ffmpeg")
        return 1

    mode = os.getenv("LIVE_MODE", "local").strip().lower()
    if mode == "deepgram_argos":
        mode = "local"
        os.environ["LOCAL_TRANSLATOR_ENGINE"] = "argos"

    stt_provider = os.getenv("LIVE_STT_PROVIDER", "").strip().lower()
    translate_provider = os.getenv("LIVE_TRANSLATION_PROVIDER", "").strip().lower()
    if stt_provider == "deepgram" and translate_provider == "argos":
        mode = "local"
        os.environ["LOCAL_TRANSLATOR_ENGINE"] = "argos"
        os.environ["LOCAL_FORCE_DEEPGRAM_STT"] = "true"

    if mode not in {"local", "cloud"}:
        print("Error: LIVE_MODE must be 'local', 'cloud', or 'deepgram_argos'")
        return 1

    source_language = os.getenv("LIVE_SOURCE_LANGUAGE", "en").strip() or "en"
    target_language = os.getenv("LIVE_TARGET_LANGUAGE", "es").strip() or "es"
    segment_seconds = float(os.getenv("LIVE_SEGMENT_SECONDS", "1.0"))
    min_chars = int(os.getenv("LIVE_MIN_CHARS", "4"))
    chunk_stable_seconds = float(os.getenv("LIVE_CHUNK_STABLE_SECONDS", "0.18"))
    aggregate_translation = parse_bool("LIVE_AGGREGATE_TRANSLATION", True)
    aggregate_seconds = float(os.getenv("LIVE_AGGREGATE_SECONDS", "0.9"))
    min_flush_chars = int(os.getenv("LIVE_MIN_FLUSH_CHARS", "16"))
    use_streaming_stt = parse_bool("DEEPGRAM_USE_STREAMING", True) and stt_provider == "deepgram"

    use_deepgram_stt = mode == "cloud" or parse_bool("LOCAL_FORCE_DEEPGRAM_STT", False)

    cloud_cfg: dict[str, Any] = {}
    local_cfg: dict[str, Any] = {}
    if use_deepgram_stt:
        try:
            cloud_cfg["deepgram_api_key"] = require_env("DEEPGRAM_API_KEY")
            if mode == "cloud":
                cloud_cfg["minimax_api_key"] = require_env("MINIMAX_API_KEY")
        except RuntimeError as err:
            print(f"Error: {err}")
            return 1

        cloud_cfg["deepgram_model"] = os.getenv("DEEPGRAM_MODEL", "nova-3").strip() or "nova-3"
        cloud_cfg["deepgram_smart_format"] = parse_bool("DEEPGRAM_SMART_FORMAT", True)
        cloud_cfg["deepgram_detect_language"] = parse_bool("DEEPGRAM_DETECT_LANGUAGE", True)
        cloud_cfg["deepgram_language"] = os.getenv("DEEPGRAM_LANGUAGE", "").strip()
        if mode == "cloud":
            cloud_cfg["minimax_api_url"] = os.getenv(
                "MINIMAX_TRANSLATE_API_URL", "https://api.minimax.io/v1/text/chatcompletion_v2"
            ).strip()
            cloud_cfg["minimax_model"] = os.getenv("MINIMAX_TRANSLATE_MODEL", "MiniMax-M2.5").strip() or "MiniMax-M2.5"

    if mode == "local":
        if not use_deepgram_stt:
            local_cfg["transcriber"] = LocalWhisperTranscriber(
                model_size=os.getenv("LOCAL_WHISPER_MODEL", "small").strip() or "small",
                device=os.getenv("LOCAL_WHISPER_DEVICE", "auto").strip() or "auto",
                compute_type=os.getenv("LOCAL_WHISPER_COMPUTE_TYPE", "int8").strip() or "int8",
                language=os.getenv("LOCAL_WHISPER_LANGUAGE", source_language).strip() or source_language,
            )
        local_engine = os.getenv("LOCAL_TRANSLATOR_ENGINE", "auto").strip().lower() or "auto"
        if local_engine not in {"auto", "argos", "hf"}:
            print("Error: LOCAL_TRANSLATOR_ENGINE must be one of: auto, argos, hf")
            return 1

        if local_engine in {"auto", "argos"}:
            try:
                local_cfg["translator"] = LocalArgosTranslator(
                    from_code=source_language,
                    to_code=target_language,
                    auto_install=parse_bool("LOCAL_ARGOS_AUTO_INSTALL", True),
                )
                local_cfg["translator_engine"] = "argos"
            except Exception as err:
                if local_engine == "argos":
                    raise
                print(f"Argos unavailable, falling back to HF model translation: {err}")

        if "translator" not in local_cfg:
            local_cfg["translator"] = LocalHFTranslator(
                from_code=source_language,
                to_code=target_language,
                model_name=os.getenv("LOCAL_HF_MODEL", ""),
            )
            local_cfg["translator_engine"] = "hf"

    web_host = os.getenv("LIVE_WEB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    web_port = int(os.getenv("LIVE_WEB_PORT", "8765"))
    auto_open = parse_bool("LIVE_WEB_AUTO_OPEN", True)

    requested_audio_device_index = os.getenv("AUDIO_DEVICE_INDEX", "").strip()
    preferred_names_raw = os.getenv("AUDIO_DEVICE_NAME", "BlackHole,Razer Seiren Mini,MacBook Pro Microphone")
    preferred_names = parse_preferred_device_names(preferred_names_raw)
    audio_device_index, audio_device_name = pick_audio_device_index(requested_audio_device_index, preferred_names)

    server = QuietThreadingHTTPServer((web_host, web_port), OverlayHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://{web_host}:{web_port}"
    print("Live overlay ready.")
    print(f"Audio input: [{audio_device_index}] {audio_device_name}")
    print(f"Mode: {mode}")
    if use_deepgram_stt:
        print(f"STT: deepgram ({'streaming' if use_streaming_stt else 'chunked'})")
    else:
        print("STT: local-whisper")
    if mode == "local":
        print(f"Translator engine: {local_cfg.get('translator_engine', 'unknown')}")
    print(f"Translate: {source_language} -> {target_language} every ~{segment_seconds}s")
    print(f"Open fullscreen overlay: {url}")
    print("Press Ctrl+Cmd+F in browser for native fullscreen. Ctrl+C here stops everything.\n")

    if auto_open:
        try_open_browser(url)

    pending_source = ""
    pending_since = 0.0

    def maybe_translate_and_emit(source_text: str) -> None:
        nonlocal pending_source, pending_since
        if not source_text or len(source_text.strip()) < min_chars:
            return

        source_for_translation = source_text.strip()
        if aggregate_translation:
            now = time.monotonic()
            incoming = source_for_translation

            pending_norm = normalize_snippet(pending_source)
            incoming_norm = normalize_snippet(incoming)
            if incoming_norm and incoming_norm in pending_norm:
                return

            if not pending_source:
                pending_since = now
            pending_source = f"{pending_source} {incoming}".strip()

            ends_sentence = bool(re.search(r"[.!?]\s*$", pending_source))
            aged = (now - pending_since) >= aggregate_seconds
            long_enough = len(pending_source) >= min_flush_chars
            too_long = len(pending_source) >= 120
            token_count = len(re.findall(r"[A-Za-z0-9']+", pending_source))
            meaningful = token_count >= 3
            should_flush = ends_sentence or too_long or (aged and long_enough and meaningful)
            if not should_flush:
                return

            source_for_translation = pending_source
            pending_source = ""
            pending_since = 0.0

        if mode == "cloud":
            translated = minimax_translate(
                source_for_translation,
                cloud_cfg["minimax_api_key"],
                cloud_cfg["minimax_api_url"],
                cloud_cfg["minimax_model"],
                source_language,
                target_language,
            )
        else:
            translated = local_cfg["translator"].translate(source_for_translation)

        CAPTIONS.add(source_for_translation, translated, source_language, target_language)
        stamp = now_stamp()
        print(f"[{stamp}] {source_language.upper()}: {source_for_translation}")
        print(f"[{stamp}] {target_language.upper()}: {translated}")

    if use_deepgram_stt and use_streaming_stt:
        stale_seconds = float(os.getenv("DEEPGRAM_STREAM_STALE_SECONDS", "6.0"))
        reconnect_cooldown = float(os.getenv("DEEPGRAM_RECONNECT_COOLDOWN_SECONDS", "0.8"))

        def make_stream() -> DeepgramStreamingSTT:
            return DeepgramStreamingSTT(
                api_key=cloud_cfg["deepgram_api_key"],
                model=cloud_cfg["deepgram_model"],
                smart_format=cloud_cfg["deepgram_smart_format"],
                detect_language=cloud_cfg["deepgram_detect_language"],
                language=cloud_cfg["deepgram_language"],
                audio_device_index=audio_device_index,
                endpointing_ms=int(os.getenv("DEEPGRAM_ENDPOINTING_MS", "300")),
                interim_results=parse_bool("DEEPGRAM_INTERIM_RESULTS", True),
            )

        stream = make_stream()
        try:
            stream.start()
            while True:
                events = stream.poll_events()
                for ev in events:
                    is_final = bool(ev.get("is_final", False))
                    speech_final = bool(ev.get("speech_final", False))
                    transcript = (ev.get("transcript") or "").strip()
                    if not transcript:
                        continue
                    if not is_final:
                        continue
                    maybe_translate_and_emit(transcript)
                    if speech_final and pending_source:
                        maybe_translate_and_emit(pending_source)

                if not stream.is_healthy(stale_seconds=stale_seconds):
                    print(f"[{now_stamp()}] Streaming STT became unhealthy, reconnecting...")
                    stream.stop()
                    time.sleep(reconnect_cooldown)
                    stream = make_stream()
                    stream.start()

                time.sleep(0.02)
        except KeyboardInterrupt:
            print("\nStopping...")
        finally:
            stream.stop()
            server.shutdown()
            server.server_close()
    else:
        with tempfile.TemporaryDirectory(prefix="oscars-live-overlay-") as tmp_dir:
            out_dir = Path(tmp_dir)
            recorder = start_segment_recorder(audio_device_index, segment_seconds, out_dir)
            processed: set[Path] = set()
            max_processed = 200

            try:
                while True:
                    ready = list_ready_chunks(out_dir, processed, chunk_stable_seconds)

                    for chunk in ready:
                        if chunk in processed:
                            continue
                        processed.add(chunk)
                        if len(processed) > max_processed:
                            processed = set(sorted(processed, key=lambda p: p.name)[-max_processed:])
                        try:
                            if use_deepgram_stt:
                                transcript = deepgram_stt(
                                    chunk,
                                    cloud_cfg["deepgram_api_key"],
                                    cloud_cfg["deepgram_model"],
                                    cloud_cfg["deepgram_smart_format"],
                                    cloud_cfg["deepgram_detect_language"],
                                    cloud_cfg["deepgram_language"],
                                )
                            else:
                                transcript = local_cfg["transcriber"].transcribe(chunk)
                            maybe_translate_and_emit(transcript)
                        except Exception as err:
                            print(f"[{now_stamp()}] Chunk error: {err}")

                    if recorder.poll() is not None:
                        print("Recorder stopped unexpectedly.")
                        return 1
                    time.sleep(0.05)
            except KeyboardInterrupt:
                print("\nStopping...")
            finally:
                if recorder.poll() is None:
                    recorder.send_signal(signal.SIGINT)
                    try:
                        recorder.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        recorder.terminate()
                server.shutdown()
                server.server_close()

    return 0


if __name__ == "__main__":
    maybe_reexec_into_project_venv()
    sys.exit(run())
