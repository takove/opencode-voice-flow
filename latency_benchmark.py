#!/usr/bin/env python3
import argparse
import json
import os
import re
import shutil
import subprocess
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


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "true" if default else "false").strip().lower()
    return raw in {"1", "true", "yes", "on"}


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
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return payload["results"]["channels"][0]["alternatives"][0]["transcript"].strip()


class ArgosTranslator:
    def __init__(self, from_code: str, to_code: str, auto_install: bool) -> None:
        import importlib

        self.argos_package = importlib.import_module("argostranslate.package")
        self.argos_translate = importlib.import_module("argostranslate.translate")
        self.from_code = from_code
        self.to_code = to_code
        self.auto_install = auto_install
        self.translation = self._load_translation()

    def _load_translation(self):
        installed_languages = self.argos_translate.get_installed_languages()
        from_lang = next((lang for lang in installed_languages if lang.code == self.from_code), None)
        to_lang = next((lang for lang in installed_languages if lang.code == self.to_code), None)
        if from_lang and to_lang:
            tr = from_lang.get_translation(to_lang)
            if tr is not None:
                return tr

        if not self.auto_install:
            raise RuntimeError(f"Argos package missing for {self.from_code}->{self.to_code}")

        self.argos_package.update_package_index()
        available = self.argos_package.get_available_packages()
        pkg = next(
            (
                p
                for p in available
                if getattr(p, "from_code", None) == self.from_code
                and getattr(p, "to_code", None) == self.to_code
            ),
            None,
        )
        if pkg is None:
            raise RuntimeError(f"No Argos package found for {self.from_code}->{self.to_code}")
        path = pkg.download()
        self.argos_package.install_from_path(path)

        installed_languages = self.argos_translate.get_installed_languages()
        from_lang = next((lang for lang in installed_languages if lang.code == self.from_code), None)
        to_lang = next((lang for lang in installed_languages if lang.code == self.to_code), None)
        if not from_lang or not to_lang:
            raise RuntimeError("Argos language load failed")
        tr = from_lang.get_translation(to_lang)
        if tr is None:
            raise RuntimeError("Argos translation object missing")
        return tr

    def translate(self, text: str) -> str:
        return (self.translation.translate(text) or "").strip()


def synth_test_audio(text: str, out_path: Path, voice: str = "") -> None:
    if not shutil.which("say"):
        raise RuntimeError("macOS say not found")

    with tempfile.TemporaryDirectory(prefix="latency-say-") as tmp:
        aiff_path = Path(tmp) / "input.aiff"
        cmd = ["say"]
        if voice:
            cmd.extend(["-v", voice])
        cmd.extend(["-o", str(aiff_path), text])
        completed = subprocess.run(cmd, capture_output=True, text=True)
        if completed.returncode != 0:
            raise RuntimeError((completed.stderr or completed.stdout or "say failed").strip())

        ff_cmd = [
            "ffmpeg",
            "-i",
            str(aiff_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            "-y",
            str(out_path),
            "-loglevel",
            "error",
        ]
        ff = subprocess.run(ff_cmd, capture_output=True, text=True)
        if ff.returncode != 0:
            raise RuntimeError((ff.stderr or ff.stdout or "ffmpeg failed").strip())


def split_wav(input_wav: Path, segment_seconds: float, out_dir: Path) -> list[Path]:
    out_pattern = out_dir / "chunk_%03d.wav"
    cmd = [
        "ffmpeg",
        "-i",
        str(input_wav),
        "-f",
        "segment",
        "-segment_time",
        f"{segment_seconds}",
        "-reset_timestamps",
        "1",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-y",
        str(out_pattern),
        "-loglevel",
        "error",
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "split failed").strip())
    return sorted(out_dir.glob("chunk_*.wav"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Deepgram + Argos latency")
    parser.add_argument("--text", default="And the Oscar goes to the best picture of the year.")
    parser.add_argument("--segment", type=float, default=float(os.getenv("LIVE_SEGMENT_SECONDS", "0.8")))
    parser.add_argument("--voice", default="")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    load_dotenv(base_dir / ".env")

    deepgram_api_key = require_env("DEEPGRAM_API_KEY")
    deepgram_model = os.getenv("DEEPGRAM_MODEL", "nova-3").strip() or "nova-3"
    deepgram_smart_format = parse_bool_env("DEEPGRAM_SMART_FORMAT", True)
    deepgram_detect_language = parse_bool_env("DEEPGRAM_DETECT_LANGUAGE", True)
    deepgram_language = os.getenv("DEEPGRAM_LANGUAGE", "").strip()
    source_language = os.getenv("LIVE_SOURCE_LANGUAGE", "en").strip() or "en"
    target_language = os.getenv("LIVE_TARGET_LANGUAGE", "es").strip() or "es"

    translator = ArgosTranslator(source_language, target_language, auto_install=True)

    with tempfile.TemporaryDirectory(prefix="latency-bench-") as tmp:
        tmp_dir = Path(tmp)
        input_wav = tmp_dir / "input.wav"
        synth_test_audio(args.text, input_wav, voice=args.voice)

        chunks_dir = tmp_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        chunks = split_wav(input_wav, args.segment, chunks_dir)
        if not chunks:
            raise RuntimeError("No chunks produced")

        stt_times: list[float] = []
        tr_times: list[float] = []
        printed = 0
        for idx, chunk in enumerate(chunks, start=1):
            t0 = time.perf_counter()
            transcript = deepgram_stt(
                chunk,
                deepgram_api_key,
                deepgram_model,
                deepgram_smart_format,
                deepgram_detect_language,
                deepgram_language,
            )
            t1 = time.perf_counter()

            translated = ""
            if transcript:
                translated = translator.translate(transcript)
            t2 = time.perf_counter()

            stt_ms = (t1 - t0) * 1000
            tr_ms = (t2 - t1) * 1000
            stt_times.append(stt_ms)
            tr_times.append(tr_ms)

            if transcript:
                printed += 1
                print(f"chunk {idx}: STT={stt_ms:.0f}ms TR={tr_ms:.0f}ms")
                print(f"  EN: {transcript}")
                print(f"  ES: {translated}")

        if printed == 0:
            print("No transcript text produced from benchmark input.")
            return 1

        avg_stt = sum(stt_times) / len(stt_times)
        avg_tr = sum(tr_times) / len(tr_times)
        avg_total = avg_stt + avg_tr
        e2e_caption_delay = avg_total + (args.segment * 1000)

        print("\n--- Latency Summary ---")
        print(f"segment_seconds: {args.segment}")
        print(f"avg_stt_ms: {avg_stt:.0f}")
        print(f"avg_translation_ms: {avg_tr:.0f}")
        print(f"avg_processing_ms: {avg_total:.0f}")
        print(f"estimated_end_to_end_caption_delay_ms: {e2e_caption_delay:.0f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
