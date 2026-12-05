"""
Live external provider verification script for SpeakWise AI (Stage 2A).

Verifies:
1. Firebase Admin SDK service-account initialization.
2. Real API call to Gemini (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`).
3. Real API call to Groq Whisper (`GROQ_STT_MODEL`, default `whisper-large-v3-turbo`).

Exits with status code 0 ONLY if all real provider checks succeed.
Never prints API keys, tokens, or credential contents.
"""

import io
import math
import struct
import sys
import wave
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402
from groq import Groq  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.core.security import ensure_firebase_initialized  # noqa: E402


def _build_one_second_test_wav(sample_rate: int = 16000) -> bytes:
    """Generates a valid 1.0-second 16 kHz 16-bit mono PCM WAV in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        frames = bytearray()
        for i in range(sample_rate):
            sample = int(2000 * math.sin(2.0 * math.pi * 440.0 * (i / sample_rate)))
            frames.extend(struct.pack("<h", sample))
        wf.writeframes(bytes(frames))
    return buf.getvalue()


def verify_firebase() -> bool:
    settings = get_settings()
    cred_path = settings.resolve_firebase_credentials_path()
    if not cred_path.is_file():
        print(
            "[FAIL] Firebase Admin: service-account JSON file not found at configured "
            "FIREBASE_CREDENTIALS_PATH."
        )
        return False
    try:
        ensure_firebase_initialized(settings)
        print("[PASS] Firebase Admin: initialized service-account credentials.")
        return True
    except Exception as exc:
        print(f"[FAIL] Firebase Admin initialization failed ({type(exc).__name__}).")
        return False


def verify_gemini() -> bool:
    settings = get_settings()
    model_name = settings.gemini_model
    if not settings.gemini_api_key or not settings.gemini_api_key.strip():
        print(
            f"[FAIL] Gemini ({model_name}): GEMINI_API_KEY is empty in backend/.env."
        )
        return False

    try:
        client = genai.Client(
            api_key=settings.gemini_api_key.strip(),
            http_options={"timeout": settings.gemini_timeout_seconds * 1000},
        )
        response = client.models.generate_content(
            model=model_name,
            contents="Reply with the exact phrase: SpeakWise Gemini check passed.",
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=32,
            ),
        )
        reply = (getattr(response, "text", None) or "").strip()
        if not reply:
            print(f"[FAIL] Gemini ({model_name}): call returned empty text.")
            return False
        print(f"[PASS] Gemini ({model_name}): real API call succeeded -> {reply!r}")
        return True
    except Exception as exc:
        code = getattr(exc, "code", None)
        code_info = f", status={code}" if code is not None else ""
        print(
            f"[FAIL] Gemini ({model_name}): real API request failed "
            f"({type(exc).__name__}{code_info})."
        )
        return False


def verify_groq() -> bool:
    settings = get_settings()
    stt_model = settings.groq_stt_model
    if not settings.groq_api_key or not settings.groq_api_key.strip():
        print(f"[FAIL] Groq ({stt_model}): GROQ_API_KEY is empty in backend/.env.")
        return False

    try:
        client = Groq(
            api_key=settings.groq_api_key.strip(),
            timeout=float(settings.groq_timeout_seconds),
            max_retries=0,
        )
        wav_bytes = _build_one_second_test_wav()
        response = client.audio.transcriptions.create(
            model=stt_model,
            file=("probe.wav", wav_bytes),
            language="en",
            response_format="verbose_json",
        )
        duration = getattr(response, "duration", None)
        print(
            f"[PASS] Groq ({stt_model}): real STT API call succeeded "
            f"(audio duration={duration}s)."
        )
        return True
    except Exception as exc:
        status_code = getattr(exc, "status_code", None)
        code_info = f", status={status_code}" if status_code is not None else ""
        print(
            f"[FAIL] Groq ({stt_model}): real STT API request failed "
            f"({type(exc).__name__}{code_info})."
        )
        return False


def main() -> int:
    print("=== SpeakWise AI Stage 2A Live Provider Verification ===")
    fb_ok = verify_firebase()
    gemini_ok = verify_gemini()
    groq_ok = verify_groq()

    if fb_ok and gemini_ok and groq_ok:
        print("=== RESULT: ALL LIVE PROVIDER CHECKS SUCCEEDED ===")
        return 0

    print(
        "=== RESULT: PROVIDER VERIFICATION INCOMPLETE / FAILED "
        "(configure local credentials in backend/.env and re-run) ==="
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
