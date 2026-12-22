"""Speech-to-text for a video's audio.

Engines
- English  → Groq Whisper (default, free API: whisper-large-v3-turbo) or local Whisper (TRANSCRIBE_ENGINE=whisper)
- Hinglish → Sarvam AI speech-to-text-translate (transcribes and translates to English)

Groq runs Whisper on its own hardware, so the app needs no local model and runs on small hosts.
Local Whisper is optional: `pip install -r requirements-whisper.txt` and set TRANSCRIBE_ENGINE=whisper.
"""
import os

import requests
from pydub import AudioSegment

from core.llm import groq_request

SARVAM_STT_TRANSLATE_URL = "https://api.sarvam.ai/speech-to-text-translate"

# Sarvam's sync STT-translate API rejects audio longer than 30s, so each chunk is
# sliced into 25s pieces (a 5s safety margin) before sending.
SARVAM_PIECE_SECONDS = 25

_whisper_model = None


def _env(name: str, default: str = "") -> str:
    # read at call time so keys loaded later (e.g. from Streamlit secrets) are picked up
    return os.getenv(name, default)


def english_engine() -> str:
    return _env("TRANSCRIBE_ENGINE", "groq").lower()


# ── Groq Whisper ──────────────────────────────────────────────────────────────
def transcribe_chunk_groq(chunk_path: str) -> str:
    # send compressed mono MP3 rather than WAV: a 10-minute part is ~4.8 MB, well under Groq's 25 MB limit
    mp3_path = os.path.splitext(chunk_path)[0] + ".mp3"
    AudioSegment.from_file(chunk_path).set_channels(1).export(mp3_path, format="mp3", bitrate="64k")
    try:
        with open(mp3_path, "rb") as f:
            resp = groq_request(
                "POST", "/audio/transcriptions",
                files={"file": (os.path.basename(mp3_path), f, "audio/mpeg")},
                data={"model": _env("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo"), "response_format": "json",
                      "temperature": "0"},
                timeout=300,
            )
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)
    return resp.json().get("text", "")


# ── Local Whisper (optional) ──────────────────────────────────────────────────
def transcribe_chunk_whisper(chunk_path: str) -> str:
    global _whisper_model
    try:
        import whisper  # optional dependency
    except ImportError as e:
        raise RuntimeError("TRANSCRIBE_ENGINE=whisper needs `pip install openai-whisper`.") from e

    if _whisper_model is None:
        name = _env("WHISPER_MODEL", "small")
        print(f"Loading Whisper model: {name} ...")
        _whisper_model = whisper.load_model(name)
    return _whisper_model.transcribe(chunk_path, task="transcribe")["text"]


# ── Sarvam AI (Hinglish → English) ────────────────────────────────────────────
def _send_to_sarvam(piece_path: str) -> str:
    """Send one ≤30s WAV file to Sarvam and return the English transcript."""
    with open(piece_path, "rb") as f:
        response = requests.post(
            SARVAM_STT_TRANSLATE_URL,
            headers={"api-subscription-key": _env("SARVAM_API_KEY")},
            files={"file": (os.path.basename(piece_path), f, "audio/wav")},
            data={"model": _env("SARVAM_STT_MODEL", "saaras:v2.5"), "with_diarization": "false"},
            timeout=120,
        )
    if not response.ok:
        raise RuntimeError(f"Sarvam transcription failed ({response.status_code}): {response.text[:300]}")
    return response.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk_path: str) -> str:
    if not _env("SARVAM_API_KEY"):
        raise RuntimeError("SARVAM_API_KEY is not set (needed for Hinglish videos).")

    audio = AudioSegment.from_wav(chunk_path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    parts = []
    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece_path = f"{chunk_path}_sv_{i}.wav"
        audio[start: start + piece_ms].export(piece_path, format="wav")
        try:
            parts.append(_send_to_sarvam(piece_path))
        finally:
            if os.path.exists(piece_path):
                os.remove(piece_path)
    return " ".join(p for p in parts if p).strip()


# ── Routing ───────────────────────────────────────────────────────────────────
def engine_name(language: str = "english") -> str:
    if language.lower() == "hinglish":
        return "Sarvam AI"
    return "Whisper (local)" if english_engine() == "whisper" else "Groq Whisper"


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    if language.lower() == "hinglish":
        return transcribe_chunk_sarvam(chunk_path)
    if english_engine() == "whisper":
        return transcribe_chunk_whisper(chunk_path)
    return transcribe_chunk_groq(chunk_path)


def transcribe_all(chunks: list, language: str = "english", on_progress=None) -> str:
    """Transcribe every chunk in order. `on_progress(done, total)` is called after each one."""
    print(f"Using {engine_name(language)} for transcription.")
    texts = []
    for i, chunk in enumerate(chunks):
        print(f"Transcribing chunk {i + 1}/{len(chunks)}...")
        texts.append(transcribe_chunk(chunk, language=language).strip())
        if on_progress:
            on_progress(i + 1, len(chunks))
    return " ".join(t for t in texts if t).strip()
