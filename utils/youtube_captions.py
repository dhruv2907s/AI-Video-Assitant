"""Get a YouTube video's transcript from Supadata when YouTube won't serve the audio to this server.

YouTube blocks most cloud-provider IPs, so a hosted app often can't download the audio. Supadata
fetches the video's existing captions from its own servers (or generates a transcript with AI when
there are none) and returns the text. Free tier: 100 requests a month, key at dash.supadata.ai.
"""
import os
import time

import requests

SUPADATA_URL = "https://api.supadata.ai/v1/transcript"


class CaptionsError(RuntimeError):
    pass


def captions_available() -> bool:
    return bool(os.getenv("SUPADATA_API_KEY"))


def _parse(body: dict) -> tuple[str, float]:
    content = body.get("content")
    if isinstance(content, str):
        return content.strip(), 0.0
    if isinstance(content, list):
        text = " ".join((seg.get("text") or "").strip() for seg in content).strip()
        end_ms = max(((seg.get("offset") or 0) + (seg.get("duration") or 0) for seg in content), default=0)
        return text, end_ms / 60000
    return "", 0.0


def fetch_transcript(url: str, timeout_s: int = 300) -> tuple[str, float, str]:
    """Return (transcript, minutes, language) for a YouTube link."""
    key = os.getenv("SUPADATA_API_KEY")
    if not key:
        raise CaptionsError("No SUPADATA_API_KEY set, so captions can't be used.")
    headers = {"x-api-key": key}

    r = requests.get(SUPADATA_URL, params={"url": url, "text": "false", "mode": "auto"}, headers=headers, timeout=60)
    if r.status_code == 202 or (r.ok and "jobId" in r.json()):
        # no captions on the video: Supadata transcribes it with AI as a job, so poll for the result
        job_id = r.json()["jobId"]
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            time.sleep(3)
            j = requests.get(f"{SUPADATA_URL}/{job_id}", headers=headers, timeout=60)
            if not j.ok:
                raise CaptionsError(f"Caption service error ({j.status_code}): {j.text[:200]}")
            body = j.json()
            if body.get("status") == "completed":
                text, minutes = _parse(body.get("result") or body)
                return text, minutes, (body.get("result") or {}).get("lang", "")
            if body.get("status") == "failed":
                raise CaptionsError(f"The caption service couldn't transcribe that video: {body.get('error', '')}")
        raise CaptionsError("The caption service took too long.")
    if r.status_code in (401, 403):
        raise CaptionsError("The caption service rejected the API key.")
    if r.status_code == 429:
        raise CaptionsError("The caption service's free monthly limit has been used up.")
    if not r.ok:
        raise CaptionsError(f"Couldn't get captions for that video ({r.status_code}): {r.text[:200]}")
    body = r.json()
    text, minutes = _parse(body)
    if not text:
        raise CaptionsError("That video has no transcript available.")
    return text, minutes, body.get("lang", "")
