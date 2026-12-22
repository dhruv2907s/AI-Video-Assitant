"""Groq chat client (free tier) with automatic waiting when the rate limit is hit.

Groq's free plan allows roughly 30 requests and ~8K tokens per minute per model, so long videos
can briefly hit the limit. When Groq answers 429 we wait the time it asks for and try again.
Groq retires models from time to time, so unless GROQ_MODEL is set we ask which models this key
can use and take the first available one from GROQ_PREFERRED.
"""
import json
import os
import re
import time

import requests

GROQ_BASE = "https://api.groq.com/openai/v1"
GROQ_PREFERRED = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
_model_pick: str | None = None


class LLMError(RuntimeError):
    pass


def _key() -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is not set (get a free key at console.groq.com).")
    return key


def _wait_seconds(resp: requests.Response, attempt: int) -> float:
    for h in ("retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        v = resp.headers.get(h)
        if v:
            m = re.match(r"(?:(\d+)m)?([\d.]+)(ms|s)?", v.strip())
            if m:
                mins, num, unit = m.group(1), float(m.group(2)), m.group(3) or "s"
                secs = (int(mins) * 60 if mins else 0) + (num / 1000 if unit == "ms" else num)
                return min(max(secs, 1.0) + 0.5, 65)
    return min(5 * (attempt + 1), 60)


def groq_request(method: str, path: str, *, retries: int = 8, **kwargs) -> requests.Response:
    """Call Groq, waiting and retrying on 429 (rate limit) and 5xx."""
    headers = {"Authorization": f"Bearer {_key()}", **kwargs.pop("headers", {})}
    for attempt in range(retries):
        resp = requests.request(method, f"{GROQ_BASE}{path}", headers=headers, timeout=kwargs.pop("timeout", 180), **kwargs)
        if resp.status_code == 429 or resp.status_code >= 500:
            if attempt == retries - 1:
                break
            time.sleep(_wait_seconds(resp, attempt))
            # files must be rewound before resending
            for f in (kwargs.get("files") or {}).values():
                if isinstance(f, tuple) and hasattr(f[1], "seek"):
                    f[1].seek(0)
            continue
        if resp.status_code in (401, 403):
            raise LLMError("Groq rejected the API key. Check GROQ_API_KEY.")
        if not resp.ok:
            raise LLMError(f"Groq error ({resp.status_code}): {resp.text[:300]}")
        return resp
    raise LLMError("Groq's free-tier rate limit is busy right now. Please try again in a minute.")


def model() -> str:
    global _model_pick
    if os.getenv("GROQ_MODEL"):
        return os.environ["GROQ_MODEL"]
    if _model_pick:
        return _model_pick
    try:
        ids = {m["id"] for m in groq_request("GET", "/models", timeout=15).json().get("data", [])}
        _model_pick = next((m for m in GROQ_PREFERRED if m in ids), GROQ_PREFERRED[0])
    except LLMError:
        raise
    except Exception:
        return GROQ_PREFERRED[0]
    return _model_pick


def _clean(text: str) -> str:
    # some reasoning models put their thinking in <think> tags; never show that
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def chat(system: str, user: str, *, max_tokens: int = 1500, temperature: float = 0.3, json_mode: bool = False) -> str:
    m = model()
    body = {
        "model": m,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if m.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"   # keep reasoning short: it counts towards the token limit
        body["include_reasoning"] = False
    elif m.startswith("qwen/"):
        body["reasoning_format"] = "hidden"
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    data = groq_request("POST", "/chat/completions", json=body).json()
    return _clean(data["choices"][0]["message"].get("content") or "")


def chat_json(system: str, user: str, **kw) -> dict:
    """Ask for a JSON object; tolerate models that wrap it in prose or code fences."""
    try:
        raw = chat(system, user, json_mode=True, **kw)
    except LLMError as e:
        if "response_format" not in str(e) and "json" not in str(e).lower():
            raise
        # this model doesn't support JSON mode: ask in plain text and parse it ourselves
        raw = chat(system + "\nReply with the JSON object only.", user, **kw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    raise LLMError("The AI model returned something that wasn't valid JSON. Please try again.")
