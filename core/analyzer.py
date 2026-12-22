"""Title, summary, key points, action items and open questions from a transcript, via Groq.

To stay inside Groq's free-tier token limits, the transcript is read once: each ~2,000-token
section gets one call that extracts everything at the same time, and a final call merges the
sections (and writes the title). A short video is a single call.
"""
import json

from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.llm import chat_json

SECTION_CHARS = 8000  # ≈ 2,000 tokens

SECTION_PROMPT = """You analyse transcripts of videos of any kind: lectures, meetings, tutorials,
podcasts, interviews or talks. From the transcript section you are given, return a JSON object:
{
  "summary": [up to 6 short bullet points covering what this section says],
  "key_points": [the main ideas, conclusions, findings or decisions worth remembering],
  "action_items": [{"task": "...", "owner": "name or Not specified", "deadline": "date or Not specified"}],
  "open_questions": [questions or problems left unresolved or for follow-up]
}
Only include what is actually in the transcript. Use empty lists when there is nothing.
Write in English even if the transcript is not."""

MERGE_PROMPT = """You are given JSON notes extracted from consecutive sections of one video's
transcript. Merge them into a single JSON object for the whole video:
{
  "title": "a short, specific title for the video (max 8 words, no quotes)",
  "summary": [5 to 8 bullet points summarising the whole video in order],
  "key_points": [the most important key points, duplicates merged, at most 10],
  "action_items": [{"task": "...", "owner": "...", "deadline": "..."}],
  "open_questions": [unresolved questions, duplicates merged]
}
Keep only what the notes support. Use empty lists when there is nothing."""

TITLE_HINT = '\nAlso include "title": a short, specific title for the video (max 8 words, no quotes).'


def _as_list(v) -> list:
    return v if isinstance(v, list) else ([v] if v else [])


def _fmt(result: dict) -> dict:
    summary = [str(s).strip() for s in _as_list(result.get("summary")) if str(s).strip()]
    points = [str(s).strip() for s in _as_list(result.get("key_points")) if str(s).strip()]
    questions = [str(s).strip() for s in _as_list(result.get("open_questions")) if str(s).strip()]
    actions = []
    for a in _as_list(result.get("action_items")):
        if isinstance(a, dict) and str(a.get("task", "")).strip():
            actions.append(
                f"{a['task'].strip()} — Owner: {str(a.get('owner') or 'Not specified').strip()}"
                f" — Deadline: {str(a.get('deadline') or 'Not specified').strip()}"
            )
        elif isinstance(a, str) and a.strip():
            actions.append(a.strip())

    def numbered(items, empty):
        return "\n".join(f"{i}. {t}" for i, t in enumerate(items, 1)) if items else empty

    return {
        "title": str(result.get("title") or "Untitled video").strip().strip('"') or "Untitled video",
        "summary": "\n".join(f"- {s}" for s in summary) or "No summary available.",
        "key_decisions": numbered(points, "No key points found."),
        "action_items": numbered(actions, "No action items found."),
        "open_questions": numbered(questions, "No open questions found."),
        "counts": {"key_decisions": len(points), "action_items": len(actions), "open_questions": len(questions)},
    }


def analyze(transcript: str, on_progress=None) -> dict:
    """Returns title, summary, key_decisions (key points), action_items, open_questions and counts.
    `on_progress(done, total)` is called after each section."""
    sections = RecursiveCharacterTextSplitter(chunk_size=SECTION_CHARS, chunk_overlap=200).split_text(transcript)
    if len(sections) <= 1:
        result = chat_json(SECTION_PROMPT + TITLE_HINT, transcript, max_tokens=1800)
        if on_progress:
            on_progress(1, 1)
        return _fmt(result)

    notes = []
    for i, section in enumerate(sections, 1):
        notes.append(chat_json(SECTION_PROMPT, f"Section {i} of {len(sections)}:\n\n{section}", max_tokens=1200))
        if on_progress:
            on_progress(i, len(sections) + 1)
    merged = chat_json(MERGE_PROMPT, json.dumps(notes, ensure_ascii=False), max_tokens=2500)
    if on_progress:
        on_progress(len(sections) + 1, len(sections) + 1)
    return _fmt(merged)
