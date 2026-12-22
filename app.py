import html
import os
import re
import shutil
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()
# On Streamlit Cloud the keys live in the app's Secrets; expose them like a local .env would.
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, str):
            os.environ.setdefault(_k, _v)
except Exception:
    pass

from core.extractor import extract_action_items, extract_key_decisions, extract_questions  # noqa: E402
from core.rag_engine import ask_question, build_rag_chain  # noqa: E402
from core.summarizer import generate_title, summarize  # noqa: E402
from core.transcriber import engine_name, transcribe_all  # noqa: E402
from utils.audio_processor import InputError, new_workdir, prepare_audio  # noqa: E402

REPO_URL = "https://github.com/dhruv2907s/AI-Video-Assitant"
SUGGESTIONS = ["What is this video about?", "What are the main takeaways?", "What is still unresolved?"]

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")

# ─── Styling ────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
:root { --red:#8b5cf6; --ink:#eeecf7; --muted:#9b97b0; --line:#2a2640; --card:#15131f; }
html, body, [class*="css"], .stMarkdown, .stTextInput, .stButton { font-family: 'Inter', system-ui, sans-serif; }
.block-container { padding-top: 4rem; max-width: 1180px; }
h1, h2, h3, .ava-title, .ava-kicker, .ava-label { font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; }
.ava-kicker { color: var(--red); letter-spacing: .32em; font-size: .8rem; font-weight: 700; text-transform: uppercase; }
.ava-title { font-size: clamp(2.4rem, 5vw, 3.6rem); font-weight: 700; line-height: 1; text-transform: uppercase; margin: .2rem 0 .4rem; color: var(--ink); }
.ava-sub { color: var(--muted); font-size: 1rem; max-width: 640px; }
.ava-label { color: var(--muted); letter-spacing: .24em; font-size: .78rem; font-weight: 600; text-transform: uppercase; margin-bottom: .35rem; }
.ava-card { background: var(--card); border: 1px solid var(--line); border-left: 3px solid var(--red); padding: 1.2rem 1.4rem; }
.ava-meeting { font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; font-weight: 700; line-height: 1.05; color: var(--ink); }
.ava-chips { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .7rem; }
.ava-chip { border: 1px solid var(--line); padding: .22rem .6rem; font-size: .78rem; color: var(--muted); letter-spacing: .04em; }
.ava-stat { background: var(--card); border: 1px solid var(--line); padding: .9rem 1rem; }
.ava-stat b { display: block; font-family: 'Barlow Condensed', sans-serif; font-size: 2rem; line-height: 1; color: var(--ink); }
.ava-stat span { color: var(--muted); font-size: .75rem; letter-spacing: .18em; text-transform: uppercase; }
.ava-step { display: flex; gap: .7rem; padding: .45rem 0; color: var(--muted); font-size: .9rem; }
.ava-step i { font-style: normal; color: var(--red); font-family: 'Barlow Condensed', sans-serif; font-weight: 700; min-width: 1.4rem; }
.ava-transcript { max-height: 420px; overflow-y: auto; line-height: 1.75; color: #d6d6d0; white-space: pre-wrap; }
div[data-testid="stTabs"] button p { font-family: 'Barlow Condensed', sans-serif; font-size: 1.05rem; letter-spacing: .06em; text-transform: uppercase; }
.stButton > button[kind="primary"], .stDownloadButton > button { border-radius: 0; font-weight: 600; letter-spacing: .04em; }
.stButton > button { border-radius: 0; }
</style>
""",
    unsafe_allow_html=True,
)

# ─── State ──────────────────────────────────────────────────────────────────────
for key, default in {"result": None, "chat": [], "pending_q": None}.items():
    st.session_state.setdefault(key, default)


def count_items(text: str) -> int:
    if not text or re.search(r"\bno (action items|key decisions|key points|open questions)\b", text, re.I):
        return 0
    return len(re.findall(r"(?m)^\s*\d+[.)]\s", text)) or 1


def report_markdown(r: dict) -> str:
    return (
        f"# {r['title']}\n\n_{r['minutes']:.0f} min · {r['words']:,} words · transcribed with {r['engine']}_\n\n"
        f"## Summary\n\n{r['summary']}\n\n## Action items\n\n{r['action_items']}\n\n"
        f"## Key points\n\n{r['key_decisions']}\n\n## Open questions\n\n{r['open_questions']}\n\n"
        f"## Transcript\n\n{r['transcript']}\n"
    )


# ─── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="ava-label">How it works</div>', unsafe_allow_html=True)
    for n, text in enumerate(
        [
            "Upload a recording or paste a YouTube link",
            "Speech is transcribed (Mistral Voxtral, or Sarvam AI for Hinglish)",
            "Mistral writes the title, summary, key points, action items and open questions",
            "The transcript is embedded so you can chat with the video",
        ],
        1,
    ):
        st.markdown(f'<div class="ava-step"><i>0{n}</i><span>{text}</span></div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Recordings are processed for this session only and deleted once the analysis is done.")
    st.markdown(f"[Source code on GitHub ↗]({REPO_URL})")
    if not os.getenv("MISTRAL_API_KEY"):
        st.warning("MISTRAL_API_KEY is not set, so analysis won't run. Add it to `.env` or the app's Secrets.")

# ─── Header ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="ava-kicker">Video intelligence</div>', unsafe_allow_html=True)
st.markdown('<div class="ava-title">AI Video Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="ava-sub">Lectures, meetings, tutorials, podcasts: turn any video into a summary, key points, action items '
    "and open questions, then ask it anything.</div>",
    unsafe_allow_html=True,
)
st.write("")

# ─── Input ──────────────────────────────────────────────────────────────────────
has_result = st.session_state.result is not None
with st.expander("Analyse another video", expanded=not has_result) if has_result else st.container(border=True):
    left, right = st.columns([3, 2], gap="large")
    with left:
        tab_file, tab_link = st.tabs(["Upload a video", "YouTube link"])
        with tab_file:
            upload = st.file_uploader(
                "Video or audio file",
                type=["mp4", "mov", "mkv", "webm", "avi", "mp3", "wav", "m4a", "aac", "ogg", "flac"],
                label_visibility="collapsed",
            )
        with tab_link:
            link = st.text_input("YouTube link", placeholder="https://www.youtube.com/watch?v=...", label_visibility="collapsed")
            st.caption("YouTube sometimes blocks downloads from cloud servers. If it does, upload the file instead.")
    with right:
        st.markdown('<div class="ava-label">Spoken language</div>', unsafe_allow_html=True)
        language = st.radio(
            "Spoken language",
            ["english", "hinglish"],
            format_func=lambda x: {"english": "English", "hinglish": "Hinglish → English"}[x],
            horizontal=True,
            label_visibility="collapsed",
        )
        st.caption(f"Transcribed with {engine_name(language)}.")
        run = st.button("Analyse video", type="primary", use_container_width=True)

# ─── Pipeline ───────────────────────────────────────────────────────────────────
if run:
    source = None
    workdir = new_workdir()
    if upload is not None:
        source = os.path.join(workdir, "upload" + os.path.splitext(upload.name)[1].lower())
        with open(source, "wb") as f:
            f.write(upload.getbuffer())
    elif link and link.strip():
        source = link.strip()

    if not source:
        st.error("Upload a video or paste a YouTube link first.")
        shutil.rmtree(workdir, ignore_errors=True)
    else:
        st.session_state.result, st.session_state.chat = None, []
        started = time.time()
        with st.status("Analysing the video…", expanded=True) as status:
            try:
                st.write("Preparing the audio")
                chunks, minutes = prepare_audio(source, workdir)

                bar = st.progress(0.0, text=f"Transcribing {minutes:.0f} min of audio with {engine_name(language)}")
                transcript = transcribe_all(
                    chunks, language, on_progress=lambda d, t: bar.progress(d / t, text=f"Transcribing · part {d} of {t}")
                )
                if not transcript:
                    raise InputError("No speech was found in that recording.")

                st.write("Writing the title and summary")
                title = generate_title(transcript).strip().strip('"')
                summary = summarize(transcript)

                st.write("Finding key points, action items and open questions")
                action_items = extract_action_items(transcript)
                decisions = extract_key_decisions(transcript)
                questions = extract_questions(transcript)

                st.write("Indexing the transcript for chat")
                rag_chain = build_rag_chain(transcript)

                st.session_state.result = {
                    "title": title or "Untitled video",
                    "transcript": transcript,
                    "summary": summary,
                    "action_items": action_items,
                    "key_decisions": decisions,
                    "open_questions": questions,
                    "rag_chain": rag_chain,
                    "minutes": minutes,
                    "words": len(transcript.split()),
                    "engine": engine_name(language),
                }
                status.update(label=f"Done in {time.time() - started:.0f} s", state="complete", expanded=False)
            except InputError as e:
                status.update(label="Couldn't analyse that video", state="error")
                st.error(str(e))
            except Exception as e:  # API errors etc.
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}")
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
        if st.session_state.result:
            st.rerun()

# ─── Results ────────────────────────────────────────────────────────────────────
r = st.session_state.result
if r:
    st.markdown(
        f"""<div class="ava-card"><div class="ava-label">Video</div>
        <div class="ava-meeting">{html.escape(r['title'])}</div>
        <div class="ava-chips"><span class="ava-chip">{r['minutes']:.0f} min</span>
        <span class="ava-chip">{r['words']:,} words</span><span class="ava-chip">{html.escape(r['engine'])}</span></div></div>""",
        unsafe_allow_html=True,
    )
    st.write("")

    s1, s2, s3, s4 = st.columns([1, 1, 1, 1.2])
    for col, label, key in [(s1, "Action items", "action_items"), (s2, "Key points", "key_decisions"), (s3, "Open questions", "open_questions")]:
        col.markdown(f'<div class="ava-stat"><b>{count_items(r[key])}</b><span>{label}</span></div>', unsafe_allow_html=True)
    with s4:
        st.download_button(
            "Download report (.md)",
            report_markdown(r),
            file_name=re.sub(r"[^A-Za-z0-9 _-]", "", r["title"]).strip().replace(" ", "_")[:60] + ".md",
            mime="text/markdown",
            use_container_width=True,
        )

    t_sum, t_act, t_dec, t_q, t_tr = st.tabs(["Summary", "Action items", "Key points", "Open questions", "Transcript"])
    with t_sum:
        st.markdown(r["summary"])
    with t_act:
        st.markdown(r["action_items"])
    with t_dec:
        st.markdown(r["key_decisions"])
    with t_q:
        st.markdown(r["open_questions"])
    with t_tr:
        st.markdown(f'<div class="ava-transcript">{html.escape(r["transcript"])}</div>', unsafe_allow_html=True)

    # ── Chat ────────────────────────────────────────────────────────────────────
    st.divider()
    st.markdown('<div class="ava-label">Ask about this video</div>', unsafe_allow_html=True)
    question = st.chat_input("Ask a question about the video") or st.session_state.pending_q
    st.session_state.pending_q = None

    if not st.session_state.chat and not question:
        cols = st.columns(len(SUGGESTIONS))
        for col, q in zip(cols, SUGGESTIONS):
            if col.button(q, use_container_width=True):
                st.session_state.pending_q = q
                st.rerun()

    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the transcript…"):
                try:
                    answer = ask_question(r["rag_chain"], question)
                except Exception as e:
                    answer = f"Sorry, that failed: {e}"
            st.markdown(answer)
        st.session_state.chat.append({"role": "assistant", "content": answer})

    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()
