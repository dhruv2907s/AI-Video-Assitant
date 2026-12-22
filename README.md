# AI Video Assistant

Understand any video in minutes: a lecture, meeting, tutorial, podcast, interview or talk. Upload it (or paste a YouTube link) and the app transcribes it, writes a title and summary, pulls out the **key points**, **action items** (with owners and deadlines when they're mentioned) and **open questions**, and lets you **chat with the video**. Answers come only from what was actually said.

English and **Hinglish** videos are supported: Hinglish speech is transcribed and translated to English in one step.

## What you get

| | |
|---|---|
| **Title** | A short, specific name for the video |
| **Summary** | The whole video in a handful of bullet points |
| **Key points** | The main ideas, conclusions, findings or decisions worth remembering |
| **Action items** | Tasks and next steps, with owner and deadline when mentioned |
| **Open questions** | What was left unresolved or for follow-up |
| **Transcript** | The full text, searchable in the page |
| **Chat** | Ask anything ("What did the speaker say about attention?"); answers are grounded in the transcript, and the assistant says so when something isn't in the video |
| **Report** | Everything above as one Markdown file |

## How it works

```text
 Video file / YouTube link
            │
            ▼
   FFmpeg → 16 kHz mono audio, split into 10-minute parts
            │
            ├── English  → Groq Whisper (whisper-large-v3-turbo, free API)
            └── Hinglish → Sarvam AI (speech-to-text + translation to English)
            │
            ▼
        Transcript
            │
            ▼
   Groq LLM, one pass over ~2,000-token sections → merge
   → Title · Summary · Key points · Action items · Open questions
            │
            ▼
   600-character overlapping chunks → bge-small embeddings (on the server) → in-memory vector store
            │
            ▼
   RAG chat: top-4 chunks + question → Groq LLM → answer
```

1. **Audio.** Uploaded files and YouTube downloads (via `yt-dlp`) are converted to 16 kHz mono WAV with FFmpeg and cut into 10-minute parts. YouTube blocks most cloud servers, so if it refuses the audio, the app gets the video's transcript from Supadata instead (its existing captions, or an AI transcript when there are none) and skips straight to step 3.
2. **Transcription.** English parts go to Groq's Whisper API (`whisper-large-v3-turbo`) as compressed MP3. Hinglish parts go to Sarvam AI, which transcribes and translates to English; its sync API takes at most 30 s of audio, so each part is sent as 25-second pieces.
3. **Analysis.** A Groq model (the first available of `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) reads the transcript once: each ~2,000-token section gets one call that extracts the summary, key points, action items and open questions together, and a final call merges them and writes the title. Reading it once keeps a video inside Groq's free-tier token limits, and when Groq asks the app to slow down, it waits and retries.
4. **Chat.** The transcript is split into overlapping chunks, embedded on the server with `BAAI/bge-small-en-v1.5` (FastEmbed, ONNX), and held in a vector store that belongs to that one analysis. Each question retrieves the four closest chunks, and the Groq model answers only from them.

Everything is processed for the current session only: the recording and its audio are deleted as soon as the analysis finishes, and the vector store lives in memory, so two people using the app at once never see each other's videos.

## Tech stack

| Part | Technology |
|---|---|
| Interface | Vite + JavaScript website; also a Streamlit version for local use |
| Speech-to-text (English) | Groq Whisper (`whisper-large-v3-turbo`), or local OpenAI Whisper (optional) |
| Speech-to-text + translation (Hinglish) | Sarvam AI (`saaras:v2.5`) |
| LLM | Groq: `openai/gpt-oss-120b` (or the next available free model) |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed, on the server |
| Retrieval | LangChain in-memory vector store |
| Audio | FFmpeg, PyDub, yt-dlp |
| YouTube transcript fallback | Supadata (when YouTube blocks the server) |

Everything runs on free tiers: Groq for transcription and the AI model, and a small ONNX embedding model on the server. There's no GPU and no PyTorch, so the backend fits on Render's free plan.

| Hosting | |
|---|---|
| Website | Vite + vanilla JS on **Vercel** (`web/`) |
| API | FastAPI in Docker on **Render** (`server/`) |

## Project structure

```text
AI-Video-Assistant/
├── web/                      # Website (Vercel)
│   ├── index.html
│   └── src/main.js, style.css
├── server/                   # API (Render)
│   ├── main.py               # FastAPI: jobs, progress, chat, report
│   ├── requirements.txt
│   └── Dockerfile            # Python + FFmpeg
├── core/
│   ├── transcriber.py        # Groq Whisper / local Whisper / Sarvam routing
│   ├── llm.py                # Groq client: model pick, rate-limit waits, JSON
│   ├── analyzer.py           # Title, summary, key points, action items, open questions
│   ├── vector_store.py       # Chunking, embeddings, per-video store
│   └── rag_engine.py         # Chat chain
├── utils/
│   └── audio_processor.py    # Download, convert, length check, chunking
├── app.py                    # Streamlit version of the interface (local)
├── main.py                   # Same pipeline from the command line
├── render.yaml               # Render Blueprint for the API
├── requirements.txt          # For app.py / main.py
├── requirements-whisper.txt  # Optional: local Whisper
└── .env.example
```

### API

| Endpoint | |
|---|---|
| `GET /health` | Status and limits |
| `POST /api/jobs` | Form data: `file` (upload) **or** `url`, plus `language` (`english` / `hinglish`). Returns `{"id": ...}` |
| `GET /api/jobs/{id}` | Stage (`audio`, `transcribing`, `summarising`, `extracting`, `indexing`, `done`, `error`), progress, and the results when done |
| `POST /api/jobs/{id}/ask` | `{"question": "..."}` → `{"answer": "..."}` |
| `GET /api/jobs/{id}/report.md` | Everything as a Markdown file |

Jobs are processed one at a time in the background and kept in memory for an hour. Each IP can analyse a limited number of videos per hour, so one visitor can't use up the free Groq quota.

## Run it locally

You need Python 3.10+, Node 18+ and FFmpeg (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu).

```bash
git clone https://github.com/dhruv2907s/AI-Video-Assitant.git
cd AI-Video-Assitant
cp .env.example .env              # then add your keys

# API
python3 -m venv venv && source venv/bin/activate
pip install -r server/requirements.txt
uvicorn server.main:app --reload --port 8000

# Website (second terminal)
cd web
npm install
npm run dev                       # http://localhost:5173, talks to http://localhost:8000
```

Prefer a single command? The Streamlit version runs the same pipeline: `pip install -r requirements.txt && streamlit run app.py`. Or from the terminal: `python main.py`.

### API keys

| Key | Needed for | Get it |
|---|---|---|
| `GROQ_API_KEY` | Everything (transcription, analysis, chat). Free, no card | [console.groq.com](https://console.groq.com) |
| `SARVAM_API_KEY` | Hinglish videos only | [dashboard.sarvam.ai](https://dashboard.sarvam.ai) |
| `SUPADATA_API_KEY` | Optional: YouTube links on a hosted server (see below). Free: 100 requests a month | [dash.supadata.ai](https://dash.supadata.ai) |

### Optional settings (`.env`)

| Variable | Default | What it does |
|---|---|---|
| `GROQ_MODEL` | auto | Model for analysis and chat (default: first available of `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`) |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Transcription model |
| `TRANSCRIBE_ENGINE` | `groq` | Set to `whisper` to transcribe English on your own machine (`pip install -r requirements-whisper.txt` first) |
| `WHISPER_MODEL` | `small` | Whisper size when using the local engine |
| `MAX_AUDIO_MINUTES` | `60` | Longest recording accepted (`0` = no limit) |

## Deploy (Render + Vercel)

**1. API on Render**
1. [render.com](https://render.com) → **New → Blueprint** → pick this repository. Render reads `render.yaml` and creates `ai-video-assistant-api` (Docker, free plan).
2. Fill in `GROQ_API_KEY`, optionally `SARVAM_API_KEY` (Hinglish) and `SUPADATA_API_KEY` (YouTube links), and leave `ALLOWED_ORIGINS` blank for now.
3. When it's live, open `https://<your-service>.onrender.com/health`. It should say `"ok": true, "groq": true`.

**2. Website on Vercel**
1. [vercel.com](https://vercel.com) → **Add New → Project** → import this repository.
2. Set **Root Directory** to `web` (Vite is detected automatically).
3. Add the environment variable `VITE_API_URL` = your Render URL (no trailing slash).
4. Deploy.

**3. Connect them.** In Render, set `ALLOWED_ORIGINS` to your Vercel URL (comma-separate several) and redeploy.

Render's free plan sleeps after 15 idle minutes. The website wakes it when the page opens and shows "Waking the server…" until it answers, which takes about a minute.

## Limitations

- YouTube blocks most downloads from cloud servers. The app tries the audio (with yt-dlp's default and alternative player clients), then falls back to the Supadata transcript if `SUPADATA_API_KEY` is set. Without that key, upload the file instead. Running locally, YouTube links usually work directly.
- The hosted demo caps uploads at 200 MB and 45 minutes of audio (`MAX_UPLOAD_MB`, `MAX_AUDIO_MINUTES`), and limits how many videos one visitor can analyse per hour.
- There's no speaker diarisation, so names (e.g. task owners) only appear when people say them in the video.
- Groq's free tier has per-minute and per-day limits (about 2 hours of audio per hour for Whisper), so very long or very many videos can be slowed down or refused for a while.
- Results live on the server for an hour and aren't saved anywhere else; refreshing the page starts over.
