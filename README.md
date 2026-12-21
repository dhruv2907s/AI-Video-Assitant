# AI Video Assistant

Turn a meeting recording into something you can act on. Upload a video (or paste a YouTube link) and the app transcribes it, writes a title and summary, pulls out the **action items** (with owners and deadlines), **key decisions** and **open questions**, and lets you **chat with the meeting**. Answers come only from what was actually said.

English and **Hinglish** meetings are supported: Hinglish speech is transcribed and translated to English in one step.

## What you get

| | |
|---|---|
| **Title** | A short, specific name for the meeting |
| **Summary** | The meeting in a handful of bullet points |
| **Action items** | Task, owner and deadline ("Not specified" when nobody said) |
| **Key decisions** | What was agreed |
| **Open questions** | What was left unresolved or needs follow-up |
| **Transcript** | The full text, searchable in the page |
| **Chat** | Ask anything ("Who owns the payment API?"); answers are grounded in the transcript, and the assistant says so when something wasn't discussed |
| **Report** | Everything above as one Markdown file |

## How it works

```text
 Video file / YouTube link
            │
            ▼
   FFmpeg → 16 kHz mono audio, split into 10-minute parts
            │
            ├── English  → Mistral Voxtral (speech-to-text API)
            └── Hinglish → Sarvam AI (speech-to-text + translation to English)
            │
            ▼
        Transcript
            │
   ┌────────┼──────────────────────────────┐
   ▼        ▼                              ▼
 Title   Summary (map-reduce over       Action items · Decisions · Open questions
         3,000-character sections)      (Mistral, one focused prompt each)
            │
            ▼
   500-character overlapping chunks → Mistral embeddings → in-memory vector store
            │
            ▼
   RAG chat: top-4 chunks + question → Mistral → answer
```

1. **Audio.** Uploaded files and YouTube downloads (via `yt-dlp`) are converted to 16 kHz mono WAV with FFmpeg and cut into 10-minute parts.
2. **Transcription.** English parts go to Mistral's Voxtral transcription API as compressed MP3. Hinglish parts go to Sarvam AI, which transcribes and translates to English; its sync API takes at most 30 s of audio, so each part is sent as 25-second pieces.
3. **Analysis.** Mistral (`mistral-small-latest`) generates the title, a map-reduce summary for long meetings, and the action items, decisions and questions, each with its own prompt.
4. **Chat.** The transcript is split into overlapping chunks, embedded with `mistral-embed`, and held in a vector store that belongs to that one analysis. Each question retrieves the four closest chunks, and Mistral answers only from them.

Everything is processed for the current session only: the recording and its audio are deleted as soon as the analysis finishes, and the vector store lives in memory, so two people using the app at once never see each other's meetings.

## Tech stack

| Part | Technology |
|---|---|
| Interface | Streamlit |
| Speech-to-text (English) | Mistral Voxtral (`voxtral-mini-latest`), or local OpenAI Whisper (optional) |
| Speech-to-text + translation (Hinglish) | Sarvam AI (`saaras:v2.5`) |
| LLM | Mistral (`mistral-small-latest`) via LangChain |
| Embeddings | Mistral (`mistral-embed`) |
| Retrieval | LangChain in-memory vector store, LCEL RAG chain |
| Audio | FFmpeg, PyDub, yt-dlp |

Transcription and embeddings both run through Mistral's API, so the app needs no GPU and no PyTorch. That's what lets it run on Streamlit Community Cloud's free tier.

## Project structure

```text
AI-Video-Assistant/
├── app.py                    # Streamlit interface
├── main.py                   # Same pipeline from the command line
├── core/
│   ├── transcriber.py        # Mistral Voxtral / Whisper / Sarvam routing
│   ├── summarizer.py         # Title + map-reduce summary
│   ├── extractor.py          # Action items, decisions, open questions
│   ├── vector_store.py       # Chunking, embeddings, per-meeting store
│   └── rag_engine.py         # Chat chain
├── utils/
│   └── audio_processor.py    # Download, convert, length check, chunking
├── .streamlit/config.toml    # Theme and upload limit
├── packages.txt              # FFmpeg for Streamlit Cloud
├── requirements.txt          # What the app needs
├── requirements-whisper.txt  # Optional: local Whisper
└── .env.example
```

## Run it locally

You need Python 3.10+ and FFmpeg (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu).

```bash
git clone https://github.com/dhruv2907s/AI-Video-Assitant.git
cd AI-Video-Assitant
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then add your keys
streamlit run app.py
```

Or from the terminal, without the interface: `python main.py`.

### API keys

| Key | Needed for | Get it |
|---|---|---|
| `MISTRAL_API_KEY` | Everything (transcription, analysis, chat) | [console.mistral.ai](https://console.mistral.ai) |
| `SARVAM_API_KEY` | Hinglish meetings only | [dashboard.sarvam.ai](https://dashboard.sarvam.ai) |

### Optional settings (`.env`)

| Variable | Default | What it does |
|---|---|---|
| `MISTRAL_MODEL` | `mistral-small-latest` | Model for analysis and chat |
| `MISTRAL_TRANSCRIBE_MODEL` | `voxtral-mini-latest` | Transcription model |
| `TRANSCRIBE_ENGINE` | `mistral` | Set to `whisper` to transcribe English on your own machine (`pip install -r requirements-whisper.txt` first) |
| `WHISPER_MODEL` | `small` | Whisper size when using the local engine |
| `MAX_AUDIO_MINUTES` | `60` | Longest recording accepted (`0` = no limit) |

## Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub and choose **Create app → Deploy a public app from GitHub**.
2. Pick this repository, branch `main`, main file `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   MISTRAL_API_KEY = "..."
   SARVAM_API_KEY = "..."
   ```
4. Deploy. `packages.txt` installs FFmpeg and `requirements.txt` the Python packages.

Free Streamlit apps sleep after 12 hours without visitors; a visit (or the "Yes, get this app back up!" button) wakes them.

## Limitations

- YouTube often blocks downloads from cloud servers. On the hosted app, uploading the file is the reliable option.
- Uploads are capped at 300 MB and, by default, 60 minutes of audio.
- Speaker names come from what people say in the meeting, since there is no speaker diarisation, so owners are only as good as the conversation.
- Each analysis lives in your browser session; refreshing the page starts over.
