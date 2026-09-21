# AI Video Assistant

An AI-powered meeting intelligence application that transforms meeting videos into searchable, structured meeting insights.

The application accepts a YouTube URL or local video file, transcribes the meeting, generates a summary and title, extracts action items, key decisions, and open questions, and provides a Retrieval-Augmented Generation (RAG) chat interface for asking questions about the meeting.

## Features

- YouTube URL or local video input
- English transcription using OpenAI Whisper
- Hinglish transcription and English translation using Sarvam AI
- Automatic meeting title generation
- AI-generated meeting summaries
- Action item extraction with owners and deadlines
- Key decision extraction
- Open question and follow-up detection
- Transcript-based RAG question answering
- Interactive Streamlit interface
- Local Chroma vector store for semantic retrieval

## Architecture

```text
                         YouTube / Local Video
                                  |
                                  v
                          Audio Processing
                                  |
                                  v
                           Transcription
                         /              \
                    English            Hinglish
                       |                  |
                    Whisper            Sarvam AI
                         \              /
                          \            /
                           v          v
                         Transcript
                              |
             +----------------+----------------+
             |                |                |
             v                v                v
        Title Generation   Summarisation    Information
                                            Extraction
                                             |
                                  +----------+----------+
                                  |          |          |
                                  v          v          v
                               Actions   Decisions   Questions
                                  |
                                  v
                          Transcript Chunking
                                  |
                                  v
                     HuggingFace Embeddings
                                  |
                                  v
                             ChromaDB
                                  |
                                  v
                            RAG Retriever
                                  |
                                  v
                            Mistral AI
                                  |
                                  v
                           Meeting Chat
```

## How It Works

### 1. Audio Processing

The application accepts either a YouTube URL or a local video file and processes the input into audio chunks.

### 2. Transcription

For English meetings, the application uses a local Whisper model.

For Hinglish meetings, the application uses Sarvam AI's speech-to-text translation API to transcribe and translate the audio into English.

Sarvam audio is processed in 25-second pieces because the synchronous API has a 30-second audio limit.

### 3. Meeting Analysis

The generated transcript is passed to Mistral AI for multiple analysis tasks:

- Meeting title generation
- Meeting summarisation
- Action item extraction
- Key decision extraction
- Open question detection

### 4. RAG-Based Meeting Chat

The transcript is split into smaller overlapping chunks and converted into embeddings using the `all-MiniLM-L6-v2` HuggingFace embedding model.

The embeddings are stored in ChromaDB and retrieved using semantic similarity when the user asks a question.

The retrieved transcript context is then provided to Mistral AI so that answers are grounded in the meeting transcript.

## Tech Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| Programming Language | Python |
| LLM | Mistral AI |
| Speech-to-Text | OpenAI Whisper |
| Hinglish STT / Translation | Sarvam AI |
| RAG Framework | LangChain |
| Vector Database | ChromaDB |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` |
| Audio Processing | PyDub |
| Media Processing | FFmpeg |

## Project Structure

```text
AI-Video-Assistant/
│
├── app.py
│
├── core/
│   ├── transcriber.py
│   ├── summarizer.py
│   ├── extractor.py
│   ├── rag_engine.py
│   └── vector_store.py
│
├── utils/
│   └── audio_processor.py
│
├── vector_db/
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd AI-Video-Assistant
```

### 2. Create a Virtual Environment

```bash
python3 -m venv venv
```

Activate the environment:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install FFmpeg

FFmpeg is required for audio processing.

On macOS:

```bash
brew install ffmpeg
```

Verify the installation:

```bash
ffmpeg -version
```

## API Keys

Create a `.env` file in the root directory:

```env
MISTRAL_API_KEY=your_mistral_api_key
SARVAM_API_KEY=your_sarvam_api_key
```

### Get API Keys

- [Mistral AI](https://console.mistral.ai)
- [Sarvam AI](https://dashboard.sarvam.ai)

Mistral AI is used for meeting analysis, summarisation, information extraction, title generation, and RAG responses.

Sarvam AI is used for Hinglish transcription and English translation.

Additional optional configuration:

```env
WHISPER_MODEL=small
SARVAM_STT_MODEL=saaras:v2.5
```

> **Important:** Never commit your `.env` file or expose your API keys publicly.

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your browser.

Enter either:

```text
YouTube URL
```

or:

```text
/path/to/local/video.mp4
```

Select the language:

- English
- Hinglish

Then click **Analyse**.

## Processing Pipeline

Once analysis begins, the application runs the following pipeline:

```text
Audio Processing
      ↓
Transcription
      ↓
Title Generation
      ↓
Summarisation
      ↓
Action Items
      ↓
Key Decisions
      ↓
Open Questions
      ↓
RAG Vector Store
      ↓
Interactive Meeting Chat
```

## Example Questions

After processing a meeting, you can ask questions such as:

```text
What were the main decisions made?

Who is responsible for the backend implementation?

What deadlines were discussed?

What questions are still unresolved?

What did the team decide about the project architecture?
```

The RAG system retrieves relevant sections of the transcript before generating the answer.

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `MISTRAL_API_KEY` | Yes | Mistral AI API key |
| `SARVAM_API_KEY` | Required for Hinglish | Sarvam AI API key |
| `WHISPER_MODEL` | No | Whisper model, defaults to `small` |
| `SARVAM_STT_MODEL` | No | Sarvam STT model, defaults to `saaras:v2.5` |

## RAG Configuration

The current vector store uses:

```text
Embedding Model: all-MiniLM-L6-v2
Vector Database: ChromaDB
Chunk Size: 500 characters
Chunk Overlap: 50 characters
Retriever: Similarity Search
Retrieved Documents: 4
```

The system instructs the RAG assistant to answer only using the provided meeting transcript context. If the requested information is not present in the transcript, the assistant is instructed to indicate that the information could not be found.

## Security

API keys are loaded through environment variables and should not be committed to Git.

The repository should contain:

```text
.env.example
```

but `.env` should remain local and be included in `.gitignore`.

Example `.env.example`:

```env
MISTRAL_API_KEY=
SARVAM_API_KEY=

WHISPER_MODEL=small
SARVAM_STT_MODEL=saaras:v2.5
```

## Future Improvements

- Speaker diarization
- Timestamp-based transcript navigation
- Persistent meeting history
- Meeting-to-meeting search
- Automatic task tracking
- Calendar integration
- Project management integration
- Streaming transcription
- Improved multilingual support
- Retrieval reranking
- Export summaries and action items to PDF or Markdown

## License

This project is intended for educational and research purposes.
