"""Turn a YouTube link or a video/audio file into 16 kHz mono WAV chunks ready for transcription."""
import glob
import os
import tempfile

import yt_dlp
from pydub import AudioSegment

CHUNK_MINUTES = 10


def _max_minutes() -> int:
    # a public deployment pays for every minute it transcribes, so cap the length (0 = no limit)
    return int(os.getenv("MAX_AUDIO_MINUTES", "60") or 0)


class InputError(ValueError):
    """A problem with what the user gave us (bad link, too long, blocked download)."""


class YouTubeBlocked(InputError):
    """YouTube refused to serve the audio to this server (common on cloud hosts)."""


_YT_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
# errors that mean the video itself can't be had, so a transcript fallback won't help either
_YT_DEAD = ("video unavailable", "private video", "has been removed", "account associated with this video has been terminated",
            "this live event will begin", "members-only", "join this channel", "unsupported url")


def _is_youtube(url: str) -> bool:
    return any(h in url.lower() for h in _YT_HOSTS)


def _is_youtube_block(msg: str) -> bool:
    """YouTube refusing this server: bot checks, 403/429, or the player response it won't serve to cloud IPs."""
    msg = msg.lower()
    return any(k in msg for k in (
        "sign in to confirm", "not a bot", "confirm you", "http error 403", "429", "too many requests",
        "requested format is not available", "failed to extract any player response", "unable to extract",
        "precondition check failed", "po token", "page needs to be reloaded",
    ))


def new_workdir() -> str:
    return tempfile.mkdtemp(prefix="ava_")


def download_youtube_audio(url: str, workdir: str) -> str:
    """Download the best audio track. Tries yt-dlp's default player first, then its other
    built-in player clients, since YouTube sometimes serves one when it refuses another."""
    base = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(workdir, "source.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "quiet": True,
        "noplaylist": True,
    }
    attempts = [None, ["tv", "web_safari"], ["mweb"]]
    last_error = ""
    for clients in attempts:
        opts = dict(base)
        if clients:
            opts["extractor_args"] = {"youtube": {"player_client": clients}}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.extract_info(url, download=True)
            files = glob.glob(os.path.join(workdir, "source.wav"))
            if files:
                return files[0]
        except yt_dlp.utils.DownloadError as e:
            last_error = str(e)
            lower = last_error.lower()
            if any(k in lower for k in _YT_DEAD):
                raise InputError(f"That video can't be downloaded: {last_error.splitlines()[-1][:200]}") from e
            # on a YouTube link, any other failure is almost always YouTube blocking this server
            if not (_is_youtube(url) or _is_youtube_block(last_error)):
                raise InputError(f"Couldn't download that link: {last_error.splitlines()[-1][:200]}") from e
    raise YouTubeBlocked(
        "YouTube refused the download from this server (it often blocks cloud hosts). "
        "Download the video yourself and upload the file instead."
    )


def convert_to_wav(input_path: str, workdir: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV."""
    output_path = os.path.join(workdir, "audio.wav")
    try:
        audio = AudioSegment.from_file(input_path)
    except Exception as e:  # ffmpeg couldn't decode it
        raise InputError("Couldn't read that file. Try an MP4, MOV, MKV, WEBM, MP3, WAV or M4A.") from e
    audio.set_channels(1).set_frame_rate(16000).export(output_path, format="wav")
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = CHUNK_MINUTES) -> list:
    audio = AudioSegment.from_wav(wav_path).set_channels(1).set_frame_rate(16000)
    minutes = len(audio) / 60000
    limit = _max_minutes()
    if limit and minutes > limit:
        raise InputError(f"That recording is {minutes:.0f} minutes long; this deployment handles up to {limit}.")
    if len(audio) < 1000:
        raise InputError("That recording has no usable audio.")

    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        chunk_path = os.path.join(os.path.dirname(wav_path), f"chunk_{i:03d}.wav")
        audio[start: start + chunk_ms].export(chunk_path, format="wav")
        chunks.append(chunk_path)
    return chunks


def prepare_audio(source: str, workdir: str | None = None) -> tuple[list, float]:
    """Like process_input, but also returns the recording's length in minutes."""
    workdir = workdir or new_workdir()
    chunks = process_input(source, workdir)
    minutes = sum(len(AudioSegment.from_wav(c)) for c in chunks) / 60000
    return chunks, minutes


def process_input(source: str, workdir: str | None = None) -> list:
    """`source` is a YouTube/http(s) link or a path to a local file. Returns the WAV chunk paths."""
    workdir = workdir or new_workdir()
    if source.startswith(("http://", "https://")):
        print("Detected a link. Downloading audio...")
        wav_path = download_youtube_audio(source, workdir)
    else:
        print("Detected a local file. Converting to WAV...")
        wav_path = convert_to_wav(source, workdir)
    chunks = chunk_audio(wav_path)
    print(f"Audio ready: {len(chunks)} chunk(s).")
    return chunks
