import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Optional

import imageio_ffmpeg
from dotenv import load_dotenv
from groq import Groq, RateLimitError, APIConnectionError, InternalServerError

load_dotenv()

# turbo = fast transcription only. Translation (Hindi -> English) needs whisper-large-v3.
TRANSCRIBE_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")
TRANSLATE_MODEL = os.getenv("GROQ_TRANSLATE_MODEL", "whisper-large-v3")

# Groq free tier caps uploads at 25 MB; stay a little under it.
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_RETRIES = 5
_client: Optional[Groq] = None


def get_client() -> Groq:
    global _client
    if _client is None:
        if not os.getenv("GROQ_API_KEY"):
            raise RuntimeError("GROQ_API_KEY is not set in environment / .env")
        _client = Groq()  # reads GROQ_API_KEY automatically
    return _client


def _prepare_audio(chunk_path: str) -> tuple[str, bool]:
    """
    Return (path_to_upload, is_temp_file).
    If the chunk is over the upload limit, downsample to 16 kHz mono MP3,
    which is all Whisper needs and is far smaller than WAV.
    """
    if os.path.getsize(chunk_path) <= MAX_UPLOAD_BYTES:
        return chunk_path, False
    small_path = f"{chunk_path}.16k.mp3"
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i", chunk_path,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-b:a", "48k",
            small_path,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        if os.path.exists(small_path):
            os.remove(small_path)
        raise RuntimeError(f"ffmpeg failed compressing {chunk_path}: {result.stderr.strip()}")
    if os.path.getsize(small_path) > MAX_UPLOAD_BYTES:
        os.remove(small_path)
        raise ValueError(
            f"{chunk_path} is still over 25 MB after compression. "
            "Use shorter chunks in utils/audio_process.py.")
    return small_path, True


def _retry_after_seconds(err: RateLimitError, attempt: int) -> float:
    header = err.response.headers.get("retry-after") if err.response is not None else None
    try:
        return float(header) + 1
    except (TypeError, ValueError):
        return min(5 * 2 ** attempt, 60)


def _call_groq(chunk_path: str, translate: bool) -> str:
    client = get_client()
    upload_path, is_temp = _prepare_audio(chunk_path)
    try:
        payload = (Path(upload_path).name, Path(upload_path).read_bytes())
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if translate:
                    result = client.audio.translations.create(
                        file=payload,
                        model=TRANSLATE_MODEL,
                        temperature=0,
                        response_format="json",)
                else:
                    result = client.audio.transcriptions.create(
                        file=payload,
                        model=TRANSCRIBE_MODEL,
                        language="en",
                        temperature=0,
                        response_format="json",
                    )
                return (result.text or "").strip()

            except RateLimitError as e:
                if attempt == MAX_RETRIES:
                    raise
                wait = _retry_after_seconds(e, attempt)
                print(f"  ⏳ Groq rate limit hit, retrying in {wait:.0f}s "
                      f"(attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
            except (APIConnectionError, InternalServerError) as e:
                if attempt == MAX_RETRIES:
                    raise
                wait = min(2 ** attempt, 30)
                print(f"  ⚠️ Groq connection/server error ({e.__class__.__name__}), "
                      f"retrying in {wait}s")
                time.sleep(wait)
    finally:
        if is_temp and os.path.exists(upload_path):
            os.remove(upload_path)
    return ""


def transcribe_chunk(chunk_path: str, language: str = "english") -> str:
    """
    - english  -> Groq whisper-large-v3-turbo (transcribe)
    - hinglish -> Groq whisper-large-v3 (translate to English)
    """
    translate = language.lower() == "hinglish"
    return _call_groq(chunk_path, translate=translate)


def transcribe_all(
    chunks: list,
    language: str = "english",
    progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> str:
    """
    Transcribe every chunk in order and join the text.
    progress_callback(done, total) is optional, handy for st.progress().
    """
    model = TRANSLATE_MODEL if language.lower() == "hinglish" else TRANSCRIBE_MODEL
    print(f"Using Groq ({model}) for transcription.")
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        print(f"Transcribing chunk {i}/{len(chunks)}...")
        text = transcribe_chunk(chunk, language=language)
        if text:
            parts.append(text)
        if progress_callback:
            progress_callback(i, len(chunks))
    print("Transcription complete.")
    return " ".join(parts).strip()
