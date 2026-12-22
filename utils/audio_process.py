"""Audio input handling: YouTube URL or local file -> 16 kHz mono WAV chunks."""

import glob
import os
import subprocess
import tempfile

import imageio_ffmpeg
import yt_dlp

DOWNLOAD_DIR = os.path.join("data", "downloads")

# None = yt-dlp's default clients; the others are fallbacks for 403 errors.
PLAYER_CLIENTS = (None, "android", "web_safari")


class YouTubeDownloadError(RuntimeError):
    """Raised when YouTube refuses the download with every client."""


def _new_job_dir() -> str:
    """Create a unique folder so concurrent users never overwrite each other."""
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    return tempfile.mkdtemp(prefix="job_", dir=DOWNLOAD_DIR)


def _run_ffmpeg(args: list[str]) -> None:
    """Run the bundled ffmpeg binary and raise a clear error on failure."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args]
    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (exit {result.returncode}): {result.stderr.strip()}"
        )


def download_youtube_audio(url: str, job_dir: str) -> str:
    """Download the best audio stream and return its file path."""
    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(job_dir, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
    }

    last_error = None
    for client in PLAYER_CLIENTS:
        opts = dict(base_opts)
        if client:
            opts["extractor_args"] = {"youtube": {"player_client": [client]}}
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(url, download=True)
                path = ydl.prepare_filename(info)
            if os.path.exists(path):
                return path
            last_error = FileNotFoundError(f"Download produced no file: {path}")
        except yt_dlp.utils.DownloadError as error:
            last_error = error

    raise YouTubeDownloadError(
        "YouTube blocked or failed this download. "
        "Please upload the audio or video file instead. "
        f"Details: {last_error}"
    )


def convert_to_wav(input_path: str, output_dir: str) -> str:
    """Convert any audio/video file to 16 kHz mono PCM WAV."""
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Audio/video file not found: {input_path}")

    stem = os.path.splitext(os.path.basename(input_path))[0]
    output_path = os.path.join(output_dir, f"{stem}_converted.wav")
    _run_ffmpeg([
        "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_path,
    ])
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list[str]:
    """Split a WAV into fixed-length chunks (10 min is about 19 MB)."""
    if not os.path.isfile(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    job_dir = os.path.dirname(wav_path)
    _run_ffmpeg([
        "-i", wav_path,
        "-f", "segment",
        "-segment_time", str(chunk_minutes * 60),
        "-c", "copy",
        os.path.join(job_dir, "chunk_%03d.wav"),
    ])

    chunks = sorted(glob.glob(os.path.join(glob.escape(job_dir), "chunk_*.wav")))
    if not chunks:
        raise RuntimeError("No audio chunks were created.")
    return chunks


def process_input(source: str) -> list[str]:
    """Turn a YouTube URL or a local file path into a list of WAV chunks."""
    source = source.strip().strip('"').strip("'")
    if not source:
        raise ValueError("Provide a YouTube URL or a file path.")

    job_dir = _new_job_dir()
    is_url = source.startswith(("http://", "https://"))

    if is_url:
        print("Detected YouTube URL. Downloading audio...")
        media_path = download_youtube_audio(source, job_dir)
    else:
        print("Detected local file. Converting to WAV...")
        media_path = source

    wav_path = convert_to_wav(media_path, job_dir)
    if is_url:
        os.remove(media_path)  # never delete the user's own file

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    os.remove(wav_path)
    print(f"Audio ready: {len(chunks)} chunk(s) created.")
    return chunks
