import glob
import os
import subprocess
import imageio_ffmpeg
import yt_dlp

DOWNLOAD_DIR = 'downloades'
os.makedirs(DOWNLOAD_DIR, exist_ok=True)


def _run_ffmpeg(args: list[str]) -> None:
    """Run bundled imageio-ffmpeg binary and raise a clear error on failure."""
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [ffmpeg_exe, "-y", *args],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (exit {result.returncode}): {result.stderr.strip()}")


def download_youtube_audio(url: str) -> str:
    output_path = os.path.join(DOWNLOAD_DIR, "%(title)s.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded_path = ydl.prepare_filename(info)

    wav_path = convert_to_wav(downloaded_path)
    if downloaded_path != wav_path and os.path.exists(downloaded_path):
        os.remove(downloaded_path)
    return wav_path


def convert_to_wav(input_path: str) -> str:
    """Convert any audio/video file to 16 kHz mono WAV format using imageio-ffmpeg."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Audio/video file not found: {input_path}")
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    _run_ffmpeg([
        "-i", input_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        output_path,
    ])
    return output_path


def chunk_audio(wav_path: str, chunk_minutes: int = 10) -> list:
    """Split a WAV file into fixed-length 16 kHz mono WAV chunks using imageio-ffmpeg."""
    if not os.path.exists(wav_path):
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    for stale in glob.glob(f"{glob.escape(wav_path)}_chunk_*.wav"):
        os.remove(stale)

    segment_seconds = chunk_minutes * 60
    pattern = f"{wav_path}_chunk_%d.wav"
    _run_ffmpeg([
        "-i", wav_path,
        "-f", "segment",
        "-segment_time", str(segment_seconds),
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        pattern,
    ])

    chunks = []
    i = 0
    while os.path.exists(f"{wav_path}_chunk_{i}.wav"):
        chunks.append(f"{wav_path}_chunk_{i}.wav")
        i += 1
    return chunks


def process_input(source: str) -> list:
    source = source.strip().strip('"').strip("'")
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected YouTube URL. Downloading audio...")
        wav_path = download_youtube_audio(source)
    else:
        print("Detected local file. Converting to WAV...")
        wav_path = convert_to_wav(source)

    print("Chunking audio...")
    chunks = chunk_audio(wav_path)
    print(f"Audio ready — {len(chunks)} chunk(s) created.")
    return chunks
