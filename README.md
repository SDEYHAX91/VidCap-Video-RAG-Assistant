# VidCap — Video RAG Assistant

VidCap turns a video or meeting recording into a transcript, summary, key decisions, action items, and open questions. You can then ask questions about the transcript in a chat interface.

**Live app:** [vidcap-video-rag-assistant.streamlit.app](https://vidcap-video-rag-assistant.streamlit.app/)

## Features

- Accepts a YouTube URL or a media file path accessible to the app.
- Extracts audio, converts it to mono 16 kHz WAV, and splits long recordings into chunks.
- Transcribes English audio and translates Hinglish audio to English with Groq Whisper models.
- Creates a meeting title and extracts a summary, decisions, action items, and open questions.
- Builds a transcript search index with ChromaDB and Cohere embeddings for grounded Q&A.
- Saves meeting history in Turso when Turso credentials are configured.

## Requirements

- Python 3.10 or newer
- API credentials for Groq and Cohere
- A Turso database and auth token for persistent history

## Run locally

Clone the repository and enter its directory:

```bash
git clone https://github.com/SDEYHAX91/VidCap-Video-RAG-Assistant.git
cd VidCap-Video-RAG-Assistant
```

Create and activate a virtual environment.

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies and start Streamlit:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Configure credentials

For local development, create a `.env` file in the project root:

```dotenv
GROQ_API_KEY=your_groq_api_key
COHERE_API_KEY=your_cohere_api_key
TURSO_DATABASE_URL=libsql://your-database-your-org.turso.io
TURSO_AUTH_TOKEN=your_turso_auth_token
```

The app uses Groq for transcription, title generation, extraction, and chat; Cohere for summaries and transcript embeddings; and Turso for meeting history. Keep `.env` private and do not commit it.

Optional model settings:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_STT_MODEL` | `whisper-large-v3-turbo` | English transcription model |
| `GROQ_TRANSLATE_MODEL` | `whisper-large-v3` | Hinglish-to-English translation model |
| `GROQ_DEFAULT_MODEL` | `openai/gpt-oss-20b` | Default Groq chat model |
| `COHERE_SUMMARY_MODEL` | `command-a-plus-05-2026` | Cohere model for summaries |

## Deploy on Streamlit Community Cloud

1. Push the project to GitHub, including `requirements.txt` and `app.py`.
2. In [Streamlit Community Cloud](https://share.streamlit.io/), create an app from this repository and select `app.py` as the entry point.
3. Open the app’s **Settings → Secrets** and add the required values in TOML format:

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   COHERE_API_KEY = "your_cohere_api_key"
   TURSO_DATABASE_URL = "libsql://your-database-your-org.turso.io"
   TURSO_AUTH_TOKEN = "your_turso_auth_token"
   ```

4. Deploy or reboot the app to install dependencies and load the secrets.

For a cloud deployment, provide a YouTube URL or a media path available to the cloud app. A path on your own computer is not accessible to Streamlit Cloud.

## Data and privacy notes

- Meeting history is stored in the configured Turso database. Keep the database URL and token private.
- Transcript embeddings use ChromaDB in the app’s local `vector_db/` directory. Streamlit Cloud’s local filesystem is not persistent across all restarts or rebuilds.
- The current app has no user authentication. If the deployed app is publicly accessible, visitors share the app’s history.
- Audio processing and AI requests require network access and may take time for longer recordings.

## License

No license file is currently included. Add a license before redistributing the project if you want to grant reuse rights.
