import streamlit as st
import time
import uuid
from datetime import datetime
import base64
import html
import re
import shutil
import tempfile
from pathlib import Path
from dotenv import load_dotenv
from utils.audio_process import process_input, YouTubeDownloadError
from core.transcriber import transcribe_all
from core.summarizer import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
from core.turso_store import initialize_database, list_sessions, save_session, delete_session as delete_turso_session, clear_sessions as clear_turso_sessions

load_dotenv()

# ─── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="VidCap - Video RAG Assistant",
    page_icon="assets/logo.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

/* ── Root Variables ── */
:root {
    --bg: #0a0a0f;
    --surface: #111118;
    --surface-2: #1a1a25;
    --border: #2a2a3a;
    --accent: #7c3aed;
    --accent-glow: #9f67ff;
    --accent-2: #06b6d4;
    --text: #e8e8f0;
    --text-muted: #7070a0;
    --success: #10b981;
    --warning: #f59e0b;
    --danger: #ef4444;
}

/* ── Global Reset ── */
html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
    background-color: var(--bg) !important;
    color: var(--text) !important;
}

.stApp {
    background: var(--bg) !important;
}

/* Animated grid background */
.stApp::before {
    content: '';
    position: fixed;
    top: 0; left: 0;
    width: 100%; height: 100%;
    background-image:
        linear-gradient(rgba(124, 58, 237, 0.03) 1px, transparent 1px),
        linear-gradient(90deg, rgba(124, 58, 237, 0.03) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] * {
    color: var(--text) !important;
}

/* ── Headings ── */
h1, h2, h3, h4, h5, h6 {
    font-family: 'Syne', sans-serif !important;
    color: var(--text) !important;
}

/* ── Hero Title ── */
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: clamp(2rem, 5vw, 3.5rem);
    font-weight: 800;
    line-height: 1.1;
    margin: 0;
    background: linear-gradient(135deg, #ffffff 0%, var(--accent-glow) 50%, var(--accent-2) 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}

/* ── Cards ── */
.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    position: relative;
    overflow: hidden;
    transition: border-color 0.2s;
}

.card:hover {
    border-color: var(--accent);
}

.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, var(--accent), var(--accent-2));
}

.card-title {
    font-family: 'Syne', sans-serif;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: var(--text-muted);
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.card-content {
    font-size: 0.875rem;
    line-height: 1.7;
    color: var(--text);
}

/* ── Accent Badge ── */
.badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 4px;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.badge-purple { background: rgba(124,58,237,0.2); color: var(--accent-glow); border: 1px solid rgba(124,58,237,0.3); }
.badge-cyan   { background: rgba(6,182,212,0.15); color: var(--accent-2);    border: 1px solid rgba(6,182,212,0.3); }
.badge-green  { background: rgba(16,185,129,0.15); color: var(--success);    border: 1px solid rgba(16,185,129,0.3); }

/* ── Input & Buttons ── */
.stTextInput > div > div > input,
.stSelectbox > div > div {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text) !important;
    font-family: 'JetBrains Mono', monospace !important;
}

.stTextInput > div > div > input:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,0.2) !important;
}

.stButton > button {
    background: linear-gradient(135deg, var(--accent), #5b21b6) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.875rem !important;
    letter-spacing: 0.05em !important;
    padding: 0.6rem 1.5rem !important;
    transition: all 0.2s !important;
    text-transform: uppercase !important;
}

.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 8px 25px rgba(124,58,237,0.4) !important;
}

/* Secondary button */
.stButton > button[kind="secondary"] {
    background: var(--surface-2) !important;
    border: 1px solid var(--border) !important;
}

/* ── Progress / Status ── */
.status-bar {
    display: flex;
    align-items: center;
    gap: 0.75rem;
    padding: 0.75rem 1rem;
    background: var(--surface-2);
    border-radius: 8px;
    margin: 0.4rem 0;
    border: 1px solid var(--border);
    font-size: 0.8rem;
}

.status-dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}

.dot-active   { background: var(--accent-glow); box-shadow: 0 0 8px var(--accent-glow); animation: pulse 1.5s infinite; }
.dot-done     { background: var(--success); }
.dot-error    { background: var(--danger); }
.dot-pending  { background: var(--border); }

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50%       { opacity: 0.4; }
}

/* ── Chat ── */
.chat-container {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.25rem;
    max-height: 420px;
    overflow-y: auto;
    margin-bottom: 1rem;
}

.chat-msg {
    margin-bottom: 1rem;
    display: flex;
    flex-direction: column;
    gap: 0.2rem;
}

.chat-label {
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.15em;
    text-transform: uppercase;
}

.chat-bubble {
    display: inline-block;
    padding: 0.6rem 1rem;
    border-radius: 10px;
    font-size: 0.85rem;
    line-height: 1.6;
    max-width: 90%;
}

.user-label  { color: var(--accent-glow); }
.bot-label   { color: var(--accent-2); }

.user-bubble { background: rgba(124,58,237,0.15); border: 1px solid rgba(124,58,237,0.25); align-self: flex-end; }
.bot-bubble  { background: rgba(6,182,212,0.1);  border: 1px solid rgba(6,182,212,0.2);   align-self: flex-start; }

/* ── Divider ── */
hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Transcript box ── */
.transcript-box {
    background: var(--surface-2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 1.25rem;
    font-size: 0.82rem;
    line-height: 1.8;
    max-height: 300px;
    overflow-y: auto;
    color: var(--text-muted);
    white-space: pre-wrap;
    word-break: break-word;
}

/* ── Stale Streamlit elements ── */
.stProgress > div > div > div { background: var(--accent) !important; }
.stSpinner > div { border-top-color: var(--accent) !important; }
[data-testid="stMarkdownContainer"] p { color: var(--text) !important; }
label { color: var(--text-muted) !important; font-size: 0.8rem !important; }

/* scrollbar */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--accent); }

/* ── Mockup layout ── */
header[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMainBlockContainer"] { max-width: 1400px; padding-top: 5rem; }
[data-testid="stSidebar"] { background: #07070d !important; }
[data-testid="stSidebarUserContent"] { padding: 0 1rem 1rem; }
[data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { min-height: calc(100vh - 5rem); }
.logo { padding: 0 0 1.25rem; border-bottom: 1px solid var(--border); }
.logo img { width: 92px; display: block; }
.side-head { color: #2dd4a0 !important; font-size: .75rem; font-weight: 700; letter-spacing: .2em; margin: 1.5rem 0 .25rem; }
[data-testid="stSidebar"] .stButton > button {
    background: #141922 !important; border: 1px solid #262c38 !important; border-radius: 10px !important;
    text-transform: none !important; letter-spacing: normal !important; box-shadow: none !important; }
[data-testid="stSidebar"] .stButton > button:hover { border-color: #2dd4a0 !important; }
.st-key-new_session button { background: transparent !important; border-color: #2dd4a0 !important; }
.st-key-new_session button * { color: #2dd4a0 !important; }
[class*="st-key-hist_"] button { padding: .5rem .75rem !important; }
[class*="st-key-hist_"] button > div, [class*="st-key-hist_"] button span,
[class*="st-key-hist_"] button [data-testid="stMarkdownContainer"] {
    justify-content: flex-start; text-align: left; min-width: 0; width: 100%; }
[class*="st-key-hist_"] button p { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin: 0; font-size: .8rem; }
[class*="st-key-hist_"] button p + p { color: var(--text-muted) !important; font-family: 'JetBrains Mono', monospace; font-size: .68rem; font-weight: 400; }
[data-testid="stSidebar"] [class*="st-key-del_"] button, [data-testid="stSidebar"] .st-key-clear_history button {
    background: transparent !important; border: 0 !important; padding: .25rem .4rem !important; }
[class*="st-key-del_"] button *, .st-key-clear_history button *, .st-key-logout button * { color: var(--text-muted) !important; }
div:has(> .st-key-account), .st-key-account { margin-top: auto; }
.st-key-account { border-top: 1px solid var(--border); }
.user-card { display: flex; flex-direction: column; gap: .25rem; background: #141922; border: 1px solid #262c38;
    border-radius: 10px; padding: .75rem; font-size: .85rem; overflow-wrap: anywhere; }
.user-card span { color: var(--text-muted) !important; font-size: .7rem; }
.center { text-align: center; }
.hero-title.center { background-image: linear-gradient(180deg, #fff 0%, var(--accent-glow) 100%); }
.st-key-input_card { max-width: 660px; margin: 2rem auto 0; background: #0c0c14;
    border: 1px solid var(--border); border-radius: 12px; padding: 1.25rem; }
.st-key-input_card .stButton button { background: #7c3aed !important; }
[data-testid="stSidebar"]:not([aria-expanded="false"]) { width: 260px !important; min-width: 260px !important; max-width: 260px !important; }
.st-key-input_card [data-testid="stFileUploaderDropzone"] { background: var(--surface-2) !important; border: 1px dashed var(--border) !important; }
.st-key-input_card .stButton button { border: 0 !important; color: #fff !important; padding: .5rem !important; white-space: nowrap; }
.st-key-input_card input, .st-key-input_card [data-testid="stSelectbox"] * { color: var(--text) !important; }
.st-key-input_card input::placeholder { color: var(--text-muted) !important; }
.step-time { margin-left: auto; color: var(--text-muted); }
[class*="st-key-section_"] { background: var(--surface); font-size: 0.85rem; }
[class*="st-key-section_"] li, [class*="st-key-section_"] p { font-size: 0.85rem; }
</style>
""", unsafe_allow_html=True)

# ─── Session State Init ──────────────────────────────────────────────────────────
for key, default in {
    "result": None,
    "chat_history": [],
    "processing": False,
    "pipeline_done": False,
    "pipeline_steps": {},
    "step_times": {},
    "history": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ─── Helpers ────────────────────────────────────────────────────────────────────
PIPELINE_STEPS = [
    ("audio",      "🔊", "Audio Processing"),
    ("transcript", "📝", "Transcription"),
    ("title",      "🏷️", "Title Generation"),
    ("summary",    "📋", "Summarisation"),
    ("extract",    "🔍", "Extraction"),
    ("rag",        "🧠", "RAG Engine"),
]

def step_status(steps: dict, key: str) -> str:
    s = steps.get(key, "pending")
    if s == "active":  return "dot-active"
    if s == "done":    return "dot-done"
    if s == "error":   return "dot-error"
    return "dot-pending"

def format_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(round(seconds), 60)
    return f"{minutes}m {secs}s"

EMPTY_MESSAGES = {
    "key_decisions":  "No Key Decisions",
    "action_items":   "No Action Items",
    "open_questions": "No Open Questions",
}

def is_empty_section(text) -> bool:
    """True if the model returned nothing, or only a 'none found' sentence."""
    cleaned = re.sub(r"[*_#`\"']", "", str(text or "")).strip().lower()
    cleaned = re.sub(r"^(\d+[.)]|-)\s*", "", cleaned).rstrip(". ")
    return not cleaned or bool(re.fullmatch(
        r"none( found| identified)?|no (key |open |unresolved )?(action items?|decisions?|questions?)"
        r"( (were |was )?(found|identified|made))?",
        cleaned,
    ))

def render_step_bar(label: str, key: str, icon: str):
    css = step_status(st.session_state.pipeline_steps, key)
    seconds = st.session_state.step_times.get(key)
    elapsed = format_time(seconds) if seconds is not None else ""
    st.markdown(f"""
    <div class="status-bar">
        <div class="status-dot {css}"></div>
        <span>{icon} {label}</span>
        <span class="step-time">{elapsed}</span>
    </div>""", unsafe_allow_html=True)

def render_status(placeholder):
    steps = st.session_state.pipeline_steps
    if not steps:
        placeholder.empty()
        return

    with placeholder.container():
        st.markdown("---")
        if any(v == "error" for v in steps.values()):
            badge = '<span class="badge" style="background:rgba(239,68,68,0.15);color:var(--danger);border:1px solid rgba(239,68,68,0.3)">Pipeline Failed</span>'
        elif st.session_state.pipeline_done:
            badge = '<span class="badge badge-green">Pipeline Status</span>'
        else:
            badge = '<span class="badge badge-cyan">Pipeline Running</span>'
        st.markdown(badge, unsafe_allow_html=True)
        for step, icon, label in PIPELINE_STEPS:
            render_step_bar(label, step, icon)
        if st.session_state.step_times:
            total = sum(st.session_state.step_times.values())
            st.caption(f"⏱️ Total time: {format_time(total)}")

# ─── Sidebar ────────────────────────────────────────────────────────────────────
USER_NAME, USER_EMAIL = "Sourjyabrata Dey", "sourjya.dey2004@gmail.com"  # hardcoded: no login system yet
try:
    initialize_database()
    if not st.session_state.get("history_loaded"):
        st.session_state.history = list_sessions(USER_EMAIL)
        st.session_state.history_loaded = True
except Exception as exc:
    st.error(f"Could not connect to Turso: {exc}")
LOGO_B64 = base64.b64encode((Path(__file__).parent / "assets" / "logo.png").read_bytes()).decode()

def reset_view(result=None):
    st.session_state.result = result
    st.session_state.chat_history = []
    st.session_state.pipeline_steps = {}
    st.session_state.step_times = {}
    st.session_state.pipeline_done = False
    st.session_state.pop("question", None)

def new_session():
    reset_view()
    st.session_state.pop("source", None)
    # a new key is the reliable way to empty a file uploader
    st.session_state.upload_key = st.session_state.get("upload_key", 0) + 1

def delete_session(session_id):
    current = st.session_state.result
    st.session_state.history = [h for h in st.session_state.history if h["id"] != session_id]
    try:
        delete_turso_session(USER_EMAIL, session_id)
    except Exception as exc:
        st.error(f"Could not delete the session from Turso: {exc}")
    if current and current["id"] == session_id:
        reset_view()

def clear_history():
    st.session_state.history = []
    try:
        clear_turso_sessions(USER_EMAIL)
    except Exception as exc:
        st.error(f"Could not clear Turso history: {exc}")
    reset_view()

def log_out():
    st.session_state.clear()

with st.sidebar:
    st.markdown(f'<div class="logo"><img src="data:image/png;base64,{LOGO_B64}" alt="VidCap - Video RAG Assistant logo"></div>', unsafe_allow_html=True)
    st.button("New session", key="new_session", icon=":material/add:", on_click=new_session, use_container_width=True)

    st.markdown('<div class="side-head">HISTORY</div>', unsafe_allow_html=True)
    if not st.session_state.history:
        st.caption("No sessions yet")

    for h in st.session_state.history:
        open_col, delete_col = st.columns([5, 1], vertical_alignment="center")
        title = re.sub(r"[*_`\[\]#:$~\\]", "", h["title"]).strip() or "Untitled"
        meta = f"{h['created']:%d %b, %H:%M} · {len(h['transcript'].split()):,} words"
        open_col.button(f"**{title}**\n\n{meta}", key=f"hist_{h['id']}", help=title,
                        on_click=reset_view, args=(h,), use_container_width=True)
        delete_col.button("✕", key=f"del_{h['id']}", help="Delete session",
                          on_click=delete_session, args=(h["id"],))

    if st.session_state.history:
        st.button("Clear all history", key="clear_history", on_click=clear_history)

    with st.container(key="account"):
        st.markdown(f'<div class="side-head">ACCOUNT</div><div class="user-card"><b>{USER_NAME}</b><span>{USER_EMAIL}</span></div>', unsafe_allow_html=True)
        st.button("Log out", key="logout", icon=":material/logout:", on_click=log_out, use_container_width=True)

# ─── Main Area ──────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title center">VidCap - Video RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub center">Transcribe · Summarise · Chat with your meetings</div>', unsafe_allow_html=True)

with st.container(key="input_card"):
    st.markdown('<div class="center"><span class="badge badge-purple">Input</span></div>', unsafe_allow_html=True)
    mode = st.radio("Input type", ["Upload file", "YouTube URL / File Path"],
                    horizontal=True, label_visibility="collapsed", key="input_mode")
    uploaded, source = None, ""
    if mode == "Upload file":
        uploaded = st.file_uploader(
            "Audio or video file",
            type=["mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "mov", "mkv", "webm"],
            key=f"upload_{st.session_state.get('upload_key', 0)}",
        )
    else:
        source = st.text_input("YouTube URL or File Path", placeholder="https://youtube.com/watch", key="source")
        st.caption("YouTube may block the hosted app. If it does, upload the file instead.")

    in_lang, in_btn = st.columns([3, 1], vertical_alignment="bottom")
    language = in_lang.selectbox("Language", ["english", "hinglish"])
    run_btn = in_btn.button("⚡ Analyse", type="primary", use_container_width=True)

status_placeholder = st.empty()
render_status(status_placeholder)
st.markdown("---")

# ── Run Pipeline ────────────────────────────────────────────────────────────────
if run_btn:
    if uploaded is None and not source.strip():
        st.error("Please upload a file, or enter a YouTube URL or file path.")
    else:
        st.session_state.pipeline_done = False
        st.session_state.processing = True
        st.session_state.result = None
        st.session_state.chat_history = []
        st.session_state.pipeline_steps = {k: "pending" for k, _, _ in PIPELINE_STEPS}

        st.session_state.step_times = {}

        progress_placeholder = st.empty()
        step_starts = {}

        def update_step(key, state):
            if state == "active":
                step_starts[key] = time.perf_counter()
            else:
                st.session_state.step_times[key] = time.perf_counter() - step_starts[key]
            st.session_state.pipeline_steps[key] = state
            render_status(status_placeholder)

        render_status(status_placeholder)

        try:
            with progress_placeholder.container():
                st.info("⚙️ Pipeline running — live status is shown above. This process can take few to several minutes. Please be patient.")

            update_step("audio", "active")
            temp_path, chunks = None, []
            try:
                if uploaded is not None:
                    suffix = Path(uploaded.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        temp_path = tmp.name
                        tmp.write(uploaded.getbuffer())
                chunks = process_input(temp_path or source)
                update_step("audio", "done")

                update_step("transcript", "active")
                transcript = transcribe_all(chunks, language)
                update_step("transcript", "done")
            finally:
                if temp_path:
                    Path(temp_path).unlink(missing_ok=True)
                # remove only the per-request folder made by audio_process
                if chunks and Path(chunks[0]).parent.name.startswith("job_"):
                    shutil.rmtree(Path(chunks[0]).parent, ignore_errors=True)

            update_step("title", "active")
            title = generate_title(transcript)
            update_step("title", "done")

            update_step("summary", "active")
            summary = summarize(transcript)
            update_step("summary", "done")

            update_step("extract", "active")
            action_items  = extract_action_items(transcript)
            decisions     = extract_key_decisions(transcript)
            questions     = extract_questions(transcript)
            update_step("extract", "done")

            update_step("rag", "active")
            rag_chain = build_rag_chain(transcript)
            update_step("rag", "done")

            st.session_state.result = {
                "id": uuid.uuid4().hex,
                "created": datetime.now(),
                "title": title,
                "transcript": transcript,
                "summary": summary,
                "action_items": action_items,
                "key_decisions": decisions,
                "open_questions": questions,
                "rag_chain": rag_chain,
            }
            st.session_state.history.insert(0, st.session_state.result)
            save_session(USER_EMAIL, st.session_state.result)
            st.session_state.pipeline_done = True
            st.session_state.processing = False
            render_status(status_placeholder)
            progress_placeholder.success("✅ Analysis complete!")
            time.sleep(0.5)
            progress_placeholder.empty()
            st.rerun()

        except YouTubeDownloadError as e:
            print(e)  # full details stay in the server log
            st.session_state.processing = False
            update_step("audio", "error")
            progress_placeholder.warning(
                "YouTube blocked this download. Switch to **Upload file** and add the audio or video instead."
            )

        except Exception as e:
            st.session_state.processing = False
            for k, _, _ in PIPELINE_STEPS:
                if st.session_state.pipeline_steps.get(k) == "active":
                    update_step(k, "error")
            render_status(status_placeholder)
            progress_placeholder.error(f"❌ Error: {e}")

# ── Results ──────────────────────────────────────────────────────────────────────
if st.session_state.result:
    r = st.session_state.result
    if r.get("rag_chain") is None:
        with st.spinner("Restoring transcript search…"):
            r["rag_chain"] = build_rag_chain(r["transcript"])

    # Title banner
    st.markdown(f"""
    <div class="card">
        <div class="card-title">📌 Session Title</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.4rem;font-weight:700;color:var(--text)">
            {html.escape(str(r['title']))}
        </div>
    </div>""", unsafe_allow_html=True)

    # One tab per section, chat last
    sections = [
        ("summary",        "📋 Summary"),
        ("key_decisions",  "🔑 Key Decisions"),
        ("action_items",   "✅ Action Items"),
        ("open_questions", "❓ Open Questions"),
    ]
    *section_tabs, chat_tab = st.tabs([label for _, label in sections] + ["💬 Chat with your Meeting"])
    for tab, (key, _) in zip(section_tabs, sections):
        with tab:
            with st.container(border=True, key=f"section_{key}"):
                if key in EMPTY_MESSAGES and is_empty_section(r[key]):
                    st.info(EMPTY_MESSAGES[key])
                else:
                    st.markdown(str(r[key]))

    # ── RAG Chat ──────────────────────────────────────────────────────────────
    with chat_tab:
        # Chat history display
        if st.session_state.chat_history:
            chat_html = '<div class="chat-container">'
            for msg in st.session_state.chat_history:
                if msg["role"] == "user":
                    chat_html += f"""
                    <div class="chat-msg" style="align-items:flex-end">
                        <span class="chat-label user-label">You</span>
                        <div class="chat-bubble user-bubble">{html.escape(msg['content'])}</div>
                    </div>"""
                else:
                    chat_html += f"""
                    <div class="chat-msg" style="align-items:flex-start">
                        <span class="chat-label bot-label">🤖 Assistant</span>
                        <div class="chat-bubble bot-bubble">{html.escape(msg['content'])}</div>
                    </div>"""
            chat_html += '</div>'
            st.markdown(chat_html, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="card" style="text-align:center;padding:2rem">
                <div style="font-size:2rem;margin-bottom:0.5rem">💬</div>
                <div style="color:var(--text-muted);font-size:0.85rem">Ask anything about your meeting transcript</div>
            </div>""", unsafe_allow_html=True)

        # Chat input
        chat_col1, chat_col2 = st.columns([5, 1], gap="small")
        with chat_col1:
            user_input = st.text_input("Your question", placeholder="What were the main decisions made?", label_visibility="collapsed", key="question")
        with chat_col2:
            send_btn = st.button("Send →", use_container_width=True)

        if send_btn and user_input.strip():
            with st.spinner("Thinking…"):
                answer = ask_question(r["rag_chain"], user_input.strip())
            st.session_state.chat_history.append({"role": "user",      "content": user_input.strip()})
            st.session_state.chat_history.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.session_state.chat_history:
            if st.button("🗑️ Clear Chat", type="secondary"):
                st.session_state.chat_history = []
                st.rerun()

    with st.expander("📝 Full Transcript", expanded=False):
        st.markdown(f'<div class="transcript-box">{html.escape(str(r["transcript"]))}</div>', unsafe_allow_html=True)

else:
    # Empty state
    st.markdown("""
    <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding:2rem;text-align:center">
        <div style="font-size:4rem;margin-bottom:1rem">🎬</div>
        <div style="font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:700;color:var(--text);margin-bottom:0.5rem">
            Ready to Analyse
        </div>
        <div style="color:var(--text-muted);font-size:0.85rem;max-width:380px;line-height:1.7">
            Upload a file or paste a YouTube URL above, choose your language, and hit <strong>Analyse</strong> to get started.
        </div>
        <div style="margin-top:2rem;display:flex;gap:1rem;flex-wrap:wrap;justify-content:center">
            <span class="badge badge-purple">Transcription</span>
            <span class="badge badge-cyan">Summarisation</span>
            <span class="badge badge-green">RAG Chat</span>
        </div>
    </div>""", unsafe_allow_html=True)
