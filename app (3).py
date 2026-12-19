"""
ViralClips AI - turn long videos into viral short clips (Shorts / Reels / TikTok)
Stack: Python + Streamlit + Groq (Whisper for transcription, Llama for clip selection) + ffmpeg + yt-dlp

Run:  streamlit run app.py
Env:  GROQ_API_KEY=your_key   (or enter it in the sidebar)
      FREE_VIDEO_LIMIT=100    (optional, default 100)
"""

import hashlib
import io
import json
import os
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

import streamlit as st
import yt_dlp
from groq import Groq

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
FREE_LIMIT = int(os.getenv("FREE_VIDEO_LIMIT", "100"))
WHISPER_MODEL = "whisper-large-v3-turbo"
LLM_MODEL = "llama-3.3-70b-versatile"
CHUNK_SECONDS = 600          # audio chunk length (keeps each file well under Groq's 25MB limit)
WINDOW_CHARS = 7000          # transcript window size sent to the LLM (keeps within token limits)
DB_PATH = Path("data/app.db")
WORK_ROOT = Path(tempfile.gettempdir()) / "viralclips"

st.set_page_config(page_title="ViralClips AI", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------
# ffmpeg helpers
# --------------------------------------------------------------------------
@st.cache_resource
def get_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def run_ffmpeg(args, cwd=None):
    cmd = [get_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error"] + [str(a) for a in args]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip()[-800:] or "ffmpeg failed")


def video_duration(path: Path) -> float:
    """Read duration by parsing ffmpeg's stderr (no ffprobe needed)."""
    proc = subprocess.run([get_ffmpeg(), "-i", str(path)], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", proc.stderr)
    if not m:
        return 0.0
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


# --------------------------------------------------------------------------
# Database: usage counter + optional accounts
# --------------------------------------------------------------------------
def db():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    with db() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS users(
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   email TEXT UNIQUE NOT NULL,
                   salt TEXT NOT NULL,
                   pw_hash TEXT NOT NULL,
                   created_at REAL NOT NULL)"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS jobs(
                   id INTEGER PRIMARY KEY AUTOINCREMENT,
                   user_id INTEGER,
                   source TEXT,
                   created_at REAL NOT NULL)"""
        )


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 200_000).hex()


def register_user(email: str, password: str):
    email = email.strip().lower()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email):
        return None, "Please enter a valid email."
    if len(password) < 6:
        return None, "Password must be at least 6 characters."
    salt = secrets.token_hex(16)
    try:
        with db() as c:
            cur = c.execute(
                "INSERT INTO users(email,salt,pw_hash,created_at) VALUES(?,?,?,?)",
                (email, salt, _hash(password, salt), time.time()),
            )
            return {"id": cur.lastrowid, "email": email}, None
    except sqlite3.IntegrityError:
        return None, "That email is already registered."


def login_user(email: str, password: str):
    email = email.strip().lower()
    with db() as c:
        row = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
    if row and secrets.compare_digest(row["pw_hash"], _hash(password, row["salt"])):
        return {"id": row["id"], "email": row["email"]}, None
    return None, "Invalid email or password."


def free_videos_used() -> int:
    with db() as c:
        return c.execute("SELECT COUNT(*) FROM jobs WHERE user_id IS NULL").fetchone()[0]


def record_job(user, source: str):
    with db() as c:
        c.execute(
            "INSERT INTO jobs(user_id,source,created_at) VALUES(?,?,?)",
            (user["id"] if user else None, source[:200], time.time()),
        )


# --------------------------------------------------------------------------
# Video input
# --------------------------------------------------------------------------
def download_video(url: str, outdir: Path, cookies_file: Path | None, browser: str | None,
                   max_minutes: int, log) -> Path:
    """Download with several fallback strategies (YouTube often answers 403 to the first one)."""

    def hook(d):
        if d.get("status") == "downloading":
            log(f"Downloading... {d.get('_percent_str', '').strip()}")

    base = {
        "outtmpl": str(outdir / "source.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "ffmpeg_location": get_ffmpeg(),
        "quiet": True,
        "no_warnings": True,
        "retries": 5,
        "fragment_retries": 5,
        "concurrent_fragment_downloads": 1,
        "match_filter": yt_dlp.utils.match_filter_func(f"duration <= {max_minutes * 60}"),
        "progress_hooks": [hook],
    }
    if cookies_file:
        base["cookiefile"] = str(cookies_file)
    elif browser:
        base["cookiesfrombrowser"] = (browser,)

    attempts = [
        {"format": "bv*[height<=1080]+ba/b[height<=1080]/b"},
        {"format": "bv*[height<=720]+ba/b[height<=720]/b",
         "extractor_args": {"youtube": {"player_client": ["tv", "mweb", "web_safari"]}}},
        {"format": "b[height<=720]/b",
         "extractor_args": {"youtube": {"player_client": ["android_vr", "ios"]}}},
    ]

    last_err = None
    for i, extra in enumerate(attempts, 1):
        for f in outdir.glob("source.*"):
            f.unlink(missing_ok=True)
        try:
            log(f"Downloading video (attempt {i}/{len(attempts)})...")
            with yt_dlp.YoutubeDL({**base, **extra}) as ydl:
                ydl.download([url])
            files = [f for f in outdir.glob("source.*") if f.suffix not in (".part", ".ytdl")]
            if files:
                return files[0]
            last_err = RuntimeError(
                f"No file downloaded (the video may be longer than {max_minutes} min, private, or blocked)."
            )
        except Exception as e:
            last_err = e
    raise RuntimeError(
        f"{last_err}\n\nTips: 1) run `pip install -U yt-dlp` and restart the app, "
        "2) pick your browser under 'Use browser cookies' (log in to YouTube there first), "
        "3) or download the video yourself and use the 'Upload file' tab."
    )


# --------------------------------------------------------------------------
# Groq: transcription + viral moment detection
# --------------------------------------------------------------------------
def with_retry(fn, tries=4):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # rate limits / transient errors
            if i == tries - 1:
                raise
            time.sleep(2 ** (i + 1))


def transcribe_video(client: Groq, video: Path, workdir: Path, language: str | None, log):
    """Extract compressed audio, split into chunks, transcribe each, return segment list."""
    audio_dir = workdir / "audio"
    audio_dir.mkdir(exist_ok=True)
    log("Extracting audio...")
    run_ffmpeg([
        "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "32k",
        "-f", "segment", "-segment_time", CHUNK_SECONDS, "-reset_timestamps", "1",
        audio_dir / "chunk_%03d.mp3",
    ])
    chunks = sorted(audio_dir.glob("chunk_*.mp3"))
    if not chunks:
        raise RuntimeError("No audio track found in this video.")

    segments = []
    for i, chunk in enumerate(chunks):
        log(f"Transcribing audio part {i + 1}/{len(chunks)}...")
        offset = i * CHUNK_SECONDS
        data_bytes = chunk.read_bytes()

        def call():
            kwargs = dict(
                file=(chunk.name, data_bytes),
                model=WHISPER_MODEL,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                temperature=0.0,
            )
            if language:
                kwargs["language"] = language
            return client.audio.transcriptions.create(**kwargs)

        resp = with_retry(call)
        data = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
        for s in data.get("segments") or []:
            text = (s.get("text") or "").strip()
            if text:
                segments.append({
                    "start": float(s["start"]) + offset,
                    "end": float(s["end"]) + offset,
                    "text": text,
                })
    if not segments:
        raise RuntimeError("Transcription returned no speech. Is there spoken audio in this video?")
    return segments


def build_windows(segments):
    windows, cur, size = [], [], 0
    for s in segments:
        line = f"[{s['start']:.1f}-{s['end']:.1f}] {s['text']}"
        if size + len(line) > WINDOW_CHARS and cur:
            windows.append(cur)
            cur, size = [], 0
        cur.append(line)
        size += len(line) + 1
    if cur:
        windows.append(cur)
    return ["\n".join(w) for w in windows]


SYSTEM_PROMPT = """You are an expert short-form video editor who creates viral YouTube Shorts, Instagram Reels, Facebook Reels and TikToks.
You receive a timestamped transcript excerpt: each line is "[start_seconds-end_seconds] text".
Pick the moments most likely to go viral: strong hooks in the first 3 seconds, emotional or surprising statements, bold opinions, stories with a payoff, practical tips, humor, or cliffhangers.
Each clip must be self-contained (makes sense without the rest of the video), start at the beginning of a sentence and end at the end of a thought.
Return ONLY valid JSON in this exact shape:
{"clips":[{"start": <seconds>, "end": <seconds>, "title": "<catchy title, max 70 chars>", "hook": "<the opening line or on-screen hook>", "score": <integer 1-100 virality potential>, "reason": "<one sentence why it works>", "hashtags": ["#tag1","#tag2","#tag3","#tag4","#tag5"], "description": "<engaging 1-2 sentence caption for social media>"}]}
Use start/end values taken from the transcript timestamps."""


def find_clips(client: Groq, segments, n_clips, min_len, max_len, language_hint, log):
    windows = build_windows(segments)
    per_window = n_clips + 2 if len(windows) == 1 else 3
    candidates = []
    for i, w in enumerate(windows):
        log(f"AI is hunting for viral moments ({i + 1}/{len(windows)})...")
        user_msg = (
            f"Find up to {per_window} clips. Each clip must be between {min_len} and {max_len} seconds long.\n"
            f"Write titles, hooks, descriptions and hashtags in {language_hint or 'the same language as the transcript'}.\n\n"
            f"TRANSCRIPT:\n{w}"
        )

        def call():
            return client.chat.completions.create(
                model=LLM_MODEL,
                messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                temperature=0.5,
                response_format={"type": "json_object"},
            )

        try:
            resp = with_retry(call)
            data = json.loads(resp.choices[0].message.content)
            candidates.extend(data.get("clips", []))
        except Exception as e:
            log(f"Skipped one window ({str(e)[:80]})")
        time.sleep(1.5)
    return candidates


def refine_clips(candidates, segments, n_clips, min_len, max_len, duration):
    """Snap to sentence boundaries, enforce length, remove overlaps, keep the best N."""
    starts = [s["start"] for s in segments]
    ends = [s["end"] for s in segments]
    good = []
    for c in candidates:
        try:
            st_, en_ = float(c["start"]), float(c["end"])
        except Exception:
            continue
        if en_ <= st_:
            continue
        start = min(starts, key=lambda x: abs(x - st_))
        end = min(ends, key=lambda x: abs(x - en_))
        if end - start > max_len:  # trim to last segment end that fits
            fitting = [e for e in ends if start + min_len <= e <= start + max_len]
            end = max(fitting) if fitting else start + max_len
        if end - start < min_len:
            end = min(start + min_len, duration)
        end = min(end, duration)
        if end - start < max(5, min_len * 0.6):
            continue
        c = dict(c)
        c.update(start=round(start, 2), end=round(end, 2))
        c["score"] = int(c.get("score") or 0)
        good.append(c)

    good.sort(key=lambda x: x["score"], reverse=True)
    chosen = []
    for c in good:
        overlap = any(
            min(c["end"], k["end"]) - max(c["start"], k["start"]) > 0.3 * (c["end"] - c["start"])
            for k in chosen
        )
        if not overlap:
            chosen.append(c)
        if len(chosen) >= n_clips:
            break
    return chosen


# --------------------------------------------------------------------------
# Clip rendering
# --------------------------------------------------------------------------
def srt_time(t: float) -> str:
    t = max(t, 0)
    h, rem = divmod(int(t), 3600)
    m, s = divmod(rem, 60)
    ms = int(round((t - int(t)) * 1000))
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def make_srt(segments, start, end, path: Path, words_per_line=5):
    lines, idx = [], 1
    for s in segments:
        if s["end"] <= start or s["start"] >= end:
            continue
        words = s["text"].split()
        if not words:
            continue
        groups = [words[i:i + words_per_line] for i in range(0, len(words), words_per_line)]
        seg_start, seg_end = max(s["start"], start), min(s["end"], end)
        step = (seg_end - seg_start) / len(groups)
        for g_i, g in enumerate(groups):
            a = seg_start + g_i * step - start
            b = seg_start + (g_i + 1) * step - start
            lines.append(f"{idx}\n{srt_time(a)} --> {srt_time(b)}\n{' '.join(g)}\n")
            idx += 1
    path.write_text("\n".join(lines), encoding="utf-8")
    return idx > 1


def render_clip(video: Path, start: float, end: float, out: Path, fmt: str, srt: Path | None):
    """Cut + reframe (+ burn captions). srt must live in out.parent (referenced by relative name)."""
    sub = None
    if srt:
        size, margin = (12, 45) if fmt != "Original (keep aspect ratio)" else (16, 25)
        sub = (
            f"subtitles={srt.name}:force_style='FontName=Arial,FontSize={size},Bold=1,"
            f"PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=3,"
            f"Shadow=0,Alignment=2,MarginV={margin}'"
        )

    base = ["-ss", f"{start:.2f}", "-i", video, "-t", f"{end - start:.2f}"]
    enc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart"]

    if fmt == "Vertical 9:16 (blurred background)":
        fc = (
            "[0:v]split[a][b];"
            "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=25:5[bg];"
            "[b]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
        )
        if sub:
            fc += f";[v]{sub}[vout]"
            args = base + ["-filter_complex", fc, "-map", "[vout]", "-map", "0:a?"] + enc
        else:
            args = base + ["-filter_complex", fc, "-map", "[v]", "-map", "0:a?"] + enc
    else:
        if fmt.startswith("Vertical 9:16 (center"):
            vf = "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        else:
            vf = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
        if sub:
            vf += "," + sub
        args = base + ["-vf", vf] + enc

    run_ffmpeg(args + [out], cwd=out.parent)


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", s).strip("_")[:50] or "clip"


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def process(video: Path, workdir: Path, client: Groq, opts: dict, status):
    def log(msg):
        status.update(label=msg)

    duration = video_duration(video)
    if duration <= 0:
        raise RuntimeError("Could not read the video file. Is it a valid video?")

    segments = transcribe_video(client, video, workdir, opts["language"], log)
    candidates = find_clips(client, segments, opts["n_clips"], opts["min_len"], opts["max_len"],
                            opts["output_language"], log)
    clips = refine_clips(candidates, segments, opts["n_clips"], opts["min_len"], opts["max_len"], duration)
    if not clips:
        raise RuntimeError("The AI could not find suitable clips. Try a lower minimum length or another video.")

    out_dir = workdir / "clips"
    out_dir.mkdir(exist_ok=True)
    results = []
    for i, c in enumerate(clips, 1):
        log(f"Rendering clip {i}/{len(clips)}: {c['title'][:40]}...")
        out = out_dir / f"{i:02d}_{safe_name(c['title'])}.mp4"
        srt_path = None
        if opts["captions"]:
            srt_path = out_dir / f"{i:02d}.srt"
            if not make_srt(segments, c["start"], c["end"], srt_path):
                srt_path = None
        try:
            render_clip(video, c["start"], c["end"], out, opts["format"], srt_path)
        except RuntimeError:
            if srt_path:  # captions need libass; retry without them
                render_clip(video, c["start"], c["end"], out, opts["format"], None)
                c["note"] = "Captions unavailable on this ffmpeg build."
            else:
                raise
        c["file"] = str(out)
        results.append(c)
    return results


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
init_db()
st.session_state.setdefault("user", None)
st.session_state.setdefault("results", None)

st.title("🎬 ViralClips AI")
st.caption("Turn long videos into viral Shorts, Reels & TikToks — automatically.")

if not get_ffmpeg():
    st.error("ffmpeg was not found. Install it (e.g. `sudo apt install ffmpeg`) or `pip install imageio-ffmpeg`.")
    st.stop()

# ---- Sidebar: API key, usage, account
with st.sidebar:
    st.header("⚙️ Settings")
    default_key = os.getenv("GROQ_API_KEY", "")
    try:
        default_key = default_key or st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input("Groq API key", value=default_key, type="password",
                            help="Get a free key at console.groq.com")

    st.divider()
    used = free_videos_used()
    remaining = max(FREE_LIMIT - used, 0)
    user = st.session_state["user"]
    if user:
        st.success(f"Logged in as {user['email']}")
        st.caption("Unlimited videos.")
        if st.button("Log out"):
            st.session_state["user"] = None
            st.rerun()
    else:
        if remaining > 0:
            st.info(f"🎁 Free videos left (no login needed): **{remaining} / {FREE_LIMIT}**")
        else:
            st.warning("The free quota is used up. Please log in or register to continue.")
        with st.expander("Login / Register", expanded=remaining == 0):
            tab_in, tab_up = st.tabs(["Login", "Register"])
            with tab_in:
                e = st.text_input("Email", key="li_email")
                p = st.text_input("Password", type="password", key="li_pw")
                if st.button("Login"):
                    u, err = login_user(e, p)
                    if u:
                        st.session_state["user"] = u
                        st.rerun()
                    st.error(err)
            with tab_up:
                e2 = st.text_input("Email", key="su_email")
                p2 = st.text_input("Password", type="password", key="su_pw")
                if st.button("Create account"):
                    u, err = register_user(e2, p2)
                    if u:
                        st.session_state["user"] = u
                        st.rerun()
                    st.error(err)

# ---- Input
col_in, col_opt = st.columns([3, 2], gap="large")

with col_in:
    st.subheader("1. Add your video")
    tab_link, tab_upload = st.tabs(["🔗 From link", "📁 Upload file"])
    with tab_link:
        url = st.text_input("Video URL (YouTube, Facebook, Vimeo, X, TikTok...)",
                            placeholder="https://www.youtube.com/watch?v=...")
        browser = st.selectbox(
            "Use browser cookies (fixes 403 / 'sign in' errors when running locally)",
            ["None", "firefox", "chrome", "edge", "brave"],
            help="Log in to YouTube in that browser first. For Chrome/Edge, close the browser before generating.",
        )
        cookies = st.file_uploader("Or upload cookies.txt", type=["txt"], key="cookies")
    with tab_upload:
        uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "mkv", "webm", "avi", "m4v"])

with col_opt:
    st.subheader("2. Choose your style")
    n_clips = st.slider("Number of clips", 1, 10, 4)
    min_len, max_len = st.slider("Clip length (seconds)", 15, 120, (25, 60))
    fmt = st.selectbox("Format", [
        "Vertical 9:16 (center crop)",
        "Vertical 9:16 (blurred background)",
        "Original (keep aspect ratio)",
    ])
    captions = st.checkbox("Burn-in captions", value=True)
    language = st.text_input("Spoken language code (optional)", placeholder="en, ur, hi, ar ... (blank = auto)")
    output_language = st.text_input("Language for titles/hashtags (optional)", placeholder="same as video")
    max_minutes = st.number_input("Max video length for links (minutes)", 5, 360, 120)

go = st.button("🚀 Generate viral clips", type="primary", use_container_width=True)

# ---- Run
if go:
    user = st.session_state["user"]
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif not url.strip() and not uploaded:
        st.error("Please paste a video link or upload a video.")
    elif not user and free_videos_used() >= FREE_LIMIT:
        st.error("Free quota reached. Please log in or register from the sidebar to continue.")
    elif min_len >= max_len:
        st.error("Minimum length must be smaller than maximum length.")
    else:
        client = Groq(api_key=api_key)
        workdir = WORK_ROOT / uuid.uuid4().hex
        workdir.mkdir(parents=True, exist_ok=True)
        opts = dict(n_clips=n_clips, min_len=min_len, max_len=max_len, format=fmt, captions=captions,
                    language=language.strip() or None, output_language=output_language.strip())
        st.session_state["results"] = None
        with st.status("Starting...", expanded=True) as status:
            try:
                if uploaded:
                    status.update(label="Saving uploaded video...")
                    video = workdir / f"source{Path(uploaded.name).suffix or '.mp4'}"
                    video.write_bytes(uploaded.getbuffer())
                    source = f"upload:{uploaded.name}"
                else:
                    cookie_path = None
                    if cookies:
                        cookie_path = workdir / "cookies.txt"
                        cookie_path.write_bytes(cookies.getbuffer())
                    video = download_video(url.strip(), workdir, cookie_path,
                                           None if browser == "None" else browser,
                                           int(max_minutes), lambda m: status.update(label=m))
                    source = url.strip()

                results = process(video, workdir, client, opts, status)
                record_job(user, source)
                video.unlink(missing_ok=True)
                st.session_state["results"] = results
                status.update(label=f"Done! {len(results)} clips ready.", state="complete")
            except Exception as e:
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}")

# ---- Results
results = st.session_state.get("results")
if results:
    st.divider()
    st.subheader("🔥 Your viral clips")

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for c in results:
            z.write(c["file"], Path(c["file"]).name)
    st.download_button("⬇️ Download all clips (ZIP)", buf.getvalue(), "viral_clips.zip", "application/zip")

    cols = st.columns(2, gap="large")
    for i, c in enumerate(results):
        with cols[i % 2]:
            st.markdown(f"### {c['title']}")
            st.progress(min(max(c["score"], 0), 100) / 100, text=f"Virality score: {c['score']}/100")
            try:
                st.video(c["file"])
            except Exception:
                st.warning("Preview unavailable — use the download button.")
            st.markdown(f"**Hook:** {c.get('hook', '')}")
            st.caption(f"Why it works: {c.get('reason', '')}  •  {c['start']:.0f}s → {c['end']:.0f}s "
                       f"({c['end'] - c['start']:.0f}s)")
            tags = " ".join(c.get("hashtags", []))
            st.text_area("Caption + hashtags", f"{c.get('title', '')}\n\n{c.get('description', '')}\n\n{tags}",
                         key=f"cap_{i}", height=150)
            if c.get("note"):
                st.caption(c["note"])
            with open(c["file"], "rb") as f:
                st.download_button("⬇️ Download clip", f.read(), Path(c["file"]).name, "video/mp4", key=f"dl_{i}")
