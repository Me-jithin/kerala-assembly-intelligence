# ============================================================
# pipeline_server.py — The Unified FastAPI Backend
#
# Replaces dev_server.py with a full pipeline server.
# Exposes two endpoints:
#
#   POST /api/process   — full pipeline given a YouTube URL
#   POST /api/ask       — RAG Q&A across all stored sessions
#   GET  /api/status/{job_id}  — poll pipeline progress
#
# Pipeline steps (run in background, polled by frontend):
#   1. Transcript   (YouTube captions → Whisper fallback)
#   2. Speaker ID   (OCR + face recognition at diarization boundaries)
#   3. Translation  (Malayalam → English via Ollama)
#   4. Insights     (summary, article, questions, suggestions)
#   5. RAG index    (store chunks in ChromaDB)
# ============================================================

import sys
import os
import uuid
import json
import threading
import time
import re
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"  # Prevent mkl_malloc crash on Windows

# Load .env file
try:
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip("'\"")
except Exception:
    pass

# ── ensure "phase 1" modules are importable ──────────────────
BASE_DIR = Path(__file__).parent
PHASE1   = BASE_DIR / "phase 1"
sys.path.insert(0, str(PHASE1))

# GPU lock — prevents concurrent Whisper jobs from sharing VRAM and causing CUDA OOM
_GPU_LOCK = threading.Lock()


if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── FastAPI ───────────────────────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import FileResponse
    from pydantic import BaseModel
    import uvicorn
except ImportError:
    print("❌ FastAPI not installed. Run:  pip install fastapi uvicorn")
    sys.exit(1)

# ── Phase 1 modules ───────────────────────────────────────────
from get_transcript import fetch_transcript, extract_video_id
from translate      import translate_text
from insights       import generate_all_insights
from rag            import store_session, ask_question, collection, embedder

# Optional: stream_detection for speaker identification
try:
    from stream_detection import process_youtube_timestamps, run_ocr, run_face_match
    SPEAKER_DETECTION_AVAILABLE = True
except Exception as e:
    print(f"[Pipeline] Speaker detection unavailable: {e}")
    SPEAKER_DETECTION_AVAILABLE = False

# Optional: diarize for speaker boundaries
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.expanduser("~/.env"))
    HF_TOKEN = os.getenv("HF_TOKEN")
    if HF_TOKEN:
        from diarize import diarize
        DIARIZE_AVAILABLE = True
        print("[Pipeline] Diarization available (HF_TOKEN found).")
    else:
        DIARIZE_AVAILABLE = False
        print("[Pipeline] Diarization skipped (no HF_TOKEN).")
except Exception:
    DIARIZE_AVAILABLE = False

# ─────────────────────────────────────────────────────────────
# Job state store (in-memory, keyed by job_id UUID)
# ─────────────────────────────────────────────────────────────
# Each job looks like:
# {
#   "status":   "running" | "done" | "error",
#   "steps": [
#     {"name": "Transcript", "status": "done", "detail": "..."},
#     {"name": "Speaker ID", "status": "running", "detail": ""},
#     ...
#   ],
#   "result":   { ... }   # populated when status == "done"
#   "error":    "..."     # populated when status == "error"
# }
jobs: dict[str, dict] = {}

STEP_NAMES = [
    "Transcript",
    "Speaker ID",
    "Translation",
    "Insights",
    "RAG Index",
]

def _make_steps():
    return [{"name": n, "status": "pending", "detail": ""} for n in STEP_NAMES]

def _set_step(job, idx, status, detail=""):
    job["steps"][idx]["status"] = status
    job["steps"][idx]["detail"] = detail

# ─────────────────────────────────────────────────────────────
# The actual pipeline (runs in a background thread)
# ─────────────────────────────────────────────────────────────

def _is_non_latin(lines: list) -> bool:
    """
    Returns True if the transcript lines contain predominantly non-Latin script
    (e.g. Malayalam, Tamil, Hindi, Arabic). Used to decide whether to skip
    YouTube captions and fall back to Whisper for phonetic Manglish output.
    """
    # Collect all text characters (strip timestamps and whitespace)
    sample_text = " ".join(lines[:30])  # check first 30 lines
    # Count non-ASCII chars vs total printable chars
    non_latin = sum(1 for c in sample_text if ord(c) > 127)
    total = sum(1 for c in sample_text if c.strip())
    if total == 0:
        return False
    return (non_latin / total) > 0.3  # >30% non-Latin → skip to Whisper

def run_pipeline(job_id: str, video_url: str):
    job = jobs[job_id]
    steps = job["steps"]
    video_id = extract_video_id(video_url)

    try:
        # ── STEP 0: Transcript ────────────────────────────────
        _set_step(job, 0, "running", "Fetching YouTube captions...")
        raw_lines = []
        use_whisper = False
        try:
            from transcribe_yt_audio import romanize_indic
            fetched = fetch_transcript(video_id)
            if fetched:
                # Romanize native Indic/Malayalam captions directly into clean Manglish
                raw_lines = [romanize_indic(line) for line in fetched]
                _set_step(job, 0, "done", f"YouTube captions: {len(raw_lines)} segments")
                transcript_source = "youtube_captions"
            else:
                use_whisper = True
        except Exception as cap_err:
            print(f"[Pipeline] YouTube captions unavailable ({cap_err}) — falling back to Whisper.")
            use_whisper = True

        if use_whisper:
            _set_step(job, 0, "running", "Whisper transcription in progress...")
            try:
                import transcribe_yt_audio as tya
                # Acquire GPU lock — only one Whisper job runs at a time to prevent CUDA OOM
                with _GPU_LOCK:
                    whisper_file = tya.transcribe(video_url, model_size="medium", device="auto")
                with open(whisper_file, "r", encoding="utf-8") as f:
                    raw_lines = [l.strip() for l in f.readlines() if l.strip()]
                _set_step(job, 0, "done", f"Whisper transcript: {len(raw_lines)} lines")
                transcript_source = "whisper"
            except Exception as w_err:
                _set_step(job, 0, "error", str(w_err))
                job["status"] = "error"
                job["error"]  = f"Transcript failed: {w_err}"
                return

        # Build plain text from lines for downstream processing
        full_text = "\n".join(raw_lines)

        # ── STEP 1: Speaker ID ────────────────────────────────
        _set_step(job, 1, "running", "Detecting speakers via OCR + face recognition...")
        speaker_map = {}  # {second: speaker_name}
        identified_speaker = "Unknown Speaker"

        if SPEAKER_DETECTION_AVAILABLE:
            try:
                # Get speaker-change timestamps from diarization or sample timestamps
                if DIARIZE_AVAILABLE:
                    # Download audio for diarization
                    import yt_dlp, tempfile
                    audio_path = os.path.join(tempfile.gettempdir(), f"{video_id}_audio.wav")
                    ydl_opts = {
                        "format": "bestaudio/best",
                        "outtmpl": audio_path.replace(".wav", ".%(ext)s"),
                        "postprocessors": [{
                            "key": "FFmpegExtractAudio",
                            "preferredcodec": "wav",
                        }],
                        "quiet": True
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([video_url])
                    turns = diarize(audio_path)
                    # Sample mid-point of each speaker turn for OCR/face
                    timestamps = [
                        (start + end) / 2
                        for start, end, _ in turns[:10]  # limit to first 10
                    ]
                    _set_step(job, 1, "running", f"Diarization: {len(turns)} turns. Running OCR/face on {len(timestamps)} keyframes...")
                else:
                    # Sample every 60s for the first 10 minutes as fallback
                    timestamps = list(range(30, min(600, len(raw_lines) * 3), 60))

                # Download low-res video once and process all timestamps
                import cv2, pickle
                import yt_dlp, tempfile
                temp_vid = os.path.join(tempfile.gettempdir(), f"{video_id}_lowres_{uuid.uuid4().hex[:6]}.mp4")
                ydl_opts = {
                    "format": "18/worstvideo[height>=240]/worst",
                    "outtmpl": temp_vid,
                    "quiet": True,
                    "overwrites": True,
                    "no_warnings": True,
                }
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([video_url])

                cap = cv2.VideoCapture(temp_vid)
                # Search for face_database.pkl — lives in phase2 from download_mlas.py
                FACE_DB_CANDIDATES = [
                    r"C:\Users\JITHIIN\phase2\face_database.pkl",
                    str(PHASE1 / "face_database.pkl"),
                    "face_database.pkl",
                ]
                face_db_path = next((p for p in FACE_DB_CANDIDATES if os.path.exists(p)), None)
                if face_db_path:
                    print(f"[Pipeline] Using face database: {face_db_path}")
                else:
                    print("[Pipeline] ⚠️  No face_database.pkl found — face recognition will be skipped")
                name_counts: dict[str, int] = {}

                for ts in timestamps:
                    cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
                    ret, frame = cap.read()
                    if not ret:
                        print(f"[Pipeline] ⚠️  Could not read frame at {ts}s")
                        continue
                    ocr_name  = run_ocr(frame)
                    face_name = run_face_match(frame, db_path=face_db_path)
                    name = ocr_name or (face_name.split(" (")[0] if face_name else None)
                    print(f"[Pipeline] @{ts}s → OCR={ocr_name!r}  Face={face_name!r}  →  Name={name!r}")
                    if name:
                        speaker_map[int(ts)] = name
                        name_counts[name] = name_counts.get(name, 0) + 1
                        _set_step(job, 1, "running", f"Detected: {name} at {int(ts)}s")

                cap.release()
                if os.path.exists(temp_vid):
                    os.remove(temp_vid)

                # Most frequently detected name = primary speaker
                if name_counts:
                    identified_speaker = max(name_counts, key=name_counts.get)

                _set_step(job, 1, "done", f"Primary speaker: {identified_speaker}")
            except Exception as spk_err:
                _set_step(job, 1, "done", f"Speaker detection partial: {spk_err}")
        else:
            _set_step(job, 1, "done", "Speaker detection libraries not available — skipped")

        # ── STEP 2: Translation ───────────────────────────────
        _set_step(job, 2, "running", "Detecting language and translating if needed...")
        # Detect if text contains Malayalam script (Unicode range 0D00-0D7F), came from Whisper, or is Manglish
        malayalam_chars = sum(1 for c in full_text if '\u0d00' <= c <= '\u0d7f')
        is_malayalam    = (malayalam_chars > 0) or (transcript_source == "whisper") or any(
            w in full_text.lower() for w in ["samaram", "shakthamai", "kendra", "sammidaanangal", "yuvadil", "varkal", "nileville", "leke", "muppad", "njan", "eningal", "swagatham"]
        )

        if is_malayalam:
            _set_step(job, 2, "running", f"Malayalam / Manglish detected ({malayalam_chars} script chars). Translating...")
            try:
                translated_text = translate_text(full_text)
                _set_step(job, 2, "done", "Malayalam / Manglish → English translation complete")
            except Exception as tr_err:
                print(f"[Pipeline] Translation error: {tr_err}")
                translated_text = full_text
                _set_step(job, 2, "done", f"Translation failed ({tr_err}). Retaining original transcript.")
        else:
            translated_text = full_text
            _set_step(job, 2, "done", "English detected — no translation needed")

        # ── STEP 3: Insights ─────────────────────────────
        _set_step(job, 3, "running", "Generating summary, news article, questions, and suggestions...")
        # Use up to 6000 chars of translated text to give the LLM more context
        insight_text = translated_text[:6000]

        # ── Transcript quality assessment ───────────────────────
        # Count how many "real" English words are in the translated text.
        # If < 30% look like real English words, the transcript is still
        # largely garbage phonetic noise — tell the LLM so it doesn't hallucinate.
        import re as _re
        _words = _re.findall(r'[A-Za-z]{3,}', insight_text)
        _common_en = {
            'the','and','for','that','this','with','are','was','were','have',
            'has','been','from','they','will','would','could','should','about',
            'which','their','into','more','when','also','than','then','its',
            'not','but','can','all','said','one','out','had','her','his','him',
        }
        _real = sum(1 for w in _words if w.lower() in _common_en or len(w) >= 5)
        _quality_ratio = (_real / len(_words)) if _words else 0.0
        _is_low_quality = _quality_ratio < 0.15  # < 15% real words → poor audio

        if _is_low_quality:
            _quality_note = (
                "\n\n[IMPORTANT CONTEXT]: The transcript above was produced by automatic speech "
                "recognition (Whisper) on a low-quality or noisy audio recording. "
                "The text may contain phonetically approximated words (\"Manglish\") that are "
                "hard to understand. Do NOT invent or hallucinate facts. "
                "If the content is unclear, say so honestly and summarize only what can be "
                "reasonably inferred from the available text."
            )
            print(f"[Pipeline] ⚠️  Low-quality transcript detected (quality_ratio={_quality_ratio:.2f}). Injecting quality note into prompts.")
        else:
            _quality_note = ""
            print(f"[Pipeline] ✅ Transcript quality OK (quality_ratio={_quality_ratio:.2f})")

        try:
            insights = generate_all_insights(insight_text, speaker=identified_speaker, quality_note=_quality_note)
            _set_step(job, 3, "done", "All 4 insights generated")
        except Exception as ins_err:
            print(f"[Pipeline] Insights error: {ins_err}")
            _set_step(job, 3, "done", f"Insights skipped: {ins_err}")
            insights = {
                "summary": f"[Summary unavailable: {ins_err}]",
                "news_article": f"[Article unavailable: {ins_err}]",
                "questions": [f"Discussion questions unavailable ({ins_err})"],
                "suggestions": [f"Suggestions unavailable ({ins_err})"]
            }

        # ── STEP 4: RAG Index ─────────────────────────────────
        _set_step(job, 4, "running", "Storing transcript in searchable archive (ChromaDB)...")
        if collection is not None and embedder is not None:
            store_session(translated_text, video_id, speaker=identified_speaker)
            _set_step(job, 4, "done", f"Session '{video_id}' indexed in RAG")
        else:
            _set_step(job, 4, "done", "RAG not available — skipped")

        # ── Parse segments for frontend rendering ─────────────
        segments = []
        for line in raw_lines:
            if line.startswith('[') and ']' in line:
                parts = line.split(']', 1)
                timestamp = parts[0][1:].strip()
                text      = parts[1].strip()
                tp        = list(map(int, timestamp.split(':')))
                seconds   = tp[0]*3600 + tp[1]*60 + tp[2] if len(tp) == 3 else tp[0]*60 + tp[1]
                # Attach speaker name if we identified one near this timestamp
                speaker_at = _nearest_speaker(speaker_map, seconds)
                segments.append({
                    "timestamp": timestamp,
                    "seconds":   seconds,
                    "text":      text,
                    "speaker":   speaker_at or identified_speaker,
                })

        # ── Mark job done ─────────────────────────────────────
        job["result"] = {
            "video_id":   video_id,
            "speaker":    identified_speaker,
            "source":     transcript_source,
            "segments":   segments,
            "insights":   insights,
        }
        job["status"] = "done"
        print(f"[Pipeline] ✅ Job {job_id} complete.")

    except Exception as e:
        import traceback
        job["status"] = "error"
        job["error"]  = str(e)
        job["steps"][next((i for i, s in enumerate(steps) if s["status"] == "running"), 0)]["status"] = "error"
        print(f"[Pipeline] ❌ Job {job_id} failed: {e}")
        traceback.print_exc()


def _nearest_speaker(speaker_map: dict, seconds: int) -> str | None:
    """Returns the speaker name closest in time to 'seconds'."""
    if not speaker_map:
        return None
    closest = min(speaker_map.keys(), key=lambda t: abs(t - seconds))
    if abs(closest - seconds) <= 90:   # within 90 seconds
        return speaker_map[closest]
    return None


# ─────────────────────────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────────────────────────

app = FastAPI(title="Kerala Assembly Intelligence API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class ProcessRequest(BaseModel):
    url: str

class AskRequest(BaseModel):
    question: str
    session_filter: str | None = None

# Serve frontend static files — mount at /static AND serve CSS/JS directly
app.mount("/static", StaticFiles(directory=str(BASE_DIR)), name="static")

@app.get("/")
def serve_index():
    return FileResponse(str(BASE_DIR / "index.html"))

@app.get("/index.css")
def serve_css():
    return FileResponse(str(BASE_DIR / "index.css"), media_type="text/css")

@app.get("/index.js")
def serve_js():
    return FileResponse(str(BASE_DIR / "index.js"), media_type="application/javascript")

@app.post("/api/process")
def start_pipeline(req: ProcessRequest):
    """
    Starts the full pipeline for a YouTube URL.
    Returns a job_id immediately — poll /api/status/{job_id} for progress.
    """
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "running",
        "steps":  _make_steps(),
        "result": None,
        "error":  None,
    }
    # Run pipeline in background thread so we can return immediately
    t = threading.Thread(target=run_pipeline, args=(job_id, req.url), daemon=True)
    t.start()
    return {"job_id": job_id}

@app.get("/api/status/{job_id}")
def get_status(job_id: str):
    """
    Returns current pipeline progress for polling.
    Frontend calls this every 2 seconds.
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return {
        "status": job["status"],
        "steps":  job["steps"],
        "result": job["result"],
        "error":  job["error"],
    }

@app.post("/api/ask")
def rag_ask(req: AskRequest):
    """
    RAG Q&A endpoint — searches all stored sessions and answers using Ollama.
    """
    if collection is None or embedder is None:
        raise HTTPException(status_code=503, detail="RAG not initialized")
    try:
        answer = ask_question(req.question, top_k=3, session_filter=req.session_filter)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/sessions")
def list_sessions():
    """Returns a list of all indexed session IDs."""
    if collection is None:
        return {"sessions": []}
    try:
        all_meta = collection.get()["metadatas"]
        session_ids = list({m.get("session", "?") for m in all_meta if m})
        return {"sessions": session_ids}
    except Exception:
        return {"sessions": []}


if __name__ == "__main__":
    print("🚀 Kerala Assembly Intelligence Pipeline Server")
    print("   http://localhost:8001")
    print("   Press Ctrl+C to stop\n")
    uvicorn.run(app, host="0.0.0.0", port=8001, log_level="info")
