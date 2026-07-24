# 🏛️ Kerala Assembly Intelligence Pipeline

> **AI-Powered Parliamentary Speech Analysis, Multilingual Summarization, Speaker Identification, and RAG Knowledge Retrieval System**

---

## 📌 Executive Overview

The **Kerala Assembly Intelligence Pipeline** is an end-to-end multi-stage AI system engineered to transcribe, analyze, translate, and index parliamentary proceedings and public speeches (with primary specialization in **Malayalam** and **Manglish**).

The system integrates high-performance cloud AI (Groq Whisper API & Groq Llama 3.1 LLM), local machine learning fallbacks (`faster-whisper`, OpenCV facial recognition, OCR), dual-language narrative generation (**English & Malayalam**), and vector database semantic search (**ChromaDB**).

---

## 🏗️ System Architecture & Pipeline Flow

```mermaid
flowchart TD
    A[YouTube Video / Audio Stream] --> B{Native YouTube Captions?}
    B -- Yes --> C[Fetch Native Captions]
    B -- No --> D[Groq Whisper Cloud API\n32kbps Mono 180s Chunks]
    D -- Fallback --> E[Local faster-whisper GPU/CPU]
    
    C --> F[Indic Script Romanization & Manglish Normalization]
    D --> F
    E --> F
    
    F --> G[OCR Banner Detection & Face Recognition Speaker ID]
    G --> H[Ollama / Groq LLM Translation Engine]
    H --> I[Dual-Language Insights Engine\nEnglish & Malayalam Summaries]
    
    I --> J[ChromaDB Vector Store\nSentenceTransformers Embeddings]
    J --> K[Interactive Web UI\nhttp://localhost:8001]
```

### Key Pipeline Stages

| Stage | Module | Description |
| :--- | :--- | :--- |
| **Stage 1: Speech-to-Text** | `transcribe_yt_audio.py` | Two-tier transcription system. Uses Groq Whisper Cloud (`whisper-large-v3-turbo`) with 180-second 32kbps mono chunking. Falls back to local `faster-whisper` (GPU/CPU) with an anti-hallucination script filter. |
| **Stage 2: Speaker ID** | `face_matching.py` / `ocr_overlay.py` | Multi-modal speaker identification using OpenCV facial recognition against landmark databases and OCR text extraction from broadcast lower-third banners. |
| **Stage 3: Translation** | `translate.py` | Translates Malayalam/Manglish transcripts to English using Groq LLMs or IndicTrans2 as fallback. |
| **Stage 4: AI Insights** | `insights.py` | Generates 6 structured intelligence outputs: English Summary, **Malayalam Summary (മലയാള സംഗ്രഹം)**, English News Article, **Malayalam News Article**, 5 Critical Questions, and 3 Recommendations. Includes automated transcript quality assessment. |
| **Stage 5: RAG Search** | `rag.py` | Embeds session transcripts into ChromaDB vector database using `all-MiniLM-L6-v2` for semantic Q&A. |
| **Stage 6: Web Interface** | `pipeline_server.py` & `index.html` | FastAPI backend serving an interactive dark-mode dashboard with dual-language tab controls (`All / English / മലയാളം`). |

---

## 🗄️ Database Architecture & Intern Onboarding Guide

This project utilizes two specialized database storage systems. **No complex SQL installation (like MySQL/PostgreSQL) is required**—everything is embedded, self-initializing, and pythonic!

### 1. Vector Database: ChromaDB (RAG Semantic Search)
- **Engine**: `chromadb` (Persistent Embedded Storage)
- **Module File**: `phase 1/rag.py`
- **Storage Directory**: `./chroma_db` (Auto-created; excluded from Git via `.gitignore`)
- **Collection Name**: `kerala_assembly_transcripts`
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors)

#### How ChromaDB Works in this Pipeline:
1. When a transcript is processed, `store_session()` splits text into 300-word overlapping chunks.
2. `SentenceTransformer` converts each text chunk into a 384-dimensional floating-point vector.
3. Chunks are stored with metadata tags (`session_id`, `speaker_name`, `timestamp`).
4. When a user asks a question in the RAG search bar, `ask_question()` embeds the query, finds the 3 nearest vector chunks via cosine distance, and feeds them into Llama 3.1 to return a grounded answer.

#### How to Setup, Reset, or Inspect ChromaDB:
- **Automatic Initialization**: Simply start `pipeline_server.py`. If `./chroma_db` does not exist, ChromaDB creates it automatically!
- **How to Reset / Wipe Database**:
  ```bash
  # 1. Stop the running server (Ctrl+C)
  # 2. Delete the local vector database folder:
  rm -rf chroma_db/
  # 3. Restart pipeline_server.py — a fresh clean collection is initialized instantly:
  python pipeline_server.py
  ```

---

### 2. Facial Landmark Database: `face_database.pkl` (Speaker Identification)
- **Engine**: `face_recognition` (dlib landmarks) + `pickle` serialization
- **Module Files**: `phase 1/face_matching.py` & `phase 1/download_mlas.py`
- **Storage File**: `face_database.pkl` (Binary pickle file)
- **Data Structure**: Dictionary mapping `{"Speaker Name": [128-dimensional face encoding vector]}`

#### How Speaker ID Works:
1. During video processing, frames are extracted periodically.
2. `face_matching.py` detects facial bounding boxes and computes 128-d facial encodings.
3. Encodings are compared using Euclidean distance against entries in `face_database.pkl`.
4. If distance < 0.6 threshold, the speaker identity is tagged. Concurrently, `ocr_overlay.py` scans lower-third television graphics for text confirmation.

#### How to Build / Update the Face Database:
```bash
# 1. Download official MLA images into an image folder:
python "phase 1/download_mlas.py"

# 2. Re-encode images into face_database.pkl:
python -c "
import sys
sys.path.insert(0, 'phase 1')
from face_matching import build_face_database
build_face_database('path/to/mla_images/', 'face_database.pkl')
"
```

---

## 📁 Repository Directory Structure

```
phase1/
├── phase 1/                            # Core Machine Learning & Pipeline Modules
│   ├── transcribe_yt_audio.py          # Primary Groq Whisper & local Whisper engine
│   ├── transcribe_audio.py            # Local audio array transcription helper
│   ├── get_transcript.py               # YouTube native caption extraction
│   ├── insights.py                     # Dual-language AI summary & report generator
│   ├── llm_client.py                   # Unified Groq API & Ollama LLM provider
│   ├── translate.py                    # Malayalam-to-English translation engine
│   ├── rag.py                          # ChromaDB vector store & Q&A RAG engine
│   ├── face_matching.py                # Facial recognition speaker detection
│   ├── ocr_overlay.py                  # Lower-third banner text OCR parser
│   ├── diarize.py                      # Speaker turn audio diarization
│   └── download_mlas.py                # MLA facial database scraper
├── pipeline_server.py                  # Main FastAPI Server (Port 8001)
├── dev_server.py                       # Lightweight Static Server (Port 8000)
├── index.html                          # Main Web Application Interface
├── index.js                            # Frontend Logic & Interactive Controls
├── index.css                           # UI Styling & Modern Aesthetics
├── requirements.txt                    # Python Dependencies Manifest
├── .env.example                        # Safe Environment Configuration Template
├── .gitignore                          # Protected Exclusions (Keys, Media, DBs)
└── README.md                           # System Documentation
```

---

## 🔒 Security & Secret Management

> [!IMPORTANT]  
> **API Keys and Environment Credentials are STRICTLY Protected.**  
> Never commit `.env` or sensitive `.pkl` binary files to remote Git repositories.

### Environment Setup

1. Copy `.env.example` to create your local `.env` file:
   ```bash
   cp .env.example .env
   ```
2. Insert your Groq API key into `.env`:
   ```ini
   GROQ_API_KEY=gsk_your_groq_api_key_here
   GROQ_MODEL=llama-3.1-8b-instant
   ```
3. Verification: `.gitignore` automatically prevents `.env`, audio/video downloads, and vector databases from being tracked by Git.

---

## 🚀 Local Installation & Quickstart

### 1. Prerequisites
- Python 3.10+
- FFmpeg installed and added to system `PATH`
- Git

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the Server
Start the main FastAPI pipeline server:
```bash
python pipeline_server.py
```

### 4. Access the Application
Open your browser and navigate to:
👉 **`http://localhost:8001`**

---

## ⚙️ Advanced Engine Features & Optimizations

### 🛡️ Universal Script Hallucination Filter
Whisper models frequently hallucinate non-target scripts (Tibetan, Georgian, Khmer, Bengali, Arabic, Cyrillic) when processing noisy or silent audio. `transcribe_yt_audio.py` implements `_is_hallucination()` which filters:
- Non-Latin/non-Indic Unicode character ranges
- Character-level low-entropy looping patterns (`"Alalalanalala..."`)
- Single-consonant repetition runs (`"ccccc" > 4`)
- Word-level repetition loops (>55% repeated terms)
- Groq Whisper prompt echoing artifacts

### ⏱️ Full-Coverage 180s Mono Chunking
Audio files longer than 3 minutes are automatically re-encoded to 32kbps mono 16kHz MP3 chunks (`segment_time=180s`). Each 3-minute chunk is processed independently by Groq Whisper, guaranteeing 100% audio coverage without missing quiet or procedural speech.

### 🌐 Dual-Language UI Controls
The frontend (`index.js`) includes a live language toggle for summaries and news articles:
- **`🌐 All / എല്ലാം`**: Displays English and Malayalam side-by-side.
- **`🇬🇧 English`**: Renders English synthesis.
- **`🇮🇳 മലയാളം`**: Renders native Malayalam script synthesis.

---

## 📡 API Endpoint Reference

| Endpoint | Method | Request Body | Description |
| :--- | :--- | :--- | :--- |
| `/api/process` | `POST` | `{"url": "<youtube_url>"}` | Initiates full asynchronous 5-step pipeline job. Returns `job_id`. |
| `/api/status/{job_id}` | `GET` | None | Polling endpoint for real-time step progress and final results. |
| `/api/ask` | `POST` | `{"question": "..."}` | RAG query endpoint over ChromaDB indexed session transcripts. |
| `/api/sessions` | `GET` | None | Lists all indexed vector sessions available for Q&A. |

---

## 📜 License
Internal & Academic Research Project — All rights reserved.
