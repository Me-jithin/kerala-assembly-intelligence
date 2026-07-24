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
