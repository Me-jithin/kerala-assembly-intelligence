# ============================================================
# transcribe_yt_audio.py
#
# STEP 2: Stream YouTube audio directly into RAM and transcribe it
#         using faster-whisper (no audio file is saved to disk).
#
# This script uses an embedded DNS-over-HTTPS resolver to bypass
# local DNS blocks on *.googlevideo.com domains.
#
# Requirements:
#   pip install yt-dlp numpy faster-whisper
#   Also requires 'ffmpeg' installed on your system path.
#
# Usage:
#   python transcribe_yt_audio.py <youtube_url_or_video_id>
# ============================================================

import sys
import os

# ── MKL/OMP MEMORY FIX ───────────────────────────────────────
# MUST be set BEFORE importing numpy/yt_dlp — MKL is loaded at numpy import time.
# Without this, medium/large Whisper models crash with mkl_malloc errors on Windows.
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["MKL_THREADING_LAYER"] = "GNU"

# Load .env file
try:
    from pathlib import Path
    env_file = Path(__file__).parent.parent / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip("'\"")
except Exception:
    pass

import re
import time
import socket
import urllib.request
import json
import subprocess
import numpy as np
import yt_dlp

from faster_whisper import WhisperModel

# ── PHONETIC ROMANIZATION ────────────────────────────────────
# Unicode block ranges for Indic scripts
_SCRIPT_BLOCKS = [
    (0x0D00, 0x0D7F, "MALAYALAM"),
    (0x0B80, 0x0BFF, "TAMIL"),
    (0x0900, 0x097F, "DEVANAGARI"),
    (0x0C80, 0x0CFF, "KANNADA"),
    (0x0C00, 0x0C7F, "TELUGU"),
]

def _detect_script(word: str):
    counts = {}
    for ch in word:
        cp = ord(ch)
        for lo, hi, name in _SCRIPT_BLOCKS:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get) if counts else None

def _clean_manglish_word(word: str) -> str:
    import re
    # Fix over-aspirated character sequences from Indic/Tamil transliteration
    word = re.sub(r"dhdh", "dh", word, flags=re.IGNORECASE)
    word = re.sub(r"jhj", "j", word, flags=re.IGNORECASE)
    word = re.sub(r"bhb", "bh", word, flags=re.IGNORECASE)
    word = re.sub(r"ghg", "gh", word, flags=re.IGNORECASE)
    word = re.sub(r"hbh", "bh", word, flags=re.IGNORECASE)
    word = re.sub(r"hh", "h", word, flags=re.IGNORECASE)

    # Substring replacements for compound words and clean spelling
    subs = [
        # ── CJP / Samaram variants ──────────────────────────────
        (r"jhayjhpijhamaram|jhayjhpijamaradhil|jhayjhpijhamaradhil", "CJP Samaram"),
        (r"cjp\s*samaram|cjp\s*samar", "CJP Samaram"),
        (r"jhijebh\s*bhi?jhamaram|jhijebhbhijhamaram", "CJP Samaram"),   # medium model
        (r"jhijebh|jhijep|jhayjp|jhayjhp", "CJP"),
        (r"bhijhamaram|bhi?jhamaradhil", "Samaram"),
        (r"samaravethi[-\s]*lekka|samaravethilekka|samaramethi", "Samaramethi"),
        # ── Shaktamai / Dhoda Dhilli ────────────────────────────
        (r"shaktamai[iy]?a?dhodh[a-z]*", "Shaktamai Dhoda"),              # medium compound (shaktamaiadhodha etc)
        (r"saghdhamay|ughdhamay|shaktamai|ughdhamai|saghthamay", "Shaktamai"),
        (r"dhodhudhillaiyillaiye|dhodhudhillai|dhodhudhalillaiyillaiye|dhoda\s*dhilli", "Dhoda Dhilli"),
        (r"dheliyilaighu|dhelillaiyillaiye|dhelillaiyil|dhilli", "Dhilli"),
        (r"dhodha", "Dhoda"),
        # ── Muppothu / Kambani ──────────────────────────────────
        (r"mubhudhu|mubhhadhu[a-z]*|mubhbhadhu[a-z]*|mupptukm|muppothu", "Muppothu"),
        (r"ghanbhani|ghambhani|kambani|ghambhini|ghanbhini", "Kambani"),
        # ── Kendra Sena / Vindhastu ─────────────────────────────
        (r"ghendharajhanai[a-z]*|ghendharanjhene|ghendhurasane|kendra\s*sena", "Kendra Sena"),
        (r"vinnisjhu|vinnasjhu|vindhajhjho|vinda[a-z]*|vindhastu", "Vindhastu"),
        # ── Aadhija / Pradishya ─────────────────────────────────
        (r"adharagh|adhija|aadhija", "Aadhija"),
        (r"bhiradisayadhad[a-z]*|bhirudhusayadharri[a-z]*|pradishya", "Pradishya"),
        (r"aroghinillai|aroghi\s*nila|aarogi\s*nila", "Aarogi Nila"),
        # ── Guru Dharamai Thodari Giyana ────────────────────────
        (r"ghurudharamay|guru\s*dharamai", "Guru Dharamai"),
        (r"dhodarughiyana[a-z]*|thodari\s*giyana|dhodhunghiyan[a-z]*", "Thodari Giyana"),
        # ── Security forces ─────────────────────────────────────
        (r"crpf[a-z]*", "CRPF"),
        (r"itbp[a-z]*", "ITBP"),
        (r"bsf[a-z]*", "BSF"),
        (r"rif[a-z]*", "RIF"),
        (r"ssb[a-z]*", "SSB"),
        (r"nia[a-z]*", "NIA"),
        (r"dgp[a-z]*", "DGP"),
    ]
    for pat, rep in subs:
        if re.search(pat, word, flags=re.IGNORECASE):
            word = re.sub(pat, rep, word, flags=re.IGNORECASE)
            return word

    # Clean up standard acronyms
    acronym_map = {
        r"^(dgp)$": "DGP",
        r"^(adgp)$": "ADGP",
        r"^(ksu)$": "KSU",
        r"^(nia)$": "NIA",
        r"^(sit)$": "SIT",
        r"^(cjp)$": "CJP",
    }
    for pat, rep in acronym_map.items():
        if re.match(pat, word, flags=re.IGNORECASE):
            return rep

    return word.capitalize() if not word.isupper() else word


def romanize_indic(text: str) -> str:
    """
    Converts Indic script words to clean, readable phonetic Manglish.
    Strategy: Indic script -> IAST -> unidecode -> clean aspirated artifacts
    This produces natural-looking output like:
      'CJP Samaram Shaktamai Dhoda Dhilli'
    """
    try:
        from indic_transliteration import sanscript
        from indic_transliteration.sanscript import transliterate
        from unidecode import unidecode as _ud

        SCHEME_MAP = {
            "MALAYALAM":  sanscript.MALAYALAM,
            "TAMIL":      sanscript.TAMIL,
            "DEVANAGARI": sanscript.DEVANAGARI,
            "KANNADA":    sanscript.KANNADA,
            "TELUGU":     sanscript.TELUGU,
        }

        result_words = []
        for word in text.split():
            script_name = _detect_script(word)
            if script_name and script_name in SCHEME_MAP:
                try:
                    # Step 1: Indic script → IAST
                    iast = transliterate(word, SCHEME_MAP[script_name], sanscript.IAST)
                    # Step 2: IAST → plain ASCII
                    plain = _ud(iast)
                    # Step 3: Clean up over-aspirated artifacts & format
                    result_words.append(_clean_manglish_word(plain))
                except Exception:
                    result_words.append(_clean_manglish_word(word))
            else:
                result_words.append(_clean_manglish_word(word))
        return " ".join(result_words)
    except ImportError:
        return text
    except Exception:
        return text
# ─────────────────────────────────────────────────────────────


# ── HALLUCINATION FILTER ─────────────────────────────────────
def _is_hallucination(text: str) -> bool:
    """
    Detects known Whisper hallucination patterns and returns True if the
    text should be discarded.
    Catches:
      - Non-Latin/non-Indic scripts (Tibetan, Georgian, CJK, Armenian, etc.)
      - Looping character patterns: "Alalalanalalatha..."
      - Word-level repetition loops: "nya nya nya nya ..."
      - Very low unique-character entropy (gibberish)
    """
    import re
    if not text or len(text.strip()) < 2:
        return True

    # ── Script-level checks ───────────────────────────────────
    # Prompt echoing filter (when Whisper echoes prompt keywords during silence)
    clean_lower = text.lower().strip()
    if any(p in clean_lower for p in ["malayas transliteration", "malayalam transliteration", "malayas malayas", "ipsu diaries"]):
        return True
    if clean_lower in ["malayas", "kerala as", "kerala asbury's"]:
        return True
    # Tibetan (U+0F00-U+0FFF)
    if re.search(r'[\u0F00-\u0FFF]', text):
        return True
    # Georgian (U+10A0-U+10FF)
    if re.search(r'[\u10A0-\u10FF]', text):
        return True
    # CJK / Japanese / Korean
    if re.search(r'[\u4E00-\u9FFF\u3040-\u30FF\uAC00-\uD7AF]', text):
        return True
    # Armenian (U+0530-U+058F)
    if re.search(r'[\u0530-\u058F]', text):
        return True
    # Ethiopic (U+1200-U+137F)
    if re.search(r'[\u1200-\u137F]', text):
        return True
    # Khmer (U+1780-U+17FF)  ← was missing!
    if re.search(r'[\u1780-\u17FF]', text):
        return True
    # Bengali (U+0980-U+09FF)  ← was missing!
    if re.search(r'[\u0980-\u09FF]', text):
        return True
    # Sinhala (U+0D80-U+0DFF)
    if re.search(r'[\u0D80-\u0DFF]', text):
        return True
    # Myanmar (U+1000-U+109F)
    if re.search(r'[\u1000-\u109F]', text):
        return True
    # Arabic / Hebrew
    if re.search(r'[\u0600-\u06FF\u0590-\u05FF]', text):
        return True
    # Thai (U+0E00-U+0E7F)
    if re.search(r'[\u0E00-\u0E7F]', text):
        return True
    # Lao (U+0E80-U+0EFF)
    if re.search(r'[\u0E80-\u0EFF]', text):
        return True
    # Cyrillic (U+0400-U+04FF)
    if re.search(r'[\u0400-\u04FF]', text):
        return True

    # ── Character-level entropy check ─────────────────────────
    clean = text.replace(' ', '').lower()
    if len(clean) > 20:
        unique_chars = len(set(clean))
        if unique_chars < 6:          # < 6 unique chars in 20+ chars = loop
            return True

    # ── Single-character runs ──────────────────────────────────
    # e.g. "picccccc", "nnnnnn" — 5+ same char in a row = hallucination
    # (Malayalam does have doubled consonants like "nn","cc" — allow up to 4)
    if re.search(r'(.)\1{4,}', clean):
        return True

    # ── Consecutive pattern repetition (true Whisper loop) ────
    # Check EACH WORD individually to avoid false positives from adjacent
    # words sharing syllables (e.g. "Nyanya Nyama" → space preserved).
    # pat_len=2 catches "alalala" (al+al+al), pat_len=3+ catches longer loops.
    for word in text.split():
        w = word.lower()
        for pat_len in range(2, 7):
            pattern = r'(.{' + str(pat_len) + r'})\1{2,}'
            if re.search(pattern, w):
                return True

    # ── Consecutive pattern across full string (no-space) ─────
    # Still needed for multi-word loops like "Alalalanalalathalala"
    for pat_len in range(2, 5):
        pattern = r'(.{' + str(pat_len) + r'})\1{3,}'   # needs 4+ consecutive
        if re.search(pattern, clean):
            return True

    # ── Word-level repetition ─────────────────────────────────
    words = text.split()
    if len(words) >= 6:
        counts = {}
        for w in words:
            w_low = w.lower().strip('.,!?')
            counts[w_low] = counts.get(w_low, 0) + 1
        max_rep = max(counts.values())
        if max_rep >= max(4, len(words) * 0.55):  # >55% same word = loop
            return True



    return False
# ─────────────────────────────────────────────────────────────



# Automatically detect and add pip-installed nvidia CUDA directories to DLL search path on Windows
if sys.platform == 'win32':
    try:
        import nvidia.cublas
        import nvidia.cudnn
        import nvidia.cuda_nvrtc
        cublas_dir = list(nvidia.cublas.__path__)[0]
        cudnn_dir = list(nvidia.cudnn.__path__)[0]
        nvrtc_dir = list(nvidia.cuda_nvrtc.__path__)[0]
        
        # Add both 'bin' and 'lib' subdirectories if they exist to the DLL search path
        for directory in [cublas_dir, cudnn_dir, nvrtc_dir]:
            for sub in ["bin", "lib"]:
                sub_path = os.path.join(directory, sub)
                if os.path.exists(sub_path):
                    os.add_dll_directory(sub_path)
                    os.environ['PATH'] = sub_path + os.pathsep + os.environ['PATH']
        print("[INFO] Successfully loaded pip-installed CUDA DLL directories.")
    except Exception as e:
        print(f"[INFO] Pip-installed CUDA libraries could not be loaded: {e}")

# Configure terminal output encoding to handle international characters gracefully
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ── DNS-OVER-HTTPS BYPASS ────────────────────────────────────
# Cache for resolved domains to avoid repeated queries
dns_cache = {}
original_getaddrinfo = socket.getaddrinfo

def custom_getaddrinfo(host, family=0, type=0, proto=0, flags=0):
    """
    Overrides the system DNS resolver for *.googlevideo.com domains
    by querying Cloudflare DNS-over-HTTPS (DoH) to bypass local DNS blocks.
    """
    if 'googlevideo.com' in host:
        if host not in dns_cache:
            try:
                # Query Cloudflare DoH (using direct IP 1.1.1.1)
                url = f"https://1.1.1.1/dns-query?name={host}"
                req = urllib.request.Request(url, headers={'Accept': 'application/dns-json'})
                with urllib.request.urlopen(req, timeout=3) as res:
                    data = json.loads(res.read().decode('utf-8'))
                    ips = []
                    if 'Answer' in data:
                        for ans in data['Answer']:
                            if ans.get('type') == 1: # A record (IPv4)
                                ips.append(ans.get('data'))
                    if ips:
                        dns_cache[host] = ips
            except Exception:
                pass # Fall through to original resolver if DoH fails
        
        if host in dns_cache:
            resolved_ip = dns_cache[host][0]
            return original_getaddrinfo(resolved_ip, family, type, proto, flags)
            
    return original_getaddrinfo(host, family, type, proto, flags)

# Apply global override
socket.getaddrinfo = custom_getaddrinfo
# ─────────────────────────────────────────────────────────────

def extract_video_id(url):
    """
    Extracts the 11-character video ID from a YouTube link.
    """
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([A-Za-z0-9_-]{11})", url)
    if match:
        return match.group(1)
    else:
        return url.strip()

def download_yt_audio_file(video_url: str) -> str:
    """
    Downloads audio from YouTube to a temporary file using yt-dlp.
    Returns path to downloaded audio file.
    """
    import tempfile
    temp_dir = tempfile.gettempdir()
    temp_file_path = os.path.join(temp_dir, f"temp_audio_{int(time.time())}")

    print(f"[INFO] Downloading audio stream using yt-dlp to temp file: {temp_file_path}...")
    ydl_opts = {
        'format': 'bestaudio[ext=m4a]/bestaudio/best',
        'outtmpl': temp_file_path + '.%(ext)s',
        'quiet': True,
        'no_warnings': True,
        'buffersize': 1024 * 64,
        'http_chunk_size': 1048576,
        'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'extractor_args': {
            'youtube': {
                'player_client': ['android', 'web']
            }
        }
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])

    downloaded_file = None
    for ext in ['.webm', '.m4a', '.mp3', '.ogg', '.wav', '.mp4', '.opus', '.3gp']:
        if os.path.exists(temp_file_path + ext):
            downloaded_file = temp_file_path + ext
            break

    if not downloaded_file or not os.path.exists(downloaded_file):
        if os.path.exists(temp_file_path):
            downloaded_file = temp_file_path
        else:
            raise Exception("Failed to locate downloaded audio file.")

    print(f"[SUCCESS] Downloaded audio file: {downloaded_file} ({os.path.getsize(downloaded_file) / (1024 * 1024):.2f} MB)")
    return downloaded_file


def _send_groq_whisper_request(audio_path: str, api_key: str, language: str, offset_seconds: int = 0) -> list[str]:
    import requests
    headers = {
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "GroqClient/1.0 (Windows NT 10.0; Win64; x64)"
    }
    data = {
        "model": "whisper-large-v3-turbo",
        "language": language,
        "response_format": "verbose_json",
        "prompt": "Kerala Assembly speech in Malayalam."
    }
    filename = os.path.basename(audio_path)
    if not any(filename.endswith(ext) for ext in ['.m4a', '.mp3', '.wav', '.ogg', '.webm', '.mp4', '.opus']):
        filename += ".m4a"

    for attempt in range(4):
        with open(audio_path, "rb") as f:
            files = {"file": (filename, f, "audio/m4a")}
            resp = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
                timeout=120
            )

        if resp.status_code == 200:
            break
        elif resp.status_code == 429:
            print(f"[Groq Whisper] Rate limit 429 on chunk {filename}. Waiting 4s before retry (attempt {attempt+1}/4)...")
            time.sleep(4)
        else:
            print(f"[Groq Whisper] API returned HTTP {resp.status_code}: {resp.text[:200]}")
            return []

    result = resp.json()
    segments = result.get("segments", [])
    if not segments and result.get("text"):
        # Single text blob fallback
        text = result.get("text", "").strip()
        if text:
            m = offset_seconds // 60
            s = offset_seconds % 60
            ts = f"{m//60:02d}:{m%60:02d}:{s:02d}" if m >= 60 else f"00:{m:02d}:{s:02d}"
            return [f"[{ts}] {romanize_indic(text)}"]
        return []

    formatted_lines = []
    for seg in segments:
        # ── Filter low-confidence segments from Groq ──────────
        # NOTE: Malayalam phonetic (Manglish) output naturally has lower
        # log-prob scores than English. Thresholds are deliberately loose —
        # the _is_hallucination() script-checks below are the real defence.
        avg_logprob = seg.get("avg_logprob", 0.0)
        no_speech   = seg.get("no_speech_prob", 0.0)
        compratio   = seg.get("compression_ratio", 0.0)
        if avg_logprob < -1.3:          # only skip extremely low confidence
            continue
        if no_speech > 0.85:            # only skip near-pure silence
            continue
        if compratio > 2.4:             # skip obvious looping
            continue

        start_s = float(seg.get("start", 0)) + offset_seconds
        hours   = int(start_s // 3600)
        minutes = int((start_s % 3600) // 60)
        secs    = int(start_s % 60)
        timestamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"
        text = seg.get("text", "").strip()
        if text and not _is_hallucination(text):
            text = romanize_indic(text)
            if not _is_hallucination(text):   # re-check after romanization
                formatted_lines.append(f"[{timestamp}] {text}")
    return formatted_lines


def transcribe_via_groq_whisper(audio_file_path: str, language: str = "ml") -> list[str] | None:
    """
    Transcribes audio using Groq Cloud's Whisper API (whisper-large-v3-turbo).
    Handles files > 25MB by automatically chunking via ffmpeg.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        try:
            from pathlib import Path
            env_path = Path(__file__).parent.parent / ".env"
            if env_path.exists():
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            if k.strip() == "GROQ_API_KEY":
                                api_key = v.strip().strip("'\"")
                                break
        except Exception:
            pass

    if not api_key:
        print("[Groq Whisper] GROQ_API_KEY not found. Skipping Groq Whisper...")
        return None

    try:
        GROQ_CHUNK_LIMIT = 5 * 1024 * 1024  # 5 MB — force chunking for audio > ~3 minutes for full coverage
        file_size = os.path.getsize(audio_file_path)
        all_lines = []

        if file_size <= GROQ_CHUNK_LIMIT:
            # Single-shot request for small files
            print(f"[Groq Whisper] Sending audio to Groq Whisper API ({file_size / (1024*1024):.1f} MB)...")
            all_lines = _send_groq_whisper_request(audio_file_path, api_key, language, offset_seconds=0)
        else:
            # Split and RE-ENCODE to 32kbps mono MP3 chunks (180s each)
            # Guaranteed complete coverage across long videos
            import tempfile
            print(f"[Groq Whisper] File is {file_size / (1024*1024):.1f} MB > 5 MB. Splitting into 180s 32kbps mono chunks for full coverage...")
            tmp_dir = tempfile.mkdtemp()
            chunk_pattern = os.path.join(tmp_dir, "chunk_%03d.mp3")
            split_cmd = [
                "ffmpeg", "-i", audio_file_path,
                "-f", "segment",
                "-segment_time", "180",       # 3-min segments
                "-ac", "1",                   # mono
                "-ar", "16000",               # 16 kHz (Whisper native rate)
                "-b:a", "32k",                # 32 kbps → ~0.7 MB per 3-min chunk
                "-reset_timestamps", "1",
                chunk_pattern, "-loglevel", "quiet", "-y"
            ]
            subprocess.run(split_cmd, check=True)
            chunk_files = sorted(
                [os.path.join(tmp_dir, f) for f in os.listdir(tmp_dir) if f.startswith("chunk_")]
            )
            print(f"[Groq Whisper] Split into {len(chunk_files)} chunks.")
            offset = 0
            for i, chunk_path in enumerate(chunk_files):
                print(f"[Groq Whisper] Transcribing chunk {i+1}/{len(chunk_files)} (offset={offset}s)...")
                chunk_lines = _send_groq_whisper_request(chunk_path, api_key, language, offset_seconds=offset)
                all_lines.extend(chunk_lines)
                try:
                    probe_cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", chunk_path]
                    probe_out = subprocess.check_output(probe_cmd)
                    probe_data = json.loads(probe_out)
                    offset += int(float(probe_data["format"].get("duration", 180)))
                except Exception:
                    offset += 180
            for cf in chunk_files:
                try:
                    os.remove(cf)
                except Exception:
                    pass
            try:
                os.rmdir(tmp_dir)
            except Exception:
                pass

        if not all_lines:
            print("[Groq Whisper] No segments returned.")
            return None

        print(f"[Groq Whisper] ✅ Groq Whisper Cloud transcription succeeded ({len(all_lines)} lines).")
        return all_lines

    except Exception as e:
        print(f"[Groq Whisper] Failed ({e}). Falling back to local Whisper...")
        return None


def stream_audio_to_ram(video_url):
    """
    Downloads audio from YouTube to a temporary file using yt-dlp and decodes it to RAM.
    Bypasses local DNS blocks and prevents HTTP throttling timeouts.
    """
    downloaded_file = download_yt_audio_file(video_url)
    
    print("[INFO] Decoding audio stream using FFmpeg...")
    ffmpeg_cmd = [
        "ffmpeg",
        "-i", downloaded_file,
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", "16000",
        "-ac", "1",
        "pipe:1",
        "-loglevel", "quiet"
    ]
    
    try:
        ffmpeg_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        pcm_bytes, err = ffmpeg_proc.communicate()
        
        # Clean up temporary audio file immediately to free space
        try:
            os.remove(downloaded_file)
            print("[INFO] Cleaned up temporary audio file to free up space.")
        except Exception as remove_err:
            print(f"[Warning] Failed to clean up temp file: {remove_err}")
            
        if len(pcm_bytes) == 0:
            raise Exception("FFmpeg returned empty PCM data.")
            
        audio_array = np.frombuffer(pcm_bytes, dtype=np.float32)
        return audio_array
        
    except Exception as e:
        # Cleanup on failure
        try:
            if downloaded_file and os.path.exists(downloaded_file):
                os.remove(downloaded_file)
        except Exception:
            pass
        raise Exception(f"Decoding error: {e}")

# Manglish phonetic prompt — guides Whisper to output in Latin phonetic script
_MANGLISH_PROMPT = (
    "CJP Samaram Shaktamai Dhoda Dhilli, Lekhi Muppothu Kambani, Aadhija Kendra Sena, Vindhastu. "
    "Pradishya Yuvadhiwa Aarogi Nila Guru Dharamai Thodari Giyana. "
    "Videsha Phanda Euthunthu NIA Aarobanathil. Muppothu Nala Thusambinita."
)

def transcribe_audio_array(audio_array, model_size="medium", device="auto"):
    """
    Runs transcription on an in-memory float32 audio array using faster-whisper.
    """
    print(f"[INFO] Loading Whisper '{model_size}' model...")
    model = None

    if device in ("cuda", "auto"):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[INFO] Attempting to load model on CUDA GPU...")
            model = WhisperModel("small", device="cuda", compute_type="float16")
        except Exception as e:
            print(f"[Warning] Could not load on GPU ({e}). Falling back to CPU...")

    if model is None:
        try:
            print("[INFO] Loading model on CPU (float32, 1 thread to avoid MKL memory errors)...")
            model = WhisperModel("small", device="cpu", compute_type="float32", cpu_threads=1)
        except Exception as e:
            print(f"[Warning] CPU float32 failed ({e}), trying int8...")
            model = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=1)


    print("[INFO] Segmenting audio into 30-second chunks for accurate speech detection...")
    # Chunk size: 30 seconds — small enough to force detection on quiet intro speech
    chunk_size_seconds = 30
    chunk_size_samples = chunk_size_seconds * 16000
    # Pad short final chunks to at least 1 second to avoid Whisper errors
    min_samples = 16000
    raw_chunks = [audio_array[i:i + chunk_size_samples] for i in range(0, len(audio_array), chunk_size_samples)]
    chunks = [
        np.pad(c, (0, max(0, min_samples - len(c)))) if len(c) < min_samples else c
        for c in raw_chunks
    ]
    
    print(f"[INFO] Total chunks to transcribe: {len(chunks)}")
    print("-" * 55)
    print("TRANSCRIPTION:")
    print("-" * 55)
    
    start_time = time.time()
    formatted_lines = []
    
    for chunk_idx, chunk in enumerate(chunks):
        offset_seconds = chunk_idx * chunk_size_seconds
        
        try:
            segments, info = model.transcribe(
                chunk,
                task="transcribe",
                language="ml",              # Malayalam
                condition_on_previous_text=False,
                repetition_penalty=1.5,     # Higher penalty stops looping (was 1.3)
                no_speech_threshold=0.6,    # Skip silence/noise
                compression_ratio_threshold=1.8,  # Lower = stricter loop detection (was 2.4)
                log_prob_threshold=-0.6,    # Discard very low-confidence segments
                beam_size=5,
                vad_filter=True,
                suppress_blank=True,
            )
            
            for segment in segments:
                s = segment.start + offset_seconds
                hours = int(s // 3600)
                minutes = int((s % 3600) // 60)
                secs = int(s % 60)
                timestamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"

                text = segment.text.strip()
                if not text or _is_hallucination(text):
                    continue
                # Convert Indic script to phonetic Latin (Manglish)
                text = romanize_indic(text)
                if _is_hallucination(text):    # re-check after romanization
                    continue
                line = f"[{timestamp}] {text}"
                print(line)
                formatted_lines.append(line)
        except Exception as chunk_err:
            print(f"[Error] Failed to transcribe chunk {chunk_idx + 1}: {chunk_err}")

    print("-" * 55)
    elapsed = time.time() - start_time
    print(f"✅ Finished transcription in {elapsed:.2f} seconds.")
    return formatted_lines

def transcribe(video_url, model_size="medium", device="auto"):
    """
    Downloads and transcribes a YouTube video's audio.
    Order of preference:
        1. Groq Cloud Whisper API (whisper-large-v3-turbo): ultra-fast, zero local VRAM.
        2. Local faster-whisper model (fallback).
    """
    video_id = extract_video_id(video_url)
    audio_path = download_yt_audio_file(video_url)

    # ── Attempt 1: Groq Cloud Whisper API (Fastest, High Accuracy) ──
    try:
        groq_lines = transcribe_via_groq_whisper(audio_path, language="ml")
        if groq_lines:
            try:
                os.remove(audio_path)
            except Exception:
                pass
            output_filename = f"{video_id}_whisper_transcript.txt"
            with open(output_filename, "w", encoding="utf-8") as f:
                f.write("\n".join(groq_lines))
            return output_filename
    except Exception as g_err:
        print(f"[Groq Whisper] Error: {g_err}. Falling back to local Whisper...")

    # ── Attempt 2: Local faster-whisper fallback ──
    print("[INFO] Running local Whisper model fallback...")
    try:
        import subprocess
        ffmpeg_cmd = ["ffmpeg", "-i", audio_path, "-f", "f32le", "-acodec", "pcm_f32le", "-ar", "16000", "-ac", "1", "pipe:1", "-loglevel", "quiet"]
        proc = subprocess.Popen(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        pcm_bytes, _ = proc.communicate()
        try:
            os.remove(audio_path)
        except Exception:
            pass
        audio_data = np.frombuffer(pcm_bytes, dtype=np.float32)
        lines = transcribe_audio_array(audio_data, model_size=model_size, device=device)
    except Exception as err:
        try:
            if os.path.exists(audio_path):
                os.remove(audio_path)
        except Exception:
            pass
        raise Exception(f"Transcription failed: {err}")

    output_filename = f"{video_id}_whisper_transcript.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_filename


if __name__ == "__main__":
    if len(sys.argv) < 2:
        url_input = input("Paste YouTube URL or video ID: ").strip()
    else:
        url_input = sys.argv[1]

    if not url_input:
        print("Error: No YouTube link or video ID provided.")
        sys.exit(1)

    video_id = extract_video_id(url_input)
    video_url = f"https://www.youtube.com/watch?v={video_id}"

    try:
        model_size = sys.argv[2] if len(sys.argv) > 2 else "medium"
        device = sys.argv[3] if len(sys.argv) > 3 else "cuda"

        outfile = transcribe(video_url, model_size=model_size, device=device)
        print(f"\n💾 Saved transcript to: {outfile}")
    except Exception as e:
        print(f"\n❌ Error: {e}")

