# ============================================================
# stream_detection.py
#
# Downloads a lightweight 144p/240p video format (20-30MB) of a YouTube URL,
# extracts frames at specific timestamps locally, runs OCR & Face Recognition,
# and immediately cleans up the file to free up space.
# ============================================================

import sys
import os
import time
import pickle
import re
import socket
import urllib.request
import urllib.parse
import json

# ─────────────────────────────────────────────────────────────
# DNS-over-HTTPS (DoH) Bypass for *.googlevideo.com
# ─────────────────────────────────────────────────────────────
original_getaddrinfo = socket.getaddrinfo
dns_cache = {}

def custom_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if "googlevideo.com" in host or "youtube.com" in host or "youtu.be" in host:
        if host not in dns_cache:
            try:
                # Query Cloudflare DoH
                doh_url = f"https://1.1.1.1/dns-query?name={urllib.parse.quote(host)}&type=A"
                req = urllib.request.Request(
                    doh_url, 
                    headers={"accept": "application/dns-json", "User-Agent": "Mozilla/5.0"}
                )
                # Bypassing local SSL verification for DoH IP
                import ssl
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                
                with urllib.request.urlopen(req, context=ctx, timeout=5) as response:
                    data = json.loads(response.read().decode('utf-8'))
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
            return original_getaddrinfo(resolved_ip, port, family, type, proto, flags)
            
    return original_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = custom_getaddrinfo
# ─────────────────────────────────────────────────────────────

try:
    import cv2
except ImportError:
    print("\n❌ Error: opencv-python (cv2) is not installed.")
    sys.exit(1)

try:
    import easyocr
except ImportError:
    print("\n❌ Error: easyocr is not installed.")
    sys.exit(1)

try:
    import face_recognition
except ImportError:
    print("\n❌ Error: face_recognition is not installed.")
    sys.exit(1)

try:
    import yt_dlp
except ImportError:
    print("\n❌ Error: yt_dlp is not installed.")
    sys.exit(1)

# Configure terminal output encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def download_worst_video(video_url, output_path="temp_video.mp4"):
    """
    Downloads the lowest resolution video stream (worstvideo) to a local temp file.
    """
    print(f"[INFO] Downloading 360p video format using python-yt_dlp...")
    ydl_opts = {
        'format': '18/worstvideo[height>=360]/worst',
        'outtmpl': output_path,
        'quiet': True,
        'source_address': '0.0.0.0', # Bypass connection issues
    }
    start = time.time()
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([video_url])
    print(f"[SUCCESS] Downloaded video in {time.time() - start:.2f} seconds.")
    return output_path

def run_face_match(frame, db_path=None, threshold=0.6):
    """
    Runs face matching on a frame image array.
    Searches multiple default locations for face_database.pkl.
    """
    # Search order: explicit path → phase2 → same dir as this script
    if db_path is None or not os.path.exists(db_path):
        candidates = [
            r"C:\Users\JITHIIN\phase2\face_database.pkl",
            os.path.join(os.path.dirname(__file__), "face_database.pkl"),
            "face_database.pkl",
        ]
        db_path = next((p for p in candidates if os.path.exists(p)), None)

    if not db_path:
        print("[Warning] face_database.pkl not found in any known location. Skipping face recognition.")
        print("          Run download_mlas.py first to build the face database.")
        return None
        
    with open(db_path, "rb") as f:
        face_database = pickle.load(f)
        
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    encodings = face_recognition.face_encodings(frame_rgb)
    if not encodings:
        print("  -> Face Recognition: No faces detected in frame.")
        return None
        
    unknown_encoding = encodings[0]
    distances = {
        name: face_recognition.face_distance([enc], unknown_encoding)[0]
        for name, enc in face_database.items()
    }
    
    best_match = min(distances, key=distances.get)
    if distances[best_match] <= threshold:
        return f"{best_match} (distance: {distances[best_match]:.3f})"
    else:
        print(f"  -> Face Recognition: Best match '{best_match}' exceeded threshold (distance: {distances[best_match]:.3f} > {threshold})")
        return None

_reader_cache = None

def run_ocr(frame):
    """
    Runs lower-third OCR text extraction on a frame image array.
    Supports both English and Malayalam (falls back to English if Malayalam OCR is not cached).
    """
    global _reader_cache
    if _reader_cache is None:
        try:
            print("[INFO] Initializing EasyOCR Reader with English + Malayalam...")
            _reader_cache = easyocr.Reader(['en', 'ml'])
        except Exception as e:
            print(f"[INFO] Malayalam EasyOCR not available ({e}). Falling back to English OCR only...")
            try:
                _reader_cache = easyocr.Reader(['en'])
            except Exception as e2:
                print(f"[Error] Failed to initialize English OCR: {e2}")
                return None

    h, w, _ = frame.shape
    lower_third = frame[int(h * 0.8):h, 0:w]
    try:
        result = _reader_cache.readtext(lower_third)
    except Exception as e:
        print(f"[Error] OCR readtext failed: {e}")
        return None
    if not result:
        return None
    # Return the text with highest confidence score
    best = max(result, key=lambda x: x[2])
    return best[1] if best[2] > 0.3 else None  # threshold: 30% confidence

def process_youtube_timestamps(video_url, timestamps):
    temp_vid = "temp_video.mp4"
    try:
        # 1. Download worstvideo
        download_worst_video(video_url, temp_vid)
        
        # 2. Extract and process each timestamp
        cap = cv2.VideoCapture(temp_vid)
        
        for ts in timestamps:
            print("\n" + "=" * 60)
            print(f"PROCESSING TIMESTAMP AT {ts}s:")
            print("=" * 60)
            
            # Seek to timestamp
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000)
            ret, frame = cap.read()
            if not ret:
                print(f"[Error] Could not read frame at {ts}s.")
                continue
                
            # Run Face Match
            print("[INFO] Running face recognition on frame...")
            face_result = run_face_match(frame)
            
            # Run OCR
            print("[INFO] Running lower-third OCR...")
            ocr_result = run_ocr(frame)
            
            print("-" * 60)
            print(f"🎯 Face Match: {face_result if face_result else 'No matched face'}")
            print(f"📝 OCR Overlay: {ocr_result if ocr_result else 'No text overlay detected'}")
            print("-" * 60)
            
        cap.release()
        
    except Exception as e:
        print(f"\n❌ Error during detection: {e}")
    finally:
        # Clean up temporary video file immediately to free up space
        if os.path.exists(temp_vid):
            os.remove(temp_vid)
            print("[INFO] Cleaned up temporary video file.")

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python stream_detection.py <youtube_url> <timestamp_1> <timestamp_2> ...")
        sys.exit(1)
        
    url = sys.argv[1]
    secs = [float(x) for x in sys.argv[2:]]
    process_youtube_timestamps(url, secs)
