# ============================================================
# detect_without_download.py
#
# Streams individual frames from YouTube without downloading the video,
# running OCR and Face Recognition directly on target timestamps.
# ============================================================

import sys
import os
import subprocess
import time
import pickle
import ssl
import urllib.request
import urllib.parse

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

# Configure terminal output encoding
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def get_youtube_stream_url(video_url):
    """
    Retrieves the direct worstvideo stream URL from YouTube using yt-dlp.
    This gives us a lightweight stream to read single frames from.
    """
    print("[INFO] Fetching direct stream URL using yt-dlp...")
    cmd = ["yt-dlp", "-g", "-f", "worstvideo", video_url]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise Exception(f"yt-dlp failed: {res.stderr}")
    return res.stdout.strip().split("\n")[0]

def extract_stream_frame(stream_url, timestamp_seconds, output_path="temp_frame.jpg"):
    """
    Streams a single video frame at the specific timestamp using FFmpeg.
    """
    print(f"[INFO] Seeking and extracting frame at {timestamp_seconds}s...")
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-ss", str(timestamp_seconds),
        "-i", stream_url,
        "-vframes", "1",
        "-f", "image2",
        output_path
    ]
    # Suppress console logs
    res = subprocess.run(ffmpeg_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise Exception(f"FFmpeg frame extraction failed: {res.stderr.decode('utf-8', errors='ignore')}")
    return output_path

def run_face_match(frame_path, db_path="face_database.pkl", threshold=0.6):
    """
    Runs face matching on the extracted frame.
    """
    if not os.path.exists(db_path):
        print(f"[Warning] Face database '{db_path}' not found. Skipping face recognition.")
        return None
        
    with open(db_path, "rb") as f:
        face_database = pickle.load(f)
        
    frame = cv2.imread(frame_path)
    if frame is None:
        return None
        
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
        return f"{best_match} (confidence: {1.0 - distances[best_match]:.2%})"
    return None

def run_ocr(frame_path):
    """
    Runs lower-third OCR text extraction on the frame.
    """
    frame = cv2.imread(frame_path)
    if frame is None:
        return None
        
    h, w, _ = frame.shape
    lower_third = frame[int(h * 0.8):h, 0:w]
    
    # Initialize Reader on first run
    reader = easyocr.Reader(['en'])
    result = reader.readtext(lower_third)
    return result[0][1] if result else None

def process_youtube_timestamp(video_url, timestamp_seconds):
    print("=" * 60)
    print(f"STREAM PROCESSING AT {timestamp_seconds}s:")
    print("=" * 60)
    
    temp_img = "temp_frame.jpg"
    try:
        # 1. Stream single frame
        stream_url = get_youtube_stream_url(video_url)
        extract_stream_frame(stream_url, timestamp_seconds, temp_img)
        
        # 2. Match face against database
        print("[INFO] Running face recognition on frame...")
        face_result = run_face_match(temp_img)
        
        # 3. Read speaker name overlay
        print("[INFO] Running lower-third OCR...")
        ocr_result = run_ocr(temp_img)
        
        print("-" * 60)
        print(f"🎯 Face Match: {face_result if face_result else 'No matched face'}")
        print(f"📝 OCR Overlay: {ocr_result if ocr_result else 'No text overlay detected'}")
        print("-" * 60)
        
    except Exception as e:
        print(f"\n❌ Error during stream detection: {e}")
    finally:
        # Clean up temporary frame
        if os.path.exists(temp_img):
            os.remove(temp_img)

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python detect_without_download.py <youtube_url> <timestamp_seconds>")
        sys.exit(1)
        
    url = sys.argv[1]
    sec = float(sys.argv[2])
    process_youtube_timestamp(url, sec)
