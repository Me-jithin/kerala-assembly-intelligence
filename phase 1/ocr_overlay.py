# ============================================================
# ocr_overlay.py
#
# PHASE 2.2: OCR Speaker Name Overlay Extraction
# Reads text from the lower-third portion of video frames.
# ============================================================

import sys
import os
import time

try:
    import cv2
except ImportError:
    print("\n❌ Error: opencv-python (cv2) is not installed.")
    print("Please install it by running: pip install opencv-python\n")
    sys.exit(1)

try:
    import easyocr
except ImportError:
    print("\n❌ Error: easyocr is not installed.")
    print("Please install it by running: pip install easyocr\n")
    sys.exit(1)

# Initialize the EasyOCR Reader for English ('en')
# EasyOCR automatically downloads the lightweight PyTorch text detection (CRAFT) 
# and recognition (ResNet-LSTM) model files on the first run.
print("[INFO] Initializing EasyOCR English reader...")
reader = easyocr.Reader(['en'])

def ocr_speaker_name(video_path, timestamp):
    """
    Seeks to a specific timestamp in a video, crops the lower-third area (where speaker overlays appear), 
    runs OCR (Optical Character Recognition) to read the text overlay, and returns it.
    
    Parameters:
      - video_path (str): Path to the video file (.mp4, .mkv, etc.).
      - timestamp (float): Time position in seconds.
      
    Returns:
      - str: The detected text (speaker name/title), or None if no text found.
    """
    # Step 1: Open the video file stream using OpenCV VideoCapture
    cap = cv2.VideoCapture(video_path)
    
    # Step 2: Seek to the exact frame position.
    # CAP_PROP_POS_MSEC takes the position in milliseconds, so we multiply seconds by 1000.
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    
    # Step 3: Read the single frame at that timestamp
    # ret is a boolean (True if frame read succeeded), frame is a numpy image array (H x W x Channels)
    ret, frame = cap.read()
    cap.release() # Release video stream resource immediately
    
    if not ret:
        print(f"[Warning] Could not read frame at {timestamp}s.")
        return None
        
    # Step 4: Crop to the Lower-Third area of the frame.
    # On most news feeds and broadcasts, speaker names appear in the bottom 20% of the screen.
    h, w, _ = frame.shape
    lower_third = frame[int(h * 0.8):h, 0:w]
    
    # Step 5: Perform OCR using EasyOCR
    # reader.readtext accepts a numpy array/image and returns a list of results:
    # [([box coordinates], 'text', confidence_score), ...]
    result = reader.readtext(lower_third)
    
    # Step 6: Extract and return the recognized text string from the first detected box
    # result[0] gets the first detected text block tuple
    # result[0][1] gets the text string from the tuple
    return result[0][1] if result else None

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python ocr_overlay.py <video_path> <timestamp_seconds>")
        sys.exit(1)
        
    video = sys.argv[1]
    sec = float(sys.argv[2])
    
    if not os.path.exists(video):
        print(f"Error: Video file '{video}' does not exist.")
        sys.exit(1)
        
    try:
        start_t = time.time()
        detected_name = ocr_speaker_name(video, sec)
        elapsed = time.time() - start_t
        
        print("-" * 55)
        print(f"OCR RESULT at {sec}s (processed in {elapsed:.2f}s):")
        print("-" * 55)
        print(f"Detected Text: {detected_name}")
        print("-" * 55)
        
    except Exception as e:
        print(f"\n❌ Error running OCR: {e}")
