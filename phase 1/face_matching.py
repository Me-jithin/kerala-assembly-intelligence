# ============================================================
# face_matching.py
#
# PHASE 2.3: Speaker Face Identification (One-Shot Learning)
# Enrolls speaker reference images and matches faces in video frames.
# ============================================================

import os
import sys
import pickle
import time

try:
    import cv2
except ImportError:
    print("\n❌ Error: opencv-python (cv2) is not installed.")
    print("Please install it by running: pip install opencv-python\n")
    sys.exit(1)

try:
    import face_recognition
except ImportError:
    print("\n❌ Error: face_recognition is not installed.")
    print("Please install it by running: pip install dlib-bin face_recognition\n")
    sys.exit(1)

def enroll_faces(images_dir, output_db_path="face_database.pkl"):
    """
    Scans a directory of reference face images (one image per speaker),
    extracts the face encoding for each person (One-Shot Encoding),
    and saves them as a pickle dictionary.
    
    The filename (without extension) is used as the speaker's name.
    """
    if not os.path.exists(images_dir):
        print(f"[Error] Directory '{images_dir}' does not exist.")
        return {}

    face_database = {}
    print(f"[INFO] Scanning directory '{images_dir}' for reference images...")
    
    valid_exts = (".jpg", ".jpeg", ".png", ".webp")
    for file in os.listdir(images_dir):
        if not file.lower().endswith(valid_exts):
            continue
            
        img_path = os.path.join(images_dir, file)
        name = os.path.splitext(file)[0]
        
        print(f"  -> Enrolling '{name}' from {file}...")
        try:
            # Load the reference image file using face_recognition
            image = face_recognition.load_image_file(img_path)
            
            # Extract 128-dimensional face encoding vector
            encodings = face_recognition.face_encodings(image)
            
            if len(encodings) > 0:
                # Save the first face found in the image
                face_database[name] = encodings[0]
                print(f"     ✅ Successfully enrolled {name}.")
            else:
                print(f"     ⚠️ Warning: No face detected in '{file}'. Skipping.")
        except Exception as e:
            print(f"     ❌ Error reading '{file}': {e}")
            
    # Save the database dictionary to a pickle file
    with open(output_db_path, "wb") as f:
        pickle.dump(face_database, f)
        
    print(f"\n💾 Enrolled {len(face_database)} speakers. Saved to: {output_db_path}\n")
    return face_database


def face_match(video_path, timestamp, db_path="face_database.pkl", threshold=0.6):
    """
    Seeks to a specific timestamp in the video, extracts the frame, detects faces,
    and compares them to the enrolled face database.
    
    Parameters:
      - video_path (str): Path to the video file.
      - timestamp (float): Time position in seconds.
      - db_path (str): Path to the pickle face database.
      - threshold (float): Minimum face similarity distance (default 0.6).
      
    Returns:
      - str: Name of the matched speaker, or None if no match.
    """
    # Step 1: Load the face database pickle
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Face database file '{db_path}' not found. Please run enrollment first.")
        
    with open(db_path, "rb") as f:
        face_database = pickle.load(f)
        
    if not face_database:
        print("[Warning] Face database is empty.")
        return None

    # Step 2: Extract frame from the video at the timestamp
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"[Warning] Could not extract frame at {timestamp}s.")
        return None

    # Step 3: Convert the frame from BGR (OpenCV default) to RGB (face_recognition requirement)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Step 4: Detect faces and generate encodings for all faces in the frame
    encodings = face_recognition.face_encodings(frame_rgb)
    if not encodings:
        print(f"[INFO] No faces detected in video frame at {timestamp}s.")
        return None

    # Step 5: Perform one-shot classification comparison
    # We compare the first face detected in the frame against all reference profiles
    unknown_encoding = encodings[0]
    
    distances = {}
    for name, enc in face_database.items():
        # face_distance computes the Euclidean distance between two encoding vectors
        dist = face_recognition.face_distance([enc], unknown_encoding)[0]
        distances[name] = dist
        print(f"  -> Distance to '{name}': {dist:.3f}")
        
    # Get the reference face with the minimum Euclidean distance (best match)
    best_match = min(distances, key=distances.get)
    best_distance = distances[best_match]
    
    # Standard threshold is 0.6. A distance below 0.6 indicates a match.
    if best_distance <= threshold:
        print(f"🎯 Match found: {best_match} (Distance: {best_distance:.3f})")
        return best_match
    else:
        print(f"❓ Best match '{best_match}' exceeded threshold (Distance: {best_distance:.3f} > {threshold})")
        return None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  1. Enroll images:  python face_matching.py enroll <images_directory>")
        print("  2. Match face:     python face_matching.py match <video_path> <timestamp_seconds>")
        sys.exit(1)
        
    action = sys.argv[1].lower()
    
    if action == "enroll":
        if len(sys.argv) < 3:
            print("Error: Please provide directory containing reference face images.")
            sys.exit(1)
        enroll_faces(sys.argv[2])
        
    elif action == "match":
        if len(sys.argv) < 4:
            print("Error: Please specify <video_path> and <timestamp_seconds>.")
            sys.exit(1)
        video = sys.argv[2]
        sec = float(sys.argv[3])
        face_match(video, sec)
        
    else:
        print(f"Unknown action: {action}")
