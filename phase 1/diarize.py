# ============================================================
# diarize.py
#
# PHASE 2.1: Speaker Diarization
# Identifies speech segment boundaries and speaker IDs.
# ============================================================

import os
import sys
import time
from dotenv import load_dotenv

# Load Hugging Face token from ~/.env
load_dotenv(os.path.expanduser("~/.env"))
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    print("\n❌ Error: HF_TOKEN not found in ~/.env.")
    print("Please follow the instructions to set up your Hugging Face token first.\n")
    sys.exit(1)

try:
    from pyannote.audio import Pipeline
except ImportError:
    print("\n❌ Error: pyannote.audio is not installed.")
    print("Please install it by running: pip install pyannote.audio\n")
    sys.exit(1)

def diarize(audio_path):
    """
    Loads pyannote diarization pipeline and extracts speaker change timestamps.
    """
    print(f"[INFO] Initializing pyannote/speaker-diarization-3.1 pipeline...")
    try:
        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=HF_TOKEN
        )
    except Exception as e:
        raise Exception(f"Failed to load pipeline from Hugging Face: {e}\n"
                        "Make sure you accepted the terms for 'pyannote/speaker-diarization-3.1' "
                        "and 'pyannote/segmentation-3.0' on Hugging Face model pages.")

    print(f"[INFO] Running diarization on {audio_path}...")
    start_time = time.time()
    
    # Process audio file to get speaker intervals
    diarization = pipeline(audio_path)
    
    turns = []
    print("-" * 55)
    print("DIARIZATION LOG (Speaker changes):")
    print("-" * 55)
    
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        # Format timestamps as HH:MM:SS
        sh, sm, ss = int(turn.start // 3600), int((turn.start % 3600) // 60), int(turn.start % 60)
        eh, em, es = int(turn.end // 3600), int((turn.end % 3600) // 60), int(turn.end % 60)
        start_ts = f"{sh:02d}:{sm:02d}:{ss:02d}"
        end_ts = f"{eh:02d}:{em:02d}:{es:02d}"
        
        print(f"[{start_ts} --> {end_ts}] {speaker}")
        turns.append((turn.start, turn.end, speaker))
        
    print("-" * 55)
    print(f"✅ Finished diarization in {time.time() - start_time:.2f} seconds.")
    return turns

if __name__ == "__main__":
    if len(sys.argv) < 2:
        audio_path = input("Enter path to audio file: ").strip()
    else:
        audio_path = sys.argv[1]

    if not audio_path or not os.path.exists(audio_path):
        print(f"Error: Audio file '{audio_path}' does not exist.")
        sys.exit(1)

    try:
        turns = diarize(audio_path)
        
        # Save output speaker turns to text file
        output_filename = f"{os.path.basename(audio_path)}_diarization.txt"
        with open(output_filename, "w", encoding="utf-8") as f:
            for start, end, speaker in turns:
                f.write(f"{start:.3f},{end:.3f},{speaker}\n")
        print(f"💾 Saved diarization turns to: {output_filename}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
