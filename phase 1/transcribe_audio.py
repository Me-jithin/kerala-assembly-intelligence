# ============================================================
# transcribe_audio.py
#
# STEP 1: Transcribe a local audio file using faster-whisper.
#
# Requirements:
#   pip install faster-whisper
#
# Usage:
#   python transcribe_audio.py <path_to_audio_file>
# ============================================================

import sys
import time
from faster_whisper import WhisperModel

# Configure terminal output encoding to handle international characters gracefully
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def transcribe_local_audio(audio_path, model_size="base"):
    """
    Loads a local audio file and transcribes it using faster-whisper.
    """
    print(f"\n[Step 1] Loading Whisper model '{model_size}'...")
    # Initialize the Whisper model
    # run on CPU, using int8 quantization for speed
    model = WhisperModel(model_size, device="cpu", compute_type="int8")

    print(f"[Step 2] Transcribing audio file: {audio_path}")
    start_time = time.time()

    # Transcribe the audio file
    # beam_size=5 is the standard search depth for decoding
    segments, info = model.transcribe(audio_path, beam_size=5)

    print(f"Detected language: '{info.language}' with probability {info.language_probability:.2f}")
    print("-" * 55)
    print("TRANSCRIPTION:")
    print("-" * 55)

    formatted_lines = []
    for segment in segments:
        # Convert start time in seconds to HH:MM:SS format
        s = segment.start
        hours = int(s // 3600)
        minutes = int((s % 3600) // 60)
        secs = int(s % 60)
        timestamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"

        line = f"[{timestamp}] {segment.text}"
        print(line)
        formatted_lines.append(line)

    print("-" * 55)
    elapsed = time.time() - start_time
    print(f"✅ Transcription complete in {elapsed:.2f} seconds.")
    
    # Save the result to a text file
    output_filename = "transcript.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        f.write("\n".join(formatted_lines))
    print(f"Saved transcript to: {output_filename}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        audio_file = input("Enter the path to your audio file (e.g. sample.wav, audio.mp3): ").strip()
    else:
        audio_file = sys.argv[1]

    if not audio_file:
        print("Error: No audio file path provided.")
        sys.exit(1)

    try:
        transcribe_local_audio(audio_file)
    except Exception as e:
        print(f"\n❌ Error during transcription: {e}")
