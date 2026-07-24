# ============================================================
# get_transcript.py
# Automatically fetch the transcript of any YouTube video
# ============================================================

# STEP 1: Import the library that talks to YouTube
# youtube_transcript_api is a free Python package.
# It reads the subtitle/caption data YouTube already stores — no audio download needed.
from youtube_transcript_api import YouTubeTranscriptApi

# STEP 2: Import 're' — a built-in Python tool for finding patterns in text
# We use it to pull the video ID out of any YouTube URL format
import re

# STEP 3: Import 'sys' — gives us access to command-line arguments
# So you can run:  python get_transcript.py <youtube_url>
import sys

# Configure terminal output encoding to handle international characters (e.g., Malayalam, Hindi) gracefully on Windows
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# ============================================================
# FUNCTION: extract_video_id
# Purpose : Turn any YouTube URL into just the 11-character video ID
# Example : "https://www.youtube.com/watch?v=dQw4w9WgXcQ"  →  "dQw4w9WgXcQ"
# ============================================================
def extract_video_id(url):
    # re.search looks for a pattern inside the url string
    # The pattern matches these URL formats:
    #   youtube.com/watch?v=XXXXXXXXXXX
    #   youtu.be/XXXXXXXXXXX
    #   youtube.com/shorts/XXXXXXXXXXX
    match = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([A-Za-z0-9_-]{11})", url)

    if match:
        # .group(1) gives us the first captured group — the 11-char ID
        return match.group(1)
    else:
        # If no pattern matched, assume the user typed the ID directly
        return url.strip()


# ============================================================
# FUNCTION: fetch_transcript
# Purpose : Download the transcript for a given video ID
# Returns : A list of lines like "00:01:23 → Hello and welcome..."
# ============================================================
def fetch_transcript(video_id):
    print(f"\nFetching transcript for video: {video_id}\n")

    # YouTubeTranscriptApi has two different API designs depending on version:
    # 1. Instance-based (new): api = YouTubeTranscriptApi(); api.fetch(video_id)
    # 2. Static-based (old): YouTubeTranscriptApi.get_transcript(video_id)
    data = None
    native_err = None
    try:
        api = YouTubeTranscriptApi()
        # First try fetching explicit language tracks — 'ta' first for Tamil news
        try:
            data = api.fetch(video_id, languages=['ml', 'ta', 'en', 'hi'])
        except Exception as e:
            native_err = e
            # Try fetching manual (non-generated) transcripts first
            try:
                transcript_list = api.list(video_id)
                # First pass: manual transcripts
                for transcript in transcript_list:
                    if not transcript.is_generated:
                        data = transcript.fetch()
                        break
                # Second pass: auto-generated, prefer ml/ta/en/hi
                if data is None:
                    for transcript in transcript_list:
                        if transcript.language_code in ['ml', 'ta', 'en', 'hi']:
                            data = transcript.fetch()
                            break
                # Third pass: accept any auto-generated transcript
                if data is None:
                    for transcript in transcript_list:
                        data = transcript.fetch()
                        break
            except Exception as list_err:
                native_err = list_err
    except Exception as init_err:
        native_err = init_err

    # If native transcripts failed to fetch, raise an error
    if data is None:
        raise Exception("Native subtitles not available for this video.")

    # We'll collect formatted lines in this list
    formatted_lines = []

    # Loop over every caption chunk YouTube returned
    for entry in data:
        # Support both old dictionary style and new dataclass object style
        if isinstance(entry, dict):
            seconds = entry.get('start', 0)
            text = entry.get('text', '')
        else:
            seconds = getattr(entry, 'start', 0)
            text = getattr(entry, 'text', '')

        # Convert total seconds into hours, minutes, seconds
        hours   = int(seconds // 3600)          # how many full hours
        minutes = int((seconds % 3600) // 60)   # remaining full minutes
        secs    = int(seconds % 60)             # remaining seconds

        # Format as HH:MM:SS  (e.g. 00:01:23)
        timestamp = f"{hours:02d}:{minutes:02d}:{secs:02d}"

        # Combine timestamp + text into one readable line
        line = f"[{timestamp}]  {text}"

        # Add this line to our collection
        formatted_lines.append(line)

    # Return all the lines we built
    return formatted_lines


# ============================================================
# FUNCTION: save_transcript
# Purpose : Write all the transcript lines into a .txt file
# ============================================================
def save_transcript(lines, video_id):
    # Name the output file after the video ID so it's easy to find
    filename = f"{video_id}_transcript.txt"

    # Open the file in write mode ('w'), using UTF-8 so Hindi/Malayalam saves correctly
    with open(filename, "w", encoding="utf-8") as f:

        # Write each line followed by a newline character
        f.write("\n".join(lines))

    print(f"Saved to: {filename}")
    return filename


# ============================================================
# MAIN BLOCK — this runs when you execute the script directly
# ============================================================
if __name__ == "__main__":

    # Check if the user gave a URL/ID as a command-line argument
    # sys.argv[0] = the script name itself
    # sys.argv[1] = the first argument the user typed
    if len(sys.argv) < 2:
        # No argument given — ask them to type it in
        url_input = input("Paste the YouTube URL or video ID: ").strip()
    else:
        # Use the argument they typed on the command line
        url_input = sys.argv[1]

    # Pull the clean 11-char video ID from whatever they gave us
    video_id = extract_video_id(url_input)

    try:
        # Try to fetch the transcript from YouTube
        lines = fetch_transcript(video_id)

        # Show a preview — first 10 lines on screen
        print("-" * 55)
        print("PREVIEW (first 10 lines):")
        print("-" * 55)
        for line in lines[:10]:
            print(line)

        # Tell the user how many lines total we got
        print(f"\nTotal segments fetched: {len(lines)}")

        # Save everything to a file
        save_transcript(lines, video_id)

    except Exception as e:
        # If anything goes wrong (no captions, private video, wrong ID)
        # print a helpful error instead of crashing silently
        print(f"\nError: {e}")
        print("\nPossible reasons:")
        print("  • The video has no captions/subtitles available")
        print("  • The video is private or age-restricted")
        print("  • Wrong video ID / URL")
        print("\nTip: Try a different video or check the URL.")
