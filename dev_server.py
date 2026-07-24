import os
import sys
import json
import urllib.parse
from http.server import SimpleHTTPRequestHandler, HTTPServer

# Add the 'phase 1' directory to path to allow importing the transcript fetching logic
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(BASE_DIR, "phase 1"))

try:
    from get_transcript import fetch_transcript, extract_video_id
except ImportError:
    # Fallback to copy the function logic if import path issues occur
    print("[Warning] Could not import from 'phase 1/get_transcript.py'. Ensure the directory structure is correct.")

class DevServerHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        parsed_url = urllib.parse.urlparse(self.path)
        
        # Intercept the Netlify function endpoint route
        if parsed_url.path == '/.netlify/functions/get_transcript':
            query_params = urllib.parse.parse_qs(parsed_url.query)
            url_input = query_params.get('url', [None])[0]

            if not url_input:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": "Missing 'url' query parameter"}).encode('utf-8'))
                return

            video_id = extract_video_id(url_input)
            
            try:
                print(f"[API] Fetching transcript for video ID: {video_id}...")
                raw_lines = fetch_transcript(video_id)
                
                # Convert standard raw formatted lines back into segments for frontend representation
                segments = []
                for line in raw_lines:
                    # Match formatted line e.g. "[00:01:23]  Hello world"
                    if line.startswith('[') and ']' in line:
                        parts = line.split(']', 1)
                        timestamp = parts[0][1:].strip()
                        text = parts[1].strip()
                        
                        # Parse timestamp string (HH:MM:SS) into seconds
                        time_parts = list(map(int, timestamp.split(':')))
                        seconds = 0
                        if len(time_parts) == 3:
                            seconds = time_parts[0] * 3600 + time_parts[1] * 60 + time_parts[2]
                        elif len(time_parts) == 2:
                            seconds = time_parts[0] * 60 + time_parts[1]

                        segments.append({
                            "timestamp": timestamp,
                            "seconds": seconds,
                            "text": text
                        })
                
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({
                    "video_id": video_id,
                    "segments": segments
                }).encode('utf-8'))
                
            except Exception as e:
                print(f"[Error] Failed to fetch transcript: {e}")
                self.send_response(500)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.end_headers()
                self.wfile.write(json.dumps({"error": str(e)}).encode('utf-8'))
                
            return

        # Fallback to serve static frontend files
        return super().do_GET()

def run(port=8000):
    server_address = ('', port)
    httpd = HTTPServer(server_address, DevServerHandler)
    print(f"\n🚀 Local development server running at http://localhost:{port}/")
    print("👉 Open this link in your browser to view the application.")
    print("Press Ctrl+C to stop the server.\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        httpd.server_close()

if __name__ == '__main__':
    run()
