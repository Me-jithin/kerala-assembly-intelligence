# ============================================================
# download_mlas.py
#
# Downloads photos of Kerala MLA members from Wikidata/Wikipedia
# and registers them in the face database.
# ============================================================

import os
import sys
import urllib.request
import urllib.parse
import json
import ssl
import time

# Configure terminal output encoding to handle international characters gracefully
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

def query_wikidata_mlas():
    """
    Queries Wikidata SPARQL endpoint to fetch all individuals who held the 
    position 'member of the Kerala Legislative Assembly' (Q19468152) and their photos.
    """
    print("[INFO] Fetching Kerala MLA directory from Wikidata...")
    
    sparql_query = """
    SELECT ?personLabel ?image WHERE {
      ?person wdt:P39 wd:Q19468152.
      ?person wdt:P18 ?image.
      SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
    }
    """
    
    url = "https://query.wikidata.org/sparql"
    params = {"query": sparql_query, "format": "json"}
    query_string = urllib.parse.urlencode(params)
    full_url = f"{url}?{query_string}"
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    
    # Bypass SSL verification if needed
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    
    req = urllib.request.Request(full_url, headers=headers)
    
    try:
        with urllib.request.urlopen(req, context=ctx) as response:
            data = json.loads(response.read().decode("utf-8"))
            results = data["results"]["bindings"]
            
            mlas = []
            for item in results:
                name = item["personLabel"]["value"]
                image_url = item["image"]["value"]
                mlas.append({"name": name, "url": image_url})
                
            # Explicitly append key speakers from the target video to guarantee enrollment
            mlas.append({"name": "P. C. Vishnunadh", "url": "https://upload.wikimedia.org/wikipedia/commons/2/2f/P_c_vishnunadh.jpg"})
            mlas.append({"name": "V. S. Sunil Kumar", "url": "https://upload.wikimedia.org/wikipedia/commons/3/3a/VS_SunilkumarDSC_0575.resized.JPG"})
                
            print(f"[SUCCESS] Found {len(mlas)} MLAs with photos on Wikidata.")
            return mlas
    except Exception as e:
        print(f"[Error] Failed to fetch data from Wikidata: {e}")
        return []

def get_wikimedia_thumbnail(image_url, width=300):
    """
    Converts a Wikimedia Commons original image URL to a 300px thumbnail URL.
    This bypasses rate-limiting (HTTP 429) since thumbnails are much smaller.
    """
    if "upload.wikimedia.org/wikipedia/commons/" in image_url:
        if "/thumb/" in image_url:
            return image_url
        parts = image_url.split("upload.wikimedia.org/wikipedia/commons/")
        if len(parts) == 2:
            path = parts[1]
            filename = path.split("/")[-1]
            encoded_filename = urllib.parse.quote(filename)
            return f"https://upload.wikimedia.org/wikipedia/commons/thumb/{path}/{width}px-{encoded_filename}"
    return image_url

def download_and_setup():
    # Step 1: Query members
    mlas = query_wikidata_mlas()
    if not mlas:
        print("No MLAs found or query failed. Exiting.")
        return
        
    # Step 2: Create reference faces directory
    output_dir = "reference_faces"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"[INFO] Downloading images to '{output_dir}' directory...")
    
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE

    downloaded_count = 0
    # Download up to 30 sample MLA images for testing to prevent API overload, 
    # but feel free to remove the limit to download all 100+ members.
    limit = 15
    target_speakers = [
        {"name": "P. C. Vishnunadh", "url": "https://upload.wikimedia.org/wikipedia/commons/4/4f/APJPCV.jpg"},
        {"name": "V. S. Sunil Kumar", "url": "https://upload.wikimedia.org/wikipedia/commons/5/59/VS_SunilkumarDSC_0575.resized.JPG"}
    ]
    # Combine general list and target speakers to stay within the limit
    download_queue = mlas[:limit - len(target_speakers)] + target_speakers
    
    for idx, mla in enumerate(download_queue):
        name = mla["name"].replace(" ", "_").replace(".", "")
        original_url = mla["url"]
        img_url = get_wikimedia_thumbnail(original_url, width=300)
        
        # Determine extension from URL
        ext = ".jpg"
        if img_url.lower().endswith(".png"):
            ext = ".png"
        elif img_url.lower().endswith(".jpeg"):
            ext = ".jpeg"
            
        file_path = os.path.join(output_dir, f"{name}{ext}")
        print(f"[{idx+1}/{limit}] Downloading {mla['name']}...")
        
        try:
            req = urllib.request.Request(img_url, headers=headers)
            with urllib.request.urlopen(req, context=ctx, timeout=10) as response, open(file_path, "wb") as out_file:
                out_file.write(response.read())
            downloaded_count += 1
            # Add delay to avoid rate limiting (HTTP 429)
            time.sleep(2.0)
        except Exception as thumb_err:
            print(f"  [Warning] Thumbnail failed: {thumb_err}. Retrying original URL...")
            try:
                req = urllib.request.Request(original_url, headers=headers)
                with urllib.request.urlopen(req, context=ctx, timeout=10) as response, open(file_path, "wb") as out_file:
                    out_file.write(response.read())
                downloaded_count += 1
                time.sleep(2.0)
            except Exception as orig_err:
                print(f"  [ERROR] Failed to download {mla['name']}: {orig_err}")
            
    print(f"\n✅ Finished downloading {downloaded_count} photos.")
    
    # Step 3: Run face enrollment using the face_matching module
    print("[INFO] Invoking face database enrollment...")
    try:
        from face_matching import enroll_faces
        enroll_faces(output_dir)
        print("🎉 Database setup complete! face_database.pkl is ready.")
    except Exception as e:
        print(f"❌ Failed to run face enrollment: {e}")

if __name__ == "__main__":
    download_and_setup()
