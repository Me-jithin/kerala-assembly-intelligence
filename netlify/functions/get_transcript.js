const { YoutubeTranscript } = require('youtube-transcript');

function extractVideoId(url) {
  const match = url.match(/(?:v=|youtu\.be\/|shorts\/|live\/)([A-Za-z0-9_-]{11})/);
  if (match) {
    return match[1];
  }
  return url.trim();
}

exports.handler = async function (event, context) {
  const headers = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type",
    "Access-Control-Allow-Methods": "GET, OPTIONS"
  };

  if (event.httpMethod === "OPTIONS") {
    return {
      statusCode: 200,
      headers,
      body: ""
    };
  }

  const queryParams = event.queryStringParameters || {};
  const urlInput = queryParams.url;

  if (!urlInput) {
    return {
      statusCode: 400,
      headers,
      body: JSON.stringify({ error: "Missing 'url' query parameter." })
    };
  }

  const videoId = extractVideoId(urlInput);

  // List of fallback languages to try sequentially if the default fails.
  // This mirrors the priority languages logic from the Python version.
  const langChecks = [undefined, 'ml', 'hi', 'en'];
  let data = null;
  let lastError = null;

  for (const lang of langChecks) {
    try {
      const config = lang ? { lang } : {};
      data = await YoutubeTranscript.fetchTranscript(videoId, config);
      if (data && data.length > 0) {
        break;
      }
    } catch (err) {
      lastError = err;
    }
  }

  if (!data) {
    return {
      statusCode: 500,
      headers,
      body: JSON.stringify({
        error: lastError ? lastError.message : `No transcripts available for video ${videoId}`
      })
    };
  }

  try {
    const formattedSegments = data.map(entry => {
      const seconds = entry.offset;
      const hours = Math.floor(seconds / 3600);
      const minutes = Math.floor((seconds % 3600) / 60);
      const secs = Math.floor(seconds % 60);
      const timestamp = `${hours.toString().padStart(2, '0')}:${minutes.toString().padStart(2, '0')}:${secs.toString().padStart(2, '0')}`;

      return {
        timestamp,
        seconds,
        text: entry.text
      };
    });

    return {
      statusCode: 200,
      headers,
      body: JSON.stringify({
        video_id: videoId,
        segments: formattedSegments
      })
    };

  } catch (err) {
    return {
      statusCode: 500,
      headers,
      body: JSON.stringify({ error: err.message || "Failed to process transcript data." })
    };
  }
};
