# ============================================================
# llm_client.py  — Unified LLM Client
#
# Primary  : Groq API (llama-3.3-70b-versatile) if GROQ_API_KEY is present
# Fallback : Local Ollama (llama3.2:latest)
# ============================================================

import os
import sys
import json
import urllib.request
import urllib.error

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Load .env file if available in workspace
try:
    from pathlib import Path
    env_path = Path(__file__).parent.parent / ".env"
    if env_path.exists():
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, val = line.split("=", 1)
                    os.environ[key.strip()] = val.strip().strip("'\"")
except Exception:
    pass

GROQ_MODELS = ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
GROQ_URL    = "https://api.groq.com/openai/v1/chat/completions"

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:latest"


def call_llm(prompt: str, system_prompt: str = None, timeout: int = 120) -> str:
    """
    Unified LLM caller.
    Tries Groq API models in sequence (llama-3.3-70b → llama-3.1-8b → mixtral).
    Falls back to local Ollama.
    """
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    
    # Truncate prompt to 3500 chars to avoid HTTP 413 Request Too Large on Groq API
    safe_prompt = prompt
    if len(safe_prompt) > 3500:
        safe_prompt = safe_prompt[:3500] + "\n...[truncated]"

    # ── TRY GROQ API MODELS ──────────────────────────────────
    if api_key:
        for model_name in GROQ_MODELS:
            try:
                print(f"[LLM] Querying Groq API ({model_name})...")
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": safe_prompt})

                payload = json.dumps({
                    "model": model_name,
                    "messages": messages,
                    "temperature": 0.2
                }).encode("utf-8")

                req = urllib.request.Request(
                    GROQ_URL,
                    data=payload,
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                        "User-Agent": "GroqClient/1.0 (Windows NT 10.0; Win64; x64)"
                    },
                    method="POST"
                )

                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    content = data["choices"][0]["message"]["content"].strip()
                    print(f"[LLM] ✅ Groq API success ({model_name})")
                    return content
            except urllib.error.HTTPError as he:
                err_body = he.read().decode("utf-8", errors="ignore")
                print(f"[LLM] ⚠️ Groq API ({model_name}) HTTP {he.code}: {err_body[:150]}")
                if he.code == 429 or "rate_limit" in err_body.lower():
                    print(f"[LLM] Rate limit reached on {model_name}. Trying next Groq model...")
                    continue
                break
            except Exception as ge:
                print(f"[LLM] ⚠️ Groq API ({model_name}) failed: {ge}")
                continue

    # ── FALLBACK TO OLLAMA ────────────────────────────────────
    print(f"[LLM] Querying local Ollama ({OLLAMA_MODEL})...")
    full_prompt = prompt
    if system_prompt:
        full_prompt = f"{system_prompt}\n\n{prompt}"

    # Hard cap prompt for local Ollama
    if len(full_prompt) > 4000:
        full_prompt = full_prompt[:4000] + "\n...[truncated]"

    # 1. GPU attempt
    try:
        payload = json.dumps({
            "model": OLLAMA_MODEL,
            "prompt": full_prompt,
            "stream": False,
            "options": {"num_gpu": 1}
        }).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))["response"].strip()
            print("[LLM] ✅ Ollama GPU success")
            return res
    except Exception as e:
        print(f"[LLM] GPU attempt failed ({e}). Trying CPU...")

    # 2. CPU fallback
    try:
        payload = json.dumps({
            "model": OLLAMA_MODEL,
            "prompt": full_prompt,
            "stream": False,
            "options": {"num_gpu": 0, "num_ctx": 1500, "num_batch": 64}
        }).encode("utf-8")
        req = urllib.request.Request(
            OLLAMA_URL, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            res = json.loads(resp.read().decode("utf-8"))["response"].strip()
            print("[LLM] ✅ Ollama CPU success")
            return res
    except Exception as e:
        body = str(e)
        if isinstance(e, urllib.error.HTTPError):
            try:
                body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
        print(f"[LLM] ❌ Ollama failed: {body}")
        raise RuntimeError(f"All LLM providers failed. Last error: {body}")
