# ============================================================
# translate.py
#
# PHASE 4: Translate Malayalam transcript to English.
#
# Strategy:
#   PRIMARY  — Ollama (gemma3:4b or qwen2.5:7b) is tested first.
#              These multilingual LLMs can often handle Malayalam
#              directly for summarization / Q&A without needing
#              a dedicated translation step.
#   FALLBACK — IndicTrans2 (AI4Bharat) is used when Ollama's
#              output quality is insufficient.  It is a
#              dedicated, state-of-the-art Indic translation model.
# ============================================================

import sys
import os

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ─────────────────────────────────────────────────────────────
# PRIMARY: Ollama translation
# ─────────────────────────────────────────────────────────────

_OLLAMA_GPU_SUPPORTED = True

def _translate_single_chunk(text: str, model: str) -> str | None:
    """
    Translates a single text segment via LLM (Groq API if GROQ_API_KEY set, else local Ollama).
    """
    prompt = (
        "You are a professional Malayalam-to-English translator.\n"
        "Translate the following Malayalam/Manglish text segment to fluent English.\n"
        "Maintain all speaker tags like [00:01:23] or speaker names if present.\n"
        "Output ONLY the English translation. Do not include any commentary, notes, or preamble.\n\n"
        f"Malayalam text segment:\n{text}"
    )
    try:
        from llm_client import call_llm
        return call_llm(prompt, timeout=120)
    except Exception as e:
        print(f"[Translate] LLM translation failed: {e}")
        return None



def translate_via_ollama(text: str, model: str = "llama3.2:latest") -> str | None:
    """
    Translates Malayalam text to English chunk-by-chunk using a local Ollama model.
    This avoids context overflow (HTTP 500) and CPU repack buffer allocation crashes.
    """
    # 4000 characters ≈ 700 words — fits easily in a 1500-token context window
    max_chunk_len = 4000
    if len(text) <= max_chunk_len:
        return _translate_single_chunk(text, model)

    # Split input by newline to keep segment integrity
    lines = text.split('\n')
    chunks = []
    current_chunk = []
    current_len = 0

    for line in lines:
        if current_len + len(line) + 1 > max_chunk_len:
            if current_chunk:
                chunks.append('\n'.join(current_chunk))
            current_chunk = [line]
            current_len = len(line)
        else:
            current_chunk.append(line)
            current_len += len(line) + 1

    if current_chunk:
        chunks.append('\n'.join(current_chunk))

    print(f"[Translate] Split text into {len(chunks)} chunks for translation.")
    translated_chunks = []

    for idx, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        print(f"[Translate] Translating chunk {idx+1}/{len(chunks)} ({len(chunk)} chars)...")
        translated = _translate_single_chunk(chunk, model)
        if translated:
            translated_chunks.append(translated)
        else:
            # If translation of this chunk fails, keep the original text so we don't lose it
            print(f"[Translate] ⚠️ Chunk {idx+1} translation failed. Retaining original Malayalam text.")
            translated_chunks.append(chunk)

    return '\n'.join(translated_chunks)


# ─────────────────────────────────────────────────────────────
# FALLBACK: IndicTrans2 (AI4Bharat) translation
# ─────────────────────────────────────────────────────────────

def translate_via_indicTrans2(text: str, src: str = "mal_Mlym", tgt: str = "eng_Latn") -> str | None:
    """
    Translates using AI4Bharat's IndicTrans2 model.

    How it works:
        1. IndicTrans2 is a Seq2Seq transformer (based on the
           fairseq framework) trained specifically on 22 Indic
           languages using the Flores+ and IndicCorp datasets.
        2. Source language tag "mal_Mlym" = Malayalam (Malayalam
           script).  Target "eng_Latn" = English (Latin script).
        3. The model is loaded once from HuggingFace Hub using the
           AutoModelForSeq2SeqLM API.
        4. Input text is tokenized with IndicTransTokenizer,
           prefixed with the source language tag, and fed to the
           model.  The output token IDs are decoded back to text.

    Setup (run once):
        pip install indic-nlp-library sacremoses sentencepiece
        pip install git+https://github.com/AI4Bharat/IndicTrans2.git

    Why IndicTrans2 as fallback?
        It is the best open-source model for Malayalam→English
        translation.  BLEU scores on Flores+ are 35+ for
        Malayalam, which is near Google Translate quality.
    """
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        MODEL_ID = "ai4bharat/indictrans2-indic-en-dist-200M"

        print(f"[IndicTrans2] Loading model '{MODEL_ID}'...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, trust_remote_code=True)

        # IndicTrans2 expects an explicit language tag prefix
        tagged_input = f">>{tgt}<< " + text

        inputs = tokenizer(tagged_input, return_tensors="pt", padding=True)
        output_tokens = model.generate(**inputs, max_length=1024, num_beams=5)
        translation = tokenizer.decode(output_tokens[0], skip_special_tokens=True)
        return translation.strip()

    except ImportError:
        print("[IndicTrans2] transformers not installed. Run: pip install transformers")
        return None
    except Exception as e:
        print(f"[IndicTrans2] Translation failed: {e}")
        return None


# ─────────────────────────────────────────────────────────────
# UNIFIED entry point
# ─────────────────────────────────────────────────────────────

def translate_text(text: str, src: str = "mal", tgt: str = "eng") -> str:
    """
    Translates Malayalam text to English.

    Decision logic:
        1. Try Ollama first (fast, local, no extra download).
        2. If Ollama returns None or empty, fall back to IndicTrans2.
        3. If both fail, return the original text unchanged with a warning.

    Args:
        text: Malayalam text to translate.
        src:  Source language code (default: "mal").
        tgt:  Target language code (default: "eng").

    Returns:
        English translation string.
    """
    print(f"[Translate] Input ({len(text)} chars) → trying Ollama first...")

    result = translate_via_ollama(text)
    if result:
        print("[Translate] ✅ Ollama translation succeeded.")
        return result

    print("[Translate] Ollama failed — falling back to IndicTrans2...")
    result = translate_via_indicTrans2(text, src=f"{src}_Mlym", tgt=f"{tgt}_Latn")
    if result:
        print("[Translate] ✅ IndicTrans2 translation succeeded.")
        return result

    print("[Translate] ⚠️  Both methods failed. Returning original text.")
    return text


# ─────────────────────────────────────────────────────────────
# CLI test
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Quick integration test: translate a sample Malayalam sentence
    sample = (
        "കേരള നിയമസഭയിൽ ഇന്ന് ചോദ്യോത്തരവേള നടന്നു. "
        "മന്ത്രി കൃഷി, മൃഗസംരക്ഷണ വകുപ്പ് "
        "സംബന്ധിച്ച ചോദ്യങ്ങൾക്ക് ഉത്തരം നൽകി."
    )
    print("=== Translation Test ===")
    print(f"Source (Malayalam): {sample}\n")
    translated = translate_text(sample)
    print(f"Translated (English): {translated}")
