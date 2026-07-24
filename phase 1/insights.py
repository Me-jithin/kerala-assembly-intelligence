# ============================================================
# insights.py  —  PHASE 5: Generate AI Insights
#
# Takes a labeled transcript and asks Ollama to produce 4 outputs:
#   1. Summary        — 3-paragraph plain-English overview
#   2. News Article   — journalist-style report
#   3. Questions      — 5 discussion questions
#   4. Suggestions    — 3 related topic recommendations
#
# All 4 run against the same Ollama endpoint (llama3.2:latest).
# CPU mode (num_gpu=0) is used to avoid VRAM conflict with Whisper.
# ============================================================

import sys
import json
import urllib.request
import urllib.error

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:latest"

# Memory strategy:
#   1st try: GPU  (fast, ~2GB VRAM, only works when Whisper is NOT running)
#   2nd try: CPU  with num_ctx=1500  (KV-cache, ~600MB RAM needed)
# num_ctx=1500 allows reading ~1100 words of transcript.
OLLAMA_GPU_OPTS = {"num_gpu": 1}
OLLAMA_CPU_OPTS = {"num_gpu": 0, "num_ctx": 1500, "num_batch": 64}


def _call_ollama(prompt: str, timeout: int = 180) -> str:
    """
    Delegates to llm_client.call_llm (Groq API if GROQ_API_KEY set, else local Ollama).
    """
    try:
        from llm_client import call_llm
        return call_llm(prompt, timeout=timeout)
    except Exception as e:
        print(f"[Insights] LLM call failed: {e}")
        raise RuntimeError(f"LLM error: {e}")



def generate_summary(transcript: str, quality_note: str = "") -> str:
    """
    Produces a concise 3-paragraph summary of what was discussed.
    Good for a quick overview of the session.
    """
    prompt = (
        "You are an expert parliamentary analyst.\n"
        "Read the following Kerala Legislative Assembly transcript and write "
        "a clear 3-paragraph summary covering:\n"
        "  1. The main topics discussed\n"
        "  2. Key statements or decisions made\n"
        "  3. The overall significance of the session\n\n"
        "Write in plain, accessible English. Do not include any preamble.\n"
        "CRITICAL: Base your summary ONLY on what is actually written in the transcript below. "
        "Do NOT invent facts, names, or events that are not clearly present in the text.\n\n"
        f"Transcript:\n{transcript}{quality_note}\n\nSummary:"
    )
    return _call_ollama(prompt)


def generate_news_article(transcript: str, speaker: str = "Unknown Speaker", quality_note: str = "") -> str:
    """
    Writes a professional, highly engaging, journalist-style news article.
    """
    prompt = (
        "You are an award-winning senior political correspondent for a top national newspaper.\n"
        "Your task is to transform the provided speech transcript into a compelling, highly readable, creative, and professional news report.\n\n"
        "GUIDELINES FOR NEWS REPORTING:\n"
        "1. HEADLINE: Create a dramatic, accurate, attention-grabbing news headline (Prefix with 'HEADLINE:').\n"
        "2. DATELINE: Use 'THIRUVANANTHAPURAM — '\n"
        "3. LEAD PARAGRAPH: Start with a powerful lead that synthesizes the core breaking event or statement.\n"
        "4. BODY PARAGRAPHS: Provide deep context, narrative flow, political implications, and quotes extracted from the speaker.\n"
        "5. CREATIVITY & STYLE: Do NOT just repeat or translate transcript lines verbatim. Synthesize the core information into a polished, fluid journalistic story with proper structure and compelling prose.\n"
        "6. CRITICAL: Base the article ONLY on what is actually in the transcript. Do NOT invent quotes, names, or events.\n\n"
        f"Primary Speaker: {speaker}\n\n"
        f"Transcript Content:\n{transcript}{quality_note}\n\n"
        "News Article:"
    )
    return _call_ollama(prompt)


def generate_questions(transcript: str, quality_note: str = "") -> list[str]:
    """
    Generates 5 thought-provoking discussion questions about the session.
    """
    prompt = (
        "You are a civic educator and political analyst.\n"
        "Based on the following transcript, generate exactly 5 thought-provoking discussion questions.\n"
        "Number each question (1. 2. 3. 4. 5.).\n"
        "Questions should invite critical thinking about the issues raised.\n"
        "CRITICAL: Only ask questions about topics that are actually present in the transcript.\n\n"
        f"Transcript:\n{transcript}{quality_note}\n\nDiscussion Questions:"
    )
    raw = _call_ollama(prompt)
    lines = [l.strip() for l in raw.split("\n") if l.strip()]
    questions = []
    for line in lines:
        import re
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line).strip()
        if cleaned and len(cleaned) > 10:
            questions.append(cleaned)
    return questions[:5] if questions else [raw]


def generate_suggestions(transcript: str, quality_note: str = "") -> list[dict]:
    """
    Generates 3 related content suggestions.
    """
    prompt = (
        "You are a content recommendation engine for a research platform.\n"
        "Based on the following transcript, suggest exactly 3 related topics or sessions a reader might want to explore next.\n"
        "Format each suggestion as:\n"
        "TITLE: <topic title>\n"
        "REASON: <one sentence why this is relevant>\n"
        "CRITICAL: Base suggestions ONLY on what is actually in the transcript.\n\n"
        f"Transcript:\n{transcript}{quality_note}\n\nSuggestions:"
    )
    raw = _call_ollama(prompt)
    suggestions = []
    import re
    blocks = re.split(r"\n(?=TITLE:)", raw.strip())
    for block in blocks:
        title_match  = re.search(r"TITLE:\s*(.+)", block)
        reason_match = re.search(r"REASON:\s*(.+)", block)
        if title_match and reason_match:
            suggestions.append({
                "title":  title_match.group(1).strip(),
                "reason": reason_match.group(1).strip()
            })
    if not suggestions:
        suggestions = [{"title": "Related Session", "reason": raw[:200]}]
    return suggestions[:3]


def generate_summary_malayalam(transcript: str, quality_note: str = "") -> str:
    """
    Produces a clear, fluent Malayalam summary.
    """
    prompt = (
        "നിങ്ങൾ കേരളത്തിലെ ഒരു പ്രമുഖ രാഷ്ട്രീയ വിശകലന വിദഗ്ദ്ധനാണ്.\n"
        "തന്നിരിക്കുന്ന വിവരണം (Transcript) വായിച്ച് വ്യക്തവും മനോഹരവുമായ മലയാളത്തിൽ 3 ഖണ്ഡികകളുള്ള ഒരു സംഗ്രഹം തയ്യാറാക്കുക:\n"
        "  1. പ്രധാന വിഷയങ്ങൾ (Main topics)\n"
        "  2. പ്രധാന പ്രസ്താവനകളും തീരുമാനങ്ങളും (Key statements/decisions)\n"
        "  3. സംഭവത്തിന്റെ പ്രാധാന്യവും പശ്ചാത്തലവും (Overall significance)\n\n"
        "CRITICAL: Transcript-ൽ ഇല്ലാത്ത വിവരങ്ങൾ കൂട്ടിച്ചേർക്കരുത്.\n"
        "മറ്റ് ഇംഗ്ലീഷ് വാക്കുകളോ വിശദീകരണങ്ങളോ ഇല്ലാതെ മലയാളത്തിൽ മാത്രം വ്യക്തമായി നൽകുക.\n\n"
        f"വിവരണം (Transcript):\n{transcript}{quality_note}\n\n"
        "മലയാളം സംഗ്രഹം:"
    )
    return _call_ollama(prompt)


def generate_news_article_malayalam(transcript: str, speaker: str = "Unknown Speaker", quality_note: str = "") -> str:
    """
    Writes a high-quality journalist-style news article in Malayalam.
    """
    prompt = (
        "നിങ്ങൾ കേരളത്തിലെ ഒരു പ്രമുഖ ദിനപത്രത്തിലെ (Malayala Manorama / Mathrubhumi) ചീഫ് പൊളിറ്റിക്കൽ എഡിറ്ററാണ്.\n"
        "തന്നിരിക്കുന്ന പ്രസംഗം/വാർത്താ വിവരണം വിശകലനം ചെയ്ത് ഉയർന്ന മാധ്യമ നിലവാരമുള്ള ഒരു സമഗ്ര വാർത്താ റിപ്പോർട്ട് മലയാളത്തിൽ തയ്യാറാക്കുക.\n\n"
        "നിർദ്ദേശങ്ങൾ:\n"
        "1. വാർത്താ തലക്കെട്ട്: ആകർഷകവും വ്യക്തവുമായ പ്രധാന തലക്കെട്ട് നൽകുക (HEADLINE: എന്ന് ആരംഭിക്കുക).\n"
        "2. ഡാറ്റ്‌ലൈൻ: 'തിരുവനന്തപുരം: '\n"
        "3. വാർത്താ ഘടന: പ്രധാന സംഭവം, സംഭവവികാസങ്ങൾ, രാഷ്ട്രീയ പ്രത്യാഘാതങ്ങൾ എന്നിവ ഉൾപ്പെടുത്തി വാർത്താ ശൈലിയിൽ ഖണ്ഡികകളായി എഴുതുക.\n"
        "4. CRITICAL: Transcript-ൽ ഇല്ലാത്ത വിവരങ്ങൾ കൂട്ടിച്ചേർക്കരുത്. വ്യക്തമല്ലാത്ത ഭാഗങ്ങൾ solamente സൂചിപ്പിക്കുക.\n\n"
        f"പ്രധാന വക്താവ്: {speaker}\n\n"
        f"വിവരണം (Transcript):\n{transcript}{quality_note}\n\n"
        "മലയാളം വാർത്താ റിപ്പോർട്ട്:"
    )
    return _call_ollama(prompt)


def generate_all_insights(transcript: str, speaker: str = "Unknown", quality_note: str = "") -> dict:
    """
    Master function — runs insight generators (English + Malayalam) and returns a dict.
    Called by pipeline_server.py after the transcript is ready.
    quality_note: injected into every prompt when transcript quality is low.
    """
    print("[Insights] Generating English summary...")
    summary = generate_summary(transcript, quality_note)

    print("[Insights] Generating Malayalam summary...")
    summary_ml = generate_summary_malayalam(transcript, quality_note)

    print("[Insights] Generating English news article...")
    article = generate_news_article(transcript, speaker, quality_note)

    print("[Insights] Generating Malayalam news article...")
    article_ml = generate_news_article_malayalam(transcript, speaker, quality_note)

    print("[Insights] Generating discussion questions...")
    questions = generate_questions(transcript, quality_note)

    print("[Insights] Generating content suggestions...")
    suggestions = generate_suggestions(transcript, quality_note)

    print("[Insights] ✅ All insights generated (English & Malayalam).")
    return {
        "summary":         summary,
        "summary_ml":      summary_ml,
        "news_article":    article,
        "news_article_ml": article_ml,
        "questions":       questions,
        "suggestions":     suggestions,
    }



# ── CLI test ────────────────────────────────────────────────
if __name__ == "__main__":
    sample = (
        "Speaker: V.S. Sunil Kumar\n"
        "[00:01:10] Today in the Kerala Legislative Assembly, the question hour began with "
        "questions related to the agriculture and animal husbandry department. "
        "The minister stated that the government has allocated 500 crore rupees for "
        "irrigation projects in Palakkad and Thrissur districts. "
        "Several MLAs raised concerns about the delay in disbursing crop insurance claims "
        "to farmers affected by the recent floods."
    )
    results = generate_all_insights(sample, speaker="V.S. Sunil Kumar")
    print("\n=== SUMMARY ===")
    print(results["summary"])
    print("\n=== NEWS ARTICLE ===")
    print(results["news_article"])
    print("\n=== QUESTIONS ===")
    for i, q in enumerate(results["questions"], 1):
        print(f"{i}. {q}")
    print("\n=== SUGGESTIONS ===")
    for s in results["suggestions"]:
        print(f"• {s['title']}: {s['reason']}")
