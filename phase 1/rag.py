# ============================================================
# rag.py  —  PHASE 7: RAG (Retrieval-Augmented Generation)
#
# What is RAG?
# ─────────────────────────────────────────────────────────────
# Normal LLM:  Question → LLM → Answer
#              Problem: LLM only knows what it was trained on.
#              It has NO knowledge of our Kerala Assembly sessions.
#
# RAG:         Question → Search our database → Find relevant chunks
#                       → Feed chunks to LLM → Answer
#
# The LLM now answers using REAL data from our transcripts.
# This is how ChatGPT plugins and Google NotebookLM work.
#
# Full Pipeline:
#
#  [Store Phase]
#  Transcript text
#       │
#       ▼
#  Split into chunks (500 words each, 50-word overlap)
#       │
#       ▼
#  Convert each chunk → 384-number vector (embedding)
#  "The minister spoke about agriculture..."
#       → [0.21, -0.45, 0.87, 0.12, ... 384 numbers]
#  These numbers capture the MEANING of the text.
#       │
#       ▼
#  Store vectors + text in ChromaDB (a local vector database)
#
#  [Query Phase]
#  User question: "What did VS Sunil Kumar say about farming?"
#       │
#       ▼
#  Convert question → vector
#       │
#       ▼
#  ChromaDB finds the 3 closest vectors (= most relevant chunks)
#       │
#       ▼
#  Send chunks + question to Ollama LLM
#       │
#       ▼
#  LLM answers using ONLY the retrieved context
# ============================================================

import sys
import os
import json

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')


# ─────────────────────────────────────────────────────────────
# STEP 1: Load the embedding model
# ─────────────────────────────────────────────────────────────

# SentenceTransformer converts text → a fixed-length vector of numbers.
# 'all-MiniLM-L6-v2' is a tiny but powerful model:
#   - Input:  "The minister discussed agriculture policy"
#   - Output: [0.21, -0.45, 0.87, ...] — 384 numbers
#
# WHY vectors? Because we can measure similarity between them.
# Two sentences with similar meanings → vectors point in the same direction.
# This is how we find relevant transcript chunks for any question.
#
# The model is ~80MB and runs fully offline on CPU.

try:
    from sentence_transformers import SentenceTransformer
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    print("[RAG] Embedding model loaded: all-MiniLM-L6-v2")
except Exception as e:
    print(f"[RAG] WARNING: Could not load embedding model (sentence-transformers): {e}")
    embedder = None


# ─────────────────────────────────────────────────────────────
# STEP 2: Set up ChromaDB — the vector database
# ─────────────────────────────────────────────────────────────

# ChromaDB is like SQLite but for vectors.
# It stores:
#   - The text chunk  ("The minister said...")
#   - The embedding   ([0.21, -0.45, ...])
#   - Metadata        ({"session": "0OQGib_PApg", "speaker": "VS_Sunil_Kumar"})
#
# PersistentClient means data is saved to disk in "./chroma_db/"
# so it survives across runs — you only embed each session ONCE.

try:
    import chromadb
    client = chromadb.PersistentClient(path="./chroma_db")

    # A "collection" is like a database table for one topic.
    # get_or_create: returns existing collection or creates a new one.
    collection = client.get_or_create_collection(
        name="kerala_assembly_transcripts",
        # Cosine similarity: measures angle between vectors (best for text)
        metadata={"hnsw:space": "cosine"}
    )
    print("[RAG] ChromaDB ready. Collection: kerala_assembly_transcripts")
except Exception as e:
    print(f"[RAG] WARNING: ChromaDB not available: {e}")
    client = None
    collection = None


# ─────────────────────────────────────────────────────────────
# STEP 3: Chunk the transcript
# ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """
    Splits a long transcript into overlapping chunks.

    WHY chunk? LLMs have a context window limit (~4000 tokens).
    We cannot feed a 3-hour transcript directly.
    Instead we split it into pieces, store all pieces, and only
    retrieve the 3-4 most relevant ones at query time.

    WHY overlap? So a sentence split across two chunks isn't lost.
    If chunk 1 ends at word 500 and chunk 2 starts at word 450,
    the overlapping 50 words appear in BOTH chunks → no gap.

    Example with chunk_size=5, overlap=2:
        Words: [A B C D E F G H I J]
        Chunk 1: A B C D E
        Chunk 2: D E F G H     ← D,E repeated (overlap)
        Chunk 3: G H I J

    Args:
        text:       Full transcript as a single string.
        chunk_size: Maximum words per chunk.
        overlap:    Words shared between consecutive chunks.

    Returns:
        List of text chunks.
    """
    words = text.split()          # Split on whitespace
    chunks = []
    i = 0
    while i < len(words):
        # Grab chunk_size words starting at position i
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        # Move forward by (chunk_size - overlap) so next chunk
        # starts 'overlap' words before the end of this one
        i += chunk_size - overlap
    return chunks


# ─────────────────────────────────────────────────────────────
# STEP 4: Store a session in ChromaDB
# ─────────────────────────────────────────────────────────────

def store_session(transcript_text: str, session_id: str, speaker: str = "Unknown"):
    """
    Chunks, embeds, and stores a complete transcript session.

    Call this ONCE per video. ChromaDB saves to disk so you
    don't need to re-embed on every run.

    Args:
        transcript_text: Full Malayalam or translated transcript string.
        session_id:      YouTube video ID (e.g. "0OQGib_PApg").
        speaker:         Identified speaker name for metadata.
    """
    if collection is None or embedder is None:
        print("[RAG] Cannot store: ChromaDB or embedder not initialized.")
        return

    # Delete existing chunks for this session to update with latest transcript/translation
    try:
        existing = collection.get(where={"session": session_id})
        if existing["ids"]:
            collection.delete(ids=existing["ids"])
            print(f"[RAG] Re-indexing session '{session_id}' (cleared {len(existing['ids'])} old chunks).")
    except Exception as e:
        print(f"[RAG] Notice during session lookup: {e}")

    print(f"[RAG] Indexing session '{session_id}'...")
    chunks = chunk_text(transcript_text)
    print(f"[RAG]   → {len(chunks)} chunks created from {len(transcript_text.split())} words.")

    for idx, chunk in enumerate(chunks):
        # embedder.encode(chunk) → numpy array of 384 floats
        # .tolist() converts to plain Python list (JSON-serializable)
        embedding = embedder.encode(chunk).tolist()

        collection.add(
            # Unique ID per chunk — session ID + chunk number
            ids=[f"{session_id}_chunk_{idx}"],

            # The actual vector — used for similarity search
            embeddings=[embedding],

            # The raw text — returned when this chunk is retrieved
            documents=[chunk],

            # Extra info stored alongside the vector
            # Can filter queries by session, speaker, date etc.
            metadatas=[{
                "session": session_id,
                "speaker": speaker,
                "chunk_index": idx
            }]
        )

        # Progress indicator
        if (idx + 1) % 10 == 0 or idx == len(chunks) - 1:
            print(f"[RAG]   → Stored chunk {idx+1}/{len(chunks)}")

    print(f"[RAG] ✅ Session '{session_id}' fully indexed.")


# ─────────────────────────────────────────────────────────────
# STEP 5: Ask a question using RAG
# ─────────────────────────────────────────────────────────────

def ask_question(question: str, top_k: int = 3, session_filter: str = None) -> str:
    """
    Retrieves relevant transcript chunks and answers using Ollama.

    HOW IT WORKS:
        1. Convert the question → an embedding vector.
        2. ChromaDB finds the top_k most similar chunk vectors.
           Similarity = cosine distance between vectors.
           Closer vectors → more similar meaning.
        3. The retrieved chunks become "context" for the LLM.
        4. Ollama's Llama 3.2 reads the context and answers
           the question, grounded in the actual transcript data.

    Args:
        question:       Question in English or Malayalam.
        top_k:          How many chunks to retrieve (more = more context).
        session_filter: Optional video ID to restrict search to one session.

    Returns:
        Answer string from the LLM.
    """
    if collection is None or embedder is None:
        return "[RAG] Not initialized."

    # ── 5a. Embed the question ────────────────────────────────
    # Convert the question into the same vector space as the chunks.
    # "What did the minister say about agriculture?"
    # → [0.31, -0.22, 0.91, ...] (384 numbers)
    print(f"[RAG] Embedding question...")
    q_embedding = embedder.encode(question).tolist()

    # ── 5b. Search ChromaDB ───────────────────────────────────
    # ChromaDB uses the HNSW (Hierarchical Navigable Small World)
    # algorithm to find approximate nearest neighbors fast.
    # It does NOT scan every chunk — it navigates a graph structure.
    # This makes search O(log n) instead of O(n) — very fast even
    # with millions of chunks.

    query_kwargs = {
        "query_embeddings": [q_embedding],
        "n_results": top_k,
    }
    # Optional: restrict search to a specific session (video)
    if session_filter:
        query_kwargs["where"] = {"session": session_filter}

    print(f"[RAG] Searching top-{top_k} relevant chunks...")
    results = collection.query(**query_kwargs)

    # results structure:
    # {
    #   "ids":        [["session1_chunk_3", "session1_chunk_7", ...]],
    #   "documents":  [["The minister said...", "Agriculture policy...", ...]],
    #   "metadatas":  [[{"session": "abc", "speaker": "VS"}, ...]],
    #   "distances":  [[0.12, 0.34, 0.56]]  ← lower = more similar
    # }

    # ── 5c. Build context from retrieved chunks ───────────────
    # Join the top-k chunks into one big context block.
    # The LLM will only look at THIS text when answering.
    retrieved_docs = results['documents'][0]
    retrieved_meta = results['metadatas'][0]
    retrieved_dist = results['distances'][0]

    context_parts = []
    for i, (doc, meta, dist) in enumerate(zip(retrieved_docs, retrieved_meta, retrieved_dist)):
        similarity_pct = (1 - dist) * 100
        context_parts.append(
            f"[Source {i+1}: Session={meta.get('session','?')}, "
            f"Speaker={meta.get('speaker','?')}, "
            f"Relevance={similarity_pct:.1f}%]\n{doc}"
        )
    context = "\n\n---\n\n".join(context_parts)

    print(f"[RAG] Retrieved {len(retrieved_docs)} chunks. Building LLM prompt...")

    # ── 5d. Build the RAG prompt ──────────────────────────────
    # Key rule: "Answer using ONLY this context"
    # This prevents hallucination — the LLM is constrained to
    # only use information we retrieved from our database.
    #
    # WHY truncate context?
    # llama3.2:latest default context = 8192 tokens (~6000 words).
    # 3 chunks × 500 words + prompt overhead can hit that limit.
    # We cap at MAX_CONTEXT_CHARS chars (~1500 words) to stay safe.
    MAX_CONTEXT_CHARS = 3000
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n...[truncated for length]"
        print(f"[RAG] Context truncated to {MAX_CONTEXT_CHARS} chars to fit model context window.")

    prompt = (
        "You are an expert assistant analyzing Kerala Legislative Assembly transcripts.\n"
        "Answer the question using ONLY the provided context below.\n"
        "If the answer is not in the context, say 'I could not find this in the transcripts.'\n\n"
        f"Context from transcripts:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    # ── 5e. Call LLM (Groq API or Ollama) ─────────────────────
    print(f"[RAG] Querying LLM (prompt={len(prompt)} chars)...")
    try:
        from llm_client import call_llm
        answer = call_llm(prompt, timeout=120)
        print(f"[RAG] ✅ Answer generated successfully.")
        return answer
    except Exception as e:
        print(f"[RAG] ❌ LLM call failed: {e}")
        return f"[Error] LLM call failed: {e}"



# ─────────────────────────────────────────────────────────────
# STEP 6: Load an existing transcript and index it
# ─────────────────────────────────────────────────────────────

def index_transcript_file(filepath: str, session_id: str, speaker: str = "Unknown"):
    """
    Helper: reads a .txt transcript file and indexes it in ChromaDB.

    Args:
        filepath:   Path to the .txt transcript (Malayalam or English).
        session_id: YouTube video ID used as unique key.
        speaker:    Speaker name for metadata tagging.
    """
    if not os.path.exists(filepath):
        print(f"[RAG] File not found: {filepath}")
        return

    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    print(f"[RAG] Loaded '{filepath}' ({len(text)} chars, {len(text.split())} words)")
    store_session(text, session_id, speaker)


# ─────────────────────────────────────────────────────────────
# CLI demo
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # ── Demo: Index the transcript from the target video ─────
    TRANSCRIPT_PATH = "zQctnW3HRuI_whisper_transcript.txt"
    SESSION_ID      = "zQctnW3HRuI"
    SPEAKER         = "V_S_Sunil_Kumar"

    if os.path.exists(TRANSCRIPT_PATH):
        print(f"\n{'='*60}")
        print("INDEXING TRANSCRIPT")
        print('='*60)
        index_transcript_file(TRANSCRIPT_PATH, SESSION_ID, SPEAKER)
    else:
        print(f"[RAG] Transcript file not found at '{TRANSCRIPT_PATH}'")
        print("      Place a transcript .txt file there and re-run.")

    # ── Demo: Ask questions ───────────────────────────────────
    if collection and embedder:
        doc_count = collection.count()
        if doc_count > 0:
            print(f"\n{'='*60}")
            print(f"RAG Q&A (database has {doc_count} chunks)")
            print('='*60)

            questions = [
                "What topics were discussed in the assembly session?",
                "What did the speaker say about agriculture?",
                "Were there any questions about farmers or farming?",
            ]

            for q in questions:
                print(f"\n❓ Question: {q}")
                print("-" * 60)
                answer = ask_question(q, top_k=3, session_filter=SESSION_ID)
                print(f"💬 Answer: {answer}")
                print("-" * 60)
        else:
            print("[RAG] Database is empty. Index a transcript first.")
