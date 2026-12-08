import json
import os
from pathlib import Path
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Loaded once at startup (384-dimensional embeddings)
embedder = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_pages(
    pages: list[dict], chunk_words: int = 180, overlap_words: int = 35
) -> list[dict]:
    """Splits each page into overlapping word-window chunks while keeping page metadata."""
    chunks = []
    step = max(1, chunk_words - overlap_words)

    for page_obj in pages:
        words = page_obj["text"].split()
        page_num = page_obj["page"]

        for start in range(0, len(words), step):
            window = words[start : start + chunk_words]
            if not window:
                break
            chunks.append({
                "page": page_num,
                "text": " ".join(window),
            })
            if start + chunk_words >= len(words):
                break

    return chunks


def build_and_save_index(doc_id: str, pages: list[dict]) -> int:
    """Chunks pages, computes L2-normalized embeddings, and saves FAISS + metadata."""
    chunks = chunk_pages(pages)
    if not chunks:
        raise ValueError("No extractable text found in PDF.")

    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, convert_to_numpy=True).astype("float32")

    # Normalize vectors so Inner Product (IndexFlatIP) equals Cosine Similarity
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(DATA_DIR / f"{doc_id}.faiss"))
    with open(DATA_DIR / f"{doc_id}_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    return len(chunks)


def search_index(doc_id: str, query: str, top_k: int = 4) -> list[dict]:
    """Embeds a query and returns the top-k most similar chunks with page numbers."""
    index_path = DATA_DIR / f"{doc_id}.faiss"
    chunks_path = DATA_DIR / f"{doc_id}_chunks.json"

    if not index_path.exists() or not chunks_path.exists():
        raise FileNotFoundError(f"Index not found for doc_id={doc_id}")

    index = faiss.read_index(str(index_path))
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    q_vec = embedder.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(q_vec)

    scores, indices = index.search(q_vec, min(top_k, len(chunks)))

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            continue
        results.append({
            "page": chunks[idx]["page"],
            "score": round(float(score), 4),
            "text": chunks[idx]["text"],
        })

    return results