"""The retrieval half of RAG: chunk -> embed -> store -> search. No LLM calls in this file, so it costs $0.

Embeddings run locally with fastembed (BAAI/bge-small-en-v1.5, 384 dims, ~70 MB one-time download).
Anthropic has no embedding model; in production you'd likely use a hosted one (e.g. Voyage AI) instead.
"""
import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
HERE = Path(__file__).parent
INDEX_DIR = HERE / "index"

_embedder = None


def embedder():
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding  # imported lazily: loading the model takes a second or two
        _embedder = TextEmbedding(EMBED_MODEL, cache_dir=str(HERE / ".models"))
    return _embedder


# ---------- 1. Chunking ----------

def chunk_by_section(path: Path) -> list[dict]:
    """One chunk per '## ' section, with the doc title glued on top so the chunk makes sense alone."""
    text = path.read_text(encoding="utf-8")
    title = text.splitlines()[0].lstrip("# ").strip()
    chunks = []
    for part in re.split(r"^## ", text, flags=re.M)[1:]:
        heading, _, body = part.partition("\n")
        slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
        chunks.append({
            "id": f"{path.name}#{slug}",
            "source": path.name,
            "text": f"{title} > {heading.strip()}\n{body.strip()}",
        })
    return chunks


def chunk_fixed(path: Path, size: int = 40) -> list[dict]:
    """The naive way: every `size` words, ignoring headings and sentences. Here to show what breaks."""
    words = path.read_text(encoding="utf-8").replace("#", "").split()
    return [
        {"id": f"{path.name}@{i // size}", "source": path.name, "text": " ".join(words[i:i + size])}
        for i in range(0, len(words), size)
    ]


def load_chunks(strategy: str) -> list[dict]:
    fn = chunk_by_section if strategy == "section" else chunk_fixed
    return [c for p in sorted((HERE / "policies").glob("*.md")) for c in fn(p)]


# ---------- 2. Embed + store (our "vector DB" is a numpy matrix and a JSON file) ----------

def build_index(strategy: str) -> None:
    chunks = load_chunks(strategy)
    vecs = np.array(list(embedder().passage_embed([c["text"] for c in chunks])), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)  # unit length, so dot product == cosine similarity
    INDEX_DIR.mkdir(exist_ok=True)
    np.save(INDEX_DIR / f"{strategy}.npy", vecs)
    (INDEX_DIR / f"{strategy}.json").write_text(json.dumps(chunks, indent=1, ensure_ascii=False))
    print(f"indexed {len(chunks)} chunks ({strategy}) -> {vecs.shape[0]} x {vecs.shape[1]} matrix")


def load_index(strategy: str) -> tuple[list[dict], np.ndarray]:
    if not (INDEX_DIR / f"{strategy}.npy").exists():
        build_index(strategy)
    chunks = json.loads((INDEX_DIR / f"{strategy}.json").read_text())
    return chunks, np.load(INDEX_DIR / f"{strategy}.npy")


# ---------- 3. Search ----------

def vector_search(query: str, chunks, vecs, k: int) -> list[tuple[dict, float]]:
    q = np.array(next(iter(embedder().query_embed([query]))), dtype=np.float32)  # query_embed adds bge's query prefix
    q /= np.linalg.norm(q)
    scores = vecs @ q                      # one matrix-vector product = brute-force nearest neighbours
    top = np.argsort(-scores)[:k]
    return [(chunks[i], float(scores[i])) for i in top]


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9₹,]+", text.lower())


def keyword_search(query: str, chunks, k: int) -> list[tuple[dict, float]]:
    """BM25, the classic search-engine score: rare words that appear in a chunk count the most."""
    docs = [_tokens(c["text"]) for c in chunks]
    avg_len = sum(map(len, docs)) / len(docs)
    df = Counter(t for d in docs for t in set(d))
    n, k1, b = len(docs), 1.5, 0.75
    scored = []
    for c, d in zip(chunks, docs):
        tf = Counter(d)
        s = sum(
            math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (k1 + 1)
            / (tf[t] + k1 * (1 - b + b * len(d) / avg_len))
            for t in set(_tokens(query)) if t in tf
        )
        scored.append((c, s))
    return sorted(scored, key=lambda x: -x[1])[:k]


def hybrid_search(query: str, chunks, vecs, k: int) -> list[tuple[dict, float]]:
    """Reciprocal Rank Fusion: merge two ranked lists by rank, not by score (the scores aren't comparable)."""
    fused: dict[str, float] = {}
    by_id = {c["id"]: c for c in chunks}
    for results in (vector_search(query, chunks, vecs, 20), keyword_search(query, chunks, 20)):
        for rank, (c, _) in enumerate(results):
            fused[c["id"]] = fused.get(c["id"], 0) + 1 / (60 + rank)
    top = sorted(fused.items(), key=lambda x: -x[1])[:k]
    return [(by_id[i], s) for i, s in top]


def search(query: str, strategy: str, method: str, k: int) -> list[tuple[dict, float]]:
    chunks, vecs = load_index(strategy)
    if method == "vector":
        return vector_search(query, chunks, vecs, k)
    if method == "keyword":
        return keyword_search(query, chunks, k)
    return hybrid_search(query, chunks, vecs, k)
