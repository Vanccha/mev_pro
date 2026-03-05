"""
SUBÜ Mevzuat RAG Chatbotu — Arama Motoru
Vector search, BM25 search, ve Hybrid search (RRF fusion).
"""

from typing import Any, Dict, List

from app.config import RETRIEVAL_TOP_K
from app.core.embeddings import load_embedding_model


def vector_search(
    query: str,
    collection: Any,
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """ChromaDB üzerinde vektör araması yapar."""
    embed_model = load_embedding_model()
    q_emb = embed_model.encode(
        [query], normalize_embeddings=True
    ).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits: List[Dict[str, Any]] = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            dist = results["distances"][0][i] if results["distances"] else 0
            score = 1 - dist
            if threshold > 0 and score < threshold:
                continue
            hits.append(
                {
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": score,
                    "source": "vector",
                }
            )
    return hits


def bm25_search(
    query: str,
    bm25_data: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
) -> List[Dict[str, Any]]:
    """BM25 ile anahtar kelime araması yapar."""
    bm25 = bm25_data["bm25"]
    docs = bm25_data["docs"]
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits: List[Dict[str, Any]] = []
    for idx in top_indices:
        if scores[idx] > 0:
            hits.append(
                {
                    "text": docs[idx]["text"],
                    "metadata": docs[idx]["metadata"],
                    "score": float(scores[idx]),
                    "source": "bm25",
                }
            )
    return hits


def hybrid_search(
    query: str,
    collection: Any,
    bm25_data: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """Vektör ve BM25 sonuçlarını birleştirir (reciprocal rank fusion)."""
    vec_results = vector_search(query, collection, top_k, threshold)
    bm25_results = bm25_search(query, bm25_data, top_k)

    scored: Dict[str, Dict[str, Any]] = {}
    k = 60

    for rank, hit in enumerate(vec_results):
        key = hit["text"][:200]
        rrf = 1.0 / (k + rank + 1)
        if key in scored:
            scored[key]["rrf_score"] += rrf
        else:
            scored[key] = {**hit, "rrf_score": rrf}

    for rank, hit in enumerate(bm25_results):
        key = hit["text"][:200]
        rrf = 1.0 / (k + rank + 1)
        if key in scored:
            scored[key]["rrf_score"] += rrf
        else:
            scored[key] = {**hit, "rrf_score": rrf}

    fused = sorted(scored.values(), key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]
