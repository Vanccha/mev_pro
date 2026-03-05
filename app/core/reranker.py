"""
SUBÜ Mevzuat RAG Chatbotu — Reranker
CrossEncoder ile arama sonuçlarını yeniden skorlama.
"""

import logging
from typing import Any, Dict, List

from app.config import RERANKER_MODEL_NAME

logger = logging.getLogger(__name__)

_reranker_model = None


def load_reranker():
    """BAAI/bge-reranker-v2-m3 modelini singleton olarak yükler. GPU varsa CUDA kullanır."""
    global _reranker_model
    if _reranker_model is None:
        import torch
        from sentence_transformers import CrossEncoder

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _reranker_model = CrossEncoder(RERANKER_MODEL_NAME, max_length=512, device=device)
        logger.info(f"Reranker modeli yüklendi: {RERANKER_MODEL_NAME} (device={device})")
    return _reranker_model


def rerank_results(
    query: str, results: List[Dict[str, Any]], top_n: int = 5, min_score: float = -5.0
) -> List[Dict[str, Any]]:
    """CrossEncoder ile sonuçları yeniden skorlayıp en iyi top_n'i döndürür.
    min_score altındaki alakasız sonuçlar filtrelenir.
    """
    if not results:
        return results
    reranker = load_reranker()
    pairs = [(query, r["text"][:1000]) for r in results]
    scores = reranker.predict(pairs)
    for i, r in enumerate(results):
        r["rerank_score"] = float(scores[i])
    reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
    # Alakasız sonuçları filtrele
    reranked = [r for r in reranked if r["rerank_score"] > min_score]
    logger.info(f"Rerank: {len(results)} sonuç → {len(reranked)} geçti (threshold={min_score}) → top {top_n}")
    return reranked[:top_n]
