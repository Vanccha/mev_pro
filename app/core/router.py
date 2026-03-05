"""
SUBÜ Mevzuat RAG Chatbotu — Query Router
Sorgu türü tespiti ve doğru index'e yönlendirme.
"""

from typing import Any, Dict, List, Optional, Tuple

from app.config import RETRIEVAL_TOP_K, TYPE_KEYWORDS
from app.core.search import hybrid_search


def detect_query_type(query: str) -> Optional[str]:
    """Sorgudan hangi yönerge türüne ait olduğunu tespit eder.
    En uzun keyword eşleşmesini kullanarak öncelik çakışmasını önler
    (ör: 'yüksek lisans' → Lisansüstü, 'lisans' → Lisans).
    """
    lower = query.lower()
    best_match: Optional[str] = None
    best_len = 0
    for type_name, keywords in TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in lower and len(kw) > best_len:
                best_match = type_name
                best_len = len(kw)
    return best_match


def route_and_search(
    query: str,
    collections: Dict[str, Any],
    bm25_indices: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """Sorguyu doğru index'e yönlendirir ve arama yapar."""
    detected_type = detect_query_type(query)

    if detected_type and detected_type in collections and detected_type in bm25_indices:
        results = hybrid_search(
            query, collections[detected_type], bm25_indices[detected_type], top_k, threshold
        )
        return results, detected_type

    all_results: List[Dict[str, Any]] = []
    for doc_type in collections:
        if doc_type in bm25_indices:
            hits = hybrid_search(
                query, collections[doc_type], bm25_indices[doc_type], top_k // 2, threshold
            )
            all_results.extend(hits)

    all_results.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
    return all_results[:top_k], "Tüm İndeksler"
