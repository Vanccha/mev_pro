"""
SUBÜ Mevzuat RAG Chatbotu — LLM Modülü
Query rewriting (cache destekli) ve Ollama ile asenkron cevap üretimi.
"""

import json
import logging
from typing import Any, Dict, List

import httpx

from app.config import (
    LLM_MODEL,
    OLLAMA_BASE_URL,
    QUERY_CACHE_PATH,
    SYSTEM_PROMPT,
)

logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                  QUERY REWRITING & CACHE                         ║
# ╚══════════════════════════════════════════════════════════════════╝


def load_query_cache() -> Dict[str, str]:
    """Kaydedilmiş query cache'ini yükler."""
    if QUERY_CACHE_PATH.exists():
        try:
            return json.loads(QUERY_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_query_cache(cache: Dict[str, str]) -> None:
    """Query cache'ini diske kaydeder."""
    QUERY_CACHE_PATH.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )


async def rewrite_query(query: str, client: httpx.AsyncClient) -> str:
    """Kısa sorguları Ollama ile genişletir. Cache kullanır."""
    if len(query.split()) >= 5:
        return query  # Yeterince uzun, genişletme gerek yok

    cache = load_query_cache()
    if query in cache:
        logger.info(f"Query cache hit: '{query}' -> '{cache[query]}'")
        return cache[query]

    prompt = (
        "Aşağıdaki kısa soruyu, anlamını koruyarak daha detaylı ve aranabilir "
        "bir cümleye genişlet. Sadece genişletilmiş cümleyi yaz, başka açıklama ekleme.\n\n"
        f"Soru: {query}\n\nGenişletilmiş:"
    )

    try:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {"num_ctx": 256, "temperature": 0.3},
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        rewritten = resp.json().get("response", "").strip()
        if rewritten and len(rewritten) > len(query):
            # Orijinal kelimelerin korunup korunmadığını kontrol et
            original_words = set(query.lower().split())
            rewritten_words = set(rewritten.lower().split())
            overlap = len(original_words & rewritten_words)
            if overlap >= max(1, len(original_words) * 0.5):
                cache[query] = rewritten
                save_query_cache(cache)
                logger.info(f"Query rewritten: '{query}' -> '{rewritten}'")
                return rewritten
            else:
                logger.info(f"Query rewrite reddedildi (keyword kaybı): '{query}' -> '{rewritten}'")
    except Exception as e:
        logger.warning(f"Query rewrite hatası: {e}")

    return query


# ╔══════════════════════════════════════════════════════════════════╗
# ║                      LLM CEVAP ÜRETİMİ                          ║
# ╚══════════════════════════════════════════════════════════════════╝


async def generate_answer_async(
    query: str,
    context_chunks: List[Dict[str, Any]],
    client: httpx.AsyncClient,
) -> str:
    """Bağlam parçalarından Ollama ile asenkron cevap üretir."""
    if not context_chunks:
        return "Bu konuda mevzuatlarda bilgi bulunamadı, ilgili birime danışınız."

    context_parts: List[str] = []
    for i, chunk in enumerate(context_chunks, 1):
        meta = chunk.get("metadata", {})
        header = f"[Kaynak {i}: {meta.get('source', '?')} | {meta.get('type', '')} | {meta.get('madde_no', '')}]"
        context_parts.append(f"{header}\n{chunk['text'][:2000]}")

    context_text = "\n\n---\n\n".join(context_parts)
    prompt = f"""{SYSTEM_PROMPT}

KAYNAKLAR:
{context_text}

SORU: {query}

CEVAP:"""

    try:
        resp = await client.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_ctx": 8192,
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "num_gpu": -1,
                },
            },
            timeout=300.0,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        logger.error(f"LLM cevap hatası: {e}")
        return f"Cevap üretilirken hata oluştu: {e}"
