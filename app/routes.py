"""
SUBÜ Mevzuat RAG Chatbotu — API Endpoint'leri
FastAPI route tanımları: chat, health, rebuild, pdf-status.
"""

import asyncio
import logging
import time
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

from app.config import (
    EMBEDDING_MODEL_NAME,
    LLM_MODEL,
    PDF_FOLDER,
)
from app.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    RebuildResponse,
    SourceInfo,
)

# Bu değerler main.py'deki app_state ile paylaşılır (lifespan'de set edilir)
from app import state

from app.core.indexer import (
    build_bm25_index,
    build_vector_stores,
    process_all_pdfs,
)
from app.core.llm import generate_answer_async, rewrite_query
from app.core.reranker import rerank_results
from app.core.router import route_and_search
from app.utils.helpers import (
    check_ollama_connection,
    compute_pdf_hashes,
    detect_pdf_changes,
    save_hashes,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    ENDPOINTS                                     ║
# ╚══════════════════════════════════════════════════════════════════╝


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Sistem sağlık kontrolü."""
    ollama_ok, ollama_msg = check_ollama_connection()
    pdf_count = len(list(PDF_FOLDER.glob("*.pdf"))) if PDF_FOLDER.exists() else 0
    col_count = len(state.app_state["collections"]) if state.app_state["collections"] else 0

    return HealthResponse(
        status="healthy" if ollama_ok and state.app_state["db_ready"] else "degraded",
        ollama_ok=ollama_ok,
        ollama_message=ollama_msg,
        db_ready=state.app_state["db_ready"],
        collection_count=col_count,
        pdf_count=pdf_count,
        pdf_folder=str(PDF_FOLDER),
        llm_model=LLM_MODEL,
        embedding_model=EMBEDDING_MODEL_NAME,
        max_concurrent_llm=state.MAX_CONCURRENT_LLM,
    )


@router.get("/rebuild-progress")
async def get_rebuild_progress():
    """Rebuild ilerleme durumunu döndürür."""
    return state.rebuild_progress


@router.post("/rebuild", response_model=RebuildResponse)
async def rebuild_database():
    """Veritabanını sıfırdan yeniden oluşturur."""
    if state.app_state["rebuild_in_progress"]:
        raise HTTPException(status_code=409, detail="Rebuild zaten devam ediyor.")

    state.app_state["rebuild_in_progress"] = True
    state.rebuild_progress["stage"] = "pdf"
    state.rebuild_progress["percent"] = 0
    state.rebuild_progress["detail"] = "PDF'ler okunuyor..."

    def pdf_progress(pct, msg):
        state.rebuild_progress["percent"] = int(pct * 50)  # PDF = 0-50%
        state.rebuild_progress["detail"] = msg

    def embed_progress(pct, msg):
        state.rebuild_progress["percent"] = 50 + int(pct * 50)  # Embed = 50-100%
        state.rebuild_progress["detail"] = msg

    try:
        start = time.time()

        loop = asyncio.get_event_loop()
        type_docs = await loop.run_in_executor(None, process_all_pdfs, pdf_progress)

        if not type_docs:
            state.rebuild_progress["stage"] = ""
            state.rebuild_progress["percent"] = 0
            state.rebuild_progress["detail"] = ""
            return RebuildResponse(
                success=False,
                message="Hiç PDF işlenemedi. PDF klasörünü kontrol edin.",
            )

        total_chunks = sum(len(v) for v in type_docs.values())

        state.rebuild_progress["stage"] = "embedding"
        state.rebuild_progress["detail"] = "Embedding'ler hesaplanıyor..."

        collections = await loop.run_in_executor(None, build_vector_stores, type_docs, embed_progress)
        bm25_indices = await loop.run_in_executor(None, build_bm25_index, type_docs)

        await loop.run_in_executor(None, save_hashes, compute_pdf_hashes())

        state.app_state["collections"] = collections
        state.app_state["bm25_indices"] = bm25_indices
        state.app_state["db_ready"] = True

        elapsed = time.time() - start
        state.rebuild_progress["stage"] = "done"
        state.rebuild_progress["percent"] = 100
        state.rebuild_progress["detail"] = f"Tamamlandı — {elapsed:.1f}s"
        logger.info(f"✅ Rebuild tamamlandı: {len(collections)} tür, {total_chunks} chunk, {elapsed:.1f}s")

        return RebuildResponse(
            success=True,
            message="Veritabanı başarıyla oluşturuldu.",
            type_count=len(collections),
            total_chunks=total_chunks,
            elapsed_seconds=round(elapsed, 1),
        )
    except Exception as e:
        logger.error(f"Rebuild hatası: {e}")
        state.rebuild_progress["stage"] = "error"
        state.rebuild_progress["detail"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        state.app_state["rebuild_in_progress"] = False


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Ana chat endpoint'i — hybrid search + LLM cevap üretimi."""
    if not state.app_state["db_ready"]:
        raise HTTPException(
            status_code=503,
            detail="Veritabanı hazır değil. Önce /api/rebuild çağırın.",
        )

    start = time.time()
    debug_data: Dict[str, Any] = {}

    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Boş mesaj gönderilemez.")

    # Query rewriting (kısa sorguları genişlet)
    original_query = query
    query = await rewrite_query(query, state.http_client)

    # Route & search (CPU-bound, run in thread pool)
    loop = asyncio.get_event_loop()
    results, routed_to = await loop.run_in_executor(
        None,
        route_and_search,
        query,
        state.app_state["collections"],
        state.app_state["bm25_indices"],
        request.top_k,
        request.similarity_threshold,
    )

    # Rerank results
    results = await loop.run_in_executor(None, rerank_results, query, results)

    if request.debug:
        debug_data["original_query"] = original_query
        debug_data["rewritten_query"] = query
        debug_data["routed_to"] = routed_to
        debug_data["result_count"] = len(results)
        debug_data["results_preview"] = [
            {
                "text": r["text"][:100],
                "source": r.get("metadata", {}).get("source", "?"),
                "rrf_score": round(r.get("rrf_score", 0), 4),
            }
            for r in results[:8]
        ]

    # LLM call (async, semaphore-gated)
    async with state.llm_semaphore:
        answer = await generate_answer_async(query, results, state.http_client)

    elapsed_ms = int((time.time() - start) * 1000)

    # Build source list
    sources: List[SourceInfo] = []
    seen = set()
    for r in results:
        meta = r.get("metadata", {})
        key = f"{meta.get('source', '')}|{meta.get('madde_no', '')}"
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            SourceInfo(
                source=meta.get("source", ""),
                type=meta.get("type", ""),
                madde_no=meta.get("madde_no", ""),
                bolum=meta.get("bolum", ""),
                faculty=meta.get("faculty", ""),
                score=round(r.get("rrf_score", 0), 4),
            )
        )

    if request.debug:
        debug_data["elapsed_ms"] = elapsed_ms

    return ChatResponse(
        answer=answer,
        sources=sources,
        debug=debug_data if request.debug else None,
        elapsed_ms=elapsed_ms,
    )


@router.get("/pdf-status")
async def pdf_status():
    """PDF değişiklik durumunu kontrol eder."""
    has_changes, added, removed = detect_pdf_changes()
    pdf_count = len(list(PDF_FOLDER.glob("*.pdf"))) if PDF_FOLDER.exists() else 0
    return {
        "pdf_count": pdf_count,
        "has_changes": has_changes,
        "added_or_modified": added,
        "removed": removed,
    }
