"""
SUBÜ Mevzuat RAG Chatbotu — FastAPI Backend
Production-grade serving layer for 100 concurrent users.
"""

import asyncio
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag_engine import (
    OLLAMA_BASE_URL,
    LLM_MODEL,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_TOP_K,
    DEFAULT_SIMILARITY_THRESHOLD,
    PDF_FOLDER,
    CHROMA_DIR,
    BM25_PATH,
    check_ollama_connection,
    compute_pdf_hashes,
    detect_pdf_changes,
    load_embedding_model,
    load_existing_indices,
    process_all_pdfs,
    build_vector_stores,
    build_bm25_index,
    save_hashes,
    route_and_search,
    generate_answer_async,
)

logger = logging.getLogger(__name__)

# ╔══════════════════════════════════════════════════════════════════╗
# ║                    CONCURRENCY CONFIG                            ║
# ╚══════════════════════════════════════════════════════════════════╝

MAX_CONCURRENT_LLM = int(os.getenv("MAX_CONCURRENT_LLM", "4"))
llm_semaphore = asyncio.Semaphore(MAX_CONCURRENT_LLM)
http_client: Optional[httpx.AsyncClient] = None

# ╔══════════════════════════════════════════════════════════════════╗
# ║                    SHARED STATE                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

app_state: Dict[str, Any] = {
    "collections": None,
    "bm25_indices": None,
    "db_ready": False,
    "rebuild_in_progress": False,
}

rebuild_progress: Dict[str, Any] = {
    "stage": "",
    "percent": 0,
    "detail": "",
}


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    LIFESPAN                                      ║
# ╚══════════════════════════════════════════════════════════════════╝


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlatma ve kapatma lifecycle."""
    global http_client
    logger.info("🚀 Sunucu başlatılıyor...")

    # HTTP client for Ollama calls
    http_client = httpx.AsyncClient(timeout=300.0)

    # Preload embedding model
    logger.info("📦 Embedding modeli yükleniyor...")
    load_embedding_model()
    logger.info("✅ Embedding modeli hazır.")

    # Load existing indices if available
    logger.info("💾 Mevcut indeksler yükleniyor...")
    collections, bm25_indices = load_existing_indices()
    if collections and bm25_indices:
        app_state["collections"] = collections
        app_state["bm25_indices"] = bm25_indices
        app_state["db_ready"] = True
        logger.info(f"✅ {len(collections)} indeks yüklendi.")
    else:
        logger.warning("⚠️ Veritabanı bulunamadı. /api/rebuild ile oluşturun.")

    yield

    # Cleanup
    if http_client:
        await http_client.aclose()
    logger.info("👋 Sunucu kapatıldı.")


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    FASTAPI APP                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

app = FastAPI(
    title="SUBÜ Mevzuat RAG Chatbotu",
    description="Sakarya Uygulamalı Bilimler Üniversitesi mevzuat soru-cevap API",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    REQUEST / RESPONSE MODELS                     ║
# ╚══════════════════════════════════════════════════════════════════╝


class ChatRequest(BaseModel):
    message: str
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    top_k: int = RETRIEVAL_TOP_K
    debug: bool = False


class SourceInfo(BaseModel):
    source: str = ""
    type: str = ""
    madde_no: str = ""
    bolum: str = ""
    faculty: str = ""
    score: float = 0.0


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    debug: Optional[Dict[str, Any]] = None
    elapsed_ms: int = 0


class HealthResponse(BaseModel):
    status: str
    ollama_ok: bool
    ollama_message: str
    db_ready: bool
    collection_count: int
    pdf_count: int
    pdf_folder: str
    llm_model: str
    embedding_model: str
    max_concurrent_llm: int


class RebuildResponse(BaseModel):
    success: bool
    message: str
    type_count: int = 0
    total_chunks: int = 0
    elapsed_seconds: float = 0.0


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    ENDPOINTS                                     ║
# ╚══════════════════════════════════════════════════════════════════╝


@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Sistem sağlık kontrolü."""
    ollama_ok, ollama_msg = check_ollama_connection()
    pdf_count = len(list(PDF_FOLDER.glob("*.pdf"))) if PDF_FOLDER.exists() else 0
    col_count = len(app_state["collections"]) if app_state["collections"] else 0

    return HealthResponse(
        status="healthy" if ollama_ok and app_state["db_ready"] else "degraded",
        ollama_ok=ollama_ok,
        ollama_message=ollama_msg,
        db_ready=app_state["db_ready"],
        collection_count=col_count,
        pdf_count=pdf_count,
        pdf_folder=str(PDF_FOLDER),
        llm_model=LLM_MODEL,
        embedding_model=EMBEDDING_MODEL_NAME,
        max_concurrent_llm=MAX_CONCURRENT_LLM,
    )


@app.get("/api/rebuild-progress")
async def get_rebuild_progress():
    """Rebuild ilerleme durumunu döndürür."""
    return rebuild_progress


@app.post("/api/rebuild", response_model=RebuildResponse)
async def rebuild_database():
    """Veritabanını sıfırdan yeniden oluşturur."""
    if app_state["rebuild_in_progress"]:
        raise HTTPException(status_code=409, detail="Rebuild zaten devam ediyor.")

    app_state["rebuild_in_progress"] = True
    rebuild_progress["stage"] = "pdf"
    rebuild_progress["percent"] = 0
    rebuild_progress["detail"] = "PDF'ler okunuyor..."

    def pdf_progress(pct, msg):
        rebuild_progress["percent"] = int(pct * 50)  # PDF = 0-50%
        rebuild_progress["detail"] = msg

    def embed_progress(pct, msg):
        rebuild_progress["percent"] = 50 + int(pct * 50)  # Embed = 50-100%
        rebuild_progress["detail"] = msg

    try:
        start = time.time()

        loop = asyncio.get_event_loop()
        type_docs = await loop.run_in_executor(None, process_all_pdfs, pdf_progress)

        if not type_docs:
            rebuild_progress["stage"] = ""
            rebuild_progress["percent"] = 0
            rebuild_progress["detail"] = ""
            return RebuildResponse(
                success=False,
                message="Hiç PDF işlenemedi. PDF klasörünü kontrol edin.",
            )

        total_chunks = sum(len(v) for v in type_docs.values())

        rebuild_progress["stage"] = "embedding"
        rebuild_progress["detail"] = "Embedding'ler hesaplanıyor..."

        collections = await loop.run_in_executor(None, build_vector_stores, type_docs, embed_progress)
        bm25_indices = await loop.run_in_executor(None, build_bm25_index, type_docs)

        await loop.run_in_executor(None, save_hashes, compute_pdf_hashes())

        app_state["collections"] = collections
        app_state["bm25_indices"] = bm25_indices
        app_state["db_ready"] = True

        elapsed = time.time() - start
        rebuild_progress["stage"] = "done"
        rebuild_progress["percent"] = 100
        rebuild_progress["detail"] = f"Tamamlandı — {elapsed:.1f}s"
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
        rebuild_progress["stage"] = "error"
        rebuild_progress["detail"] = str(e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        app_state["rebuild_in_progress"] = False


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Ana chat endpoint'i — hybrid search + LLM cevap üretimi."""
    if not app_state["db_ready"]:
        raise HTTPException(
            status_code=503,
            detail="Veritabanı hazır değil. Önce /api/rebuild çağırın.",
        )

    start = time.time()
    debug_data: Dict[str, Any] = {}

    query = request.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Boş mesaj gönderilemez.")

    # Route & search (CPU-bound, run in thread pool)
    loop = asyncio.get_event_loop()
    results, routed_to = await loop.run_in_executor(
        None,
        route_and_search,
        query,
        app_state["collections"],
        app_state["bm25_indices"],
        request.top_k,
        request.similarity_threshold,
    )

    if request.debug:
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
    async with llm_semaphore:
        answer = await generate_answer_async(query, results, http_client)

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


@app.get("/api/pdf-status")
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


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    STATIC FILES                                  ║
# ╚══════════════════════════════════════════════════════════════════╝

STATIC_DIR = Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    """Ana sayfa — chat arayüzü."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "SUBÜ Mevzuat RAG API — /docs adresinden API dokümantasyonuna ulaşabilirsiniz."}


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    ENTRY POINT                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        workers=int(os.getenv("WORKERS", "4")),
        log_level="info",
    )
