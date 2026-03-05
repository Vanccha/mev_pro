"""
SUBÜ Mevzuat RAG Chatbotu — FastAPI Uygulaması
Uygulama oluşturma, lifespan yönetimi, middleware ve static file serving.
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import state
from app.core.embeddings import load_embedding_model
from app.core.indexer import load_existing_indices
from app.core.reranker import load_reranker
from app.routes import router

logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    LIFESPAN                                      ║
# ╚══════════════════════════════════════════════════════════════════╝


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Uygulama başlatma ve kapatma lifecycle."""
    logger.info("🚀 Sunucu başlatılıyor...")

    # HTTP client for Ollama calls
    state.http_client = httpx.AsyncClient(timeout=300.0)

    # Preload embedding model
    logger.info("📦 Embedding modeli yükleniyor...")
    load_embedding_model()
    logger.info("✅ Embedding modeli hazır.")

    # Preload reranker model
    logger.info("📦 Reranker modeli yükleniyor...")
    load_reranker()
    logger.info("✅ Reranker modeli hazır.")

    # Load existing indices if available
    logger.info("💾 Mevcut indeksler yükleniyor...")
    collections, bm25_indices = load_existing_indices()
    if collections and bm25_indices:
        state.app_state["collections"] = collections
        state.app_state["bm25_indices"] = bm25_indices
        state.app_state["db_ready"] = True
        logger.info(f"✅ {len(collections)} indeks yüklendi.")
    else:
        logger.warning("⚠️ Veritabanı bulunamadı. /api/rebuild ile oluşturun.")

    yield

    # Cleanup
    if state.http_client:
        await state.http_client.aclose()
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

# API route'larını ekle
app.include_router(router)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    STATIC FILES & FRONTEND                       ║
# ╚══════════════════════════════════════════════════════════════════╝

STATIC_DIR = Path(__file__).parent.parent / "static"
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def serve_frontend():
    """Ana sayfa — chat arayüzü."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "SUBÜ Mevzuat RAG API — /docs adresinden API dokümantasyonuna ulaşabilirsiniz."}
