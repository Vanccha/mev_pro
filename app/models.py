"""
SUBÜ Mevzuat RAG Chatbotu — Pydantic Request/Response Modelleri
API endpoint'leri için veri doğrulama ve serileştirme.
"""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel

from app.config import DEFAULT_SIMILARITY_THRESHOLD, RETRIEVAL_TOP_K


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
