"""
SUBÜ Mevzuat RAG Chatbotu — Paylaşılan Durum (Shared State)
Uygulama genelinde paylaşılan state, semaphore ve HTTP client.
"""

import asyncio
import os
from typing import Any, Dict, Optional

import httpx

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
