"""
SUBÜ Mevzuat RAG Chatbotu — Embedding Modeli
BAAI/bge-m3 embedding modeli yükleme (singleton pattern).
"""

import logging
import os

from app.config import EMBEDDING_MODEL_NAME

logger = logging.getLogger(__name__)

_embedding_model = None


def load_embedding_model():
    """BAAI/bge-m3 embedding modelini yükler (singleton). GPU varsa CUDA kullanır."""
    global _embedding_model
    if _embedding_model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        if device == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 4))
        logger.info(f"Embedding modeli yüklendi: {EMBEDDING_MODEL_NAME} (device={device})")
    return _embedding_model
