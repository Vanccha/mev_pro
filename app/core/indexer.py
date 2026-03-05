"""
SUBÜ Mevzuat RAG Chatbotu — Index Yönetimi
PDF işleme, ChromaDB/BM25 index oluşturma ve mevcut index'leri yükleme.
"""

import logging
import pickle
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.config import (
    BM25_PATH,
    CHROMA_DIR,
    PDF_FOLDER,
    TYPE_KEYWORDS,
)
from app.core.chunker import detect_bolum, split_by_madde, split_text_to_chunks
from app.core.embeddings import load_embedding_model
from app.core.pdf_parser import convert_to_markdown, extract_document_title, parse_pdf
from app.utils.helpers import (
    detect_faculty_from_filename,
    detect_type_from_filename,
    extract_year_from_text,
)

logger = logging.getLogger(__name__)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                 DOCUMENT PROCESSING                              ║
# ╚══════════════════════════════════════════════════════════════════╝


def process_all_pdfs(
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    """Tüm PDF'leri işler, temizler, markdown'a dönüştürür ve türe göre gruplar."""
    type_docs: Dict[str, List[Dict[str, Any]]] = {}
    if not PDF_FOLDER.exists():
        logger.error(f"PDF klasörü bulunamadı: {PDF_FOLDER}")
        return type_docs

    pdf_files = sorted(PDF_FOLDER.glob("*.pdf"))
    if not pdf_files:
        logger.warning("PDF klasöründe dosya bulunamadı.")
        return type_docs

    for idx, pdf_path in enumerate(pdf_files):
        pct = (idx + 1) / len(pdf_files)
        msg = f"İşleniyor: {pdf_path.name[:60]}..."
        if progress_callback:
            progress_callback(pct, msg)
        logger.info(msg)

        doc_type = detect_type_from_filename(pdf_path.name)
        faculty = detect_faculty_from_filename(pdf_path.name)
        pages = parse_pdf(pdf_path)
        if not pages:
            continue

        full_text = "\n".join(p["text"] for p in pages)
        year = extract_year_from_text(full_text)

        # Belge başlığını içerikten çıkar
        doc_title = extract_document_title(full_text, pdf_path.name)

        # Markdown'a dönüştür
        md_text = convert_to_markdown(full_text)

        # Maddeye göre böl
        madde_chunks = split_by_madde(md_text)

        if len(madde_chunks) <= 1:
            text_chunks = split_text_to_chunks(md_text)
            madde_chunks = [{"text": c, "madde_no": ""} for c in text_chunks]

        for chunk in madde_chunks:
            bolum = detect_bolum(chunk["text"])

            # Chunk'a belge bağlamı ekle (LLM'in hangi belgeden olduğunu anlaması için)
            context_header = f"[Belge: {doc_title}]"
            if bolum:
                context_header += f" [{bolum}]"
            enriched_text = f"{context_header}\n{chunk['text']}"

            doc = {
                "text": enriched_text,
                "metadata": {
                    "source": pdf_path.name,
                    "doc_title": doc_title,
                    "type": doc_type,
                    "madde_no": chunk.get("madde_no", ""),
                    "bolum": bolum,
                    "faculty": faculty,
                    "year": year,
                },
            }
            type_docs.setdefault(doc_type, []).append(doc)

    return type_docs


# ╔══════════════════════════════════════════════════════════════════╗
# ║              CHROMADB VECTORSTORE                                ║
# ╚══════════════════════════════════════════════════════════════════╝


def get_chroma_client():
    """ChromaDB kalıcı client döndürür."""
    import chromadb

    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def build_vector_stores(
    type_docs: Dict[str, List[Dict[str, Any]]],
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Her tür için ChromaDB collection oluşturur ve embedding'leri kaydeder."""
    embed_model = load_embedding_model()
    client = get_chroma_client()
    collections: Dict[str, Any] = {}
    total = sum(len(docs) for docs in type_docs.values())
    done = 0

    for doc_type, docs in type_docs.items():
        col_name = re.sub(r"[^a-zA-Z0-9_]", "_", doc_type)[:60]
        col_name = f"mevzuat_{col_name}"
        try:
            client.delete_collection(col_name)
        except Exception:
            pass
        collection = client.get_or_create_collection(
            name=col_name, metadata={"hnsw:space": "cosine"}
        )

        batch_size = 8  # CPU-optimized batch size
        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            texts = [d['text'] for d in batch]
            import torch

            with torch.no_grad():
                embeddings = embed_model.encode(
                    texts, normalize_embeddings=True, show_progress_bar=False
                ).tolist()
            ids = [f"{col_name}_{i + j}" for j in range(len(batch))]
            metadatas = [d["metadata"] for d in batch]
            collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=[d["text"] for d in batch],
                metadatas=metadatas,
            )
            done += len(batch)
            if progress_callback:
                progress_callback(done / total, f"Embedding: {done}/{total}")

        collections[doc_type] = collection

    return collections


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    BM25 INDEX                                    ║
# ╚══════════════════════════════════════════════════════════════════╝


def build_bm25_index(type_docs: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """Her tür için BM25 index oluşturur ve pickle ile kaydeder."""
    from rank_bm25 import BM25Okapi

    bm25_indices: Dict[str, Any] = {}

    for doc_type, docs in type_docs.items():
        texts = [d["text"] for d in docs]
        tokenized = [t.lower().split() for t in texts]
        bm25 = BM25Okapi(tokenized)
        bm25_indices[doc_type] = {"bm25": bm25, "docs": docs, "texts": texts}

    with open(BM25_PATH, "wb") as f:
        pickle.dump(bm25_indices, f)

    return bm25_indices


def load_bm25_index() -> Optional[Dict[str, Any]]:
    """Kaydedilmiş BM25 index'ini yükler."""
    if BM25_PATH.exists():
        try:
            with open(BM25_PATH, "rb") as f:
                return pickle.load(f)
        except Exception:
            return None
    return None


# ╔══════════════════════════════════════════════════════════════════╗
# ║                 INDEX LOADING                                    ║
# ╚══════════════════════════════════════════════════════════════════╝


def load_existing_indices() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Mevcut ChromaDB collection'ları ve BM25 index'ini yükler."""
    import chromadb

    collections: Dict[str, Any] = {}
    client = get_chroma_client()

    try:
        existing = client.list_collections()
        for col in existing:
            col_name = col if isinstance(col, str) else (col.name if hasattr(col, "name") else str(col))
            if col_name.startswith("mevzuat_"):
                suffix = col_name[len("mevzuat_"):]
                matched = False
                for original_type in TYPE_KEYWORDS:
                    normalized = re.sub(r"[^a-zA-Z0-9_]", "_", original_type)[:60]
                    if normalized == suffix:
                        collection_obj = client.get_collection(col_name)
                        collections[original_type] = collection_obj
                        matched = True
                        logger.info(f"Collection eşleşti: {col_name} -> {original_type}")
                        break
                if not matched:
                    collection_obj = client.get_collection(col_name)
                    collections[suffix] = collection_obj
                    logger.info(f"Collection (eşleşmedi): {col_name} -> {suffix}")
    except Exception as e:
        logger.warning(f"Collection yükleme hatası: {e}")
        return None, None

    bm25_indices = load_bm25_index()
    if bm25_indices:
        logger.info(f"BM25 keys: {list(bm25_indices.keys())}")
    logger.info(f"Collection keys: {list(collections.keys())}")

    if collections and bm25_indices:
        return collections, bm25_indices
    return None, None
