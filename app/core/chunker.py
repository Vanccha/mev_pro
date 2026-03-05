"""
SUBÜ Mevzuat RAG Chatbotu — Metin Bölme (Chunking)
Madde bazlı bölme, fallback chunking, bölüm tespiti.
"""

import re
from typing import Dict, List

from app.config import (
    BOLUM_PATTERN,
    FALLBACK_CHUNK_SIZE,
    FALLBACK_OVERLAP,
    MADDE_PATTERN,
)


def split_by_madde(text: str) -> List[Dict[str, str]]:
    """Metni 'Madde X —' formatına göre böler."""
    splits = MADDE_PATTERN.split(text)
    chunks: List[Dict[str, str]] = []
    current_madde = ""
    if splits and not MADDE_PATTERN.match(splits[0]):
        preamble = splits[0].strip()
        if preamble:
            chunks.append({"text": preamble, "madde_no": "Giriş"})
        splits = splits[1:]
    i = 0
    while i < len(splits):
        if MADDE_PATTERN.match(splits[i]):
            current_madde = splits[i].strip()
            if i + 1 < len(splits):
                body = splits[i + 1].strip()
                madde_num = re.search(r"\d+", current_madde)
                num_str = f"Madde {madde_num.group()}" if madde_num else current_madde
                chunks.append({"text": f"{current_madde}{body}", "madde_no": num_str})
                i += 2
            else:
                chunks.append({"text": current_madde, "madde_no": current_madde})
                i += 1
        else:
            i += 1
    return chunks


def split_text_to_chunks(
    text: str,
    chunk_size: int = FALLBACK_CHUNK_SIZE,
    overlap: int = FALLBACK_OVERLAP,
) -> List[str]:
    """Fallback: metni belirli boyutlarda parçalara böler."""
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    return chunks


def detect_bolum(text: str) -> str:
    """Metin içinde bölüm başlığı tespit eder."""
    match = BOLUM_PATTERN.search(text[:500])
    return match.group(1) if match else ""
