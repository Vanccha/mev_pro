"""
SUBÜ Mevzuat RAG Chatbotu — Yardımcı Fonksiyonlar
Ollama bağlantı kontrolü, PDF hash hesaplama, dosya adı analizi.
"""

import hashlib
import json
import logging
import re
from typing import Dict, List, Tuple

import httpx

from app.config import (
    FACULTY_KEYWORDS,
    HASH_PATH,
    LLM_MODEL,
    OLLAMA_BASE_URL,
    PDF_FOLDER,
    TYPE_KEYWORDS,
)

logger = logging.getLogger(__name__)


def check_ollama_connection() -> Tuple[bool, str]:
    """Ollama servisinin çalışıp çalışmadığını kontrol eder."""
    try:
        resp = httpx.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
        data = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        if any(LLM_MODEL in m for m in models):
            return True, f"Ollama bağlı, {LLM_MODEL} mevcut"
        return False, f"Ollama bağlı ama {LLM_MODEL} modeli bulunamadı. `ollama pull {LLM_MODEL}` çalıştırın."
    except Exception as e:
        return False, f"Ollama bağlantısı başarısız: {e}"


def compute_pdf_hashes() -> Dict[str, str]:
    """PDF dosyalarının MD5 hash'lerini hesaplar."""
    hashes: Dict[str, str] = {}
    if not PDF_FOLDER.exists():
        return hashes
    for pdf in sorted(PDF_FOLDER.glob("*.pdf")):
        h = hashlib.md5(pdf.read_bytes()).hexdigest()
        hashes[pdf.name] = h
    return hashes


def load_saved_hashes() -> Dict[str, str]:
    """Daha önce kaydedilmiş hash'leri yükler."""
    if HASH_PATH.exists():
        return json.loads(HASH_PATH.read_text(encoding="utf-8"))
    return {}


def save_hashes(hashes: Dict[str, str]) -> None:
    """Hash'leri diske kaydeder."""
    HASH_PATH.write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")


def detect_pdf_changes() -> Tuple[bool, List[str], List[str]]:
    """PDF klasöründeki değişiklikleri tespit eder."""
    current = compute_pdf_hashes()
    saved = load_saved_hashes()
    added = [f for f in current if f not in saved]
    removed = [f for f in saved if f not in current]
    modified = [f for f in current if f in saved and current[f] != saved[f]]
    changed = added + removed + modified
    return len(changed) > 0, added + modified, removed


def detect_type_from_filename(filename: str) -> str:
    """Dosya adından yönerge türünü tespit eder."""
    lower = filename.lower()
    for type_name, keywords in TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return type_name
    return "Genel"


def detect_faculty_from_filename(filename: str) -> str:
    """Dosya adından fakülte bilgisini tespit eder."""
    lower = filename.lower()
    for kw, faculty in FACULTY_KEYWORDS.items():
        if kw in lower:
            return faculty
    return "Genel"


def extract_year_from_text(text: str) -> str:
    """Metinden yıl bilgisini çıkarır."""
    years = re.findall(r"20[12]\d", text[:2000])
    return years[0] if years else ""
