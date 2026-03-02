"""
SUBÜ Mevzuat RAG Motoru
Sakarya Uygulamalı Bilimler Üniversitesi — RAG Pipeline (Production)
PDF parsing, embedding, hybrid search, router — Streamlit bağımsız
"""

import os
import re
import json
import pickle
import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ╔══════════════════════════════════════════════════════════════════╗
# ║                        CONFIG                                   ║
# ╚══════════════════════════════════════════════════════════════════╝

HOME = Path.home()
PDF_FOLDER = HOME / "Desktop" / "mevzuat"
DATA_DIR = Path(__file__).parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
BM25_PATH = DATA_DIR / "bm25_index.pkl"
HASH_PATH = DATA_DIR / "pdf_hashes.json"

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"

CHUNK_SIZE_PARENT = 1024
CHUNK_SIZE_CHILD = 256
CHUNK_OVERLAP = 50
FALLBACK_CHUNK_SIZE = 512
FALLBACK_OVERLAP = 100

RETRIEVAL_TOP_K = 8
DEFAULT_SIMILARITY_THRESHOLD = 0.0

MADDE_PATTERN = re.compile(r"(MADDE\s+\d+[\s\-–—])", re.IGNORECASE)
BOLUM_PATTERN = re.compile(
    r"((?:BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU)\s+BÖLÜM)",
    re.IGNORECASE,
)

TYPE_KEYWORDS: Dict[str, List[str]] = {
    "Lisans": ["lisans", "ön lisans", "önlisans", "ders kaydı", "ders programı",
              "kredi", "akts", "mezuniyet", "diploma", "transkript", "genel not ortalaması",
              "gno", "ağırlıklı not", "dd", "dc", "cc", "cb", "bb", "ba", "aa",
              "ff", "fd", "harf notu", "başarı notu", "geçme notu", "kaldı",
              "devamsızlık", "devam zorunluluğu", "ders tekrarı", "alttan ders"],
    "Lisansüstü": ["lisansüstü", "yüksek lisans", "doktora", "tez", "seminer",
                   "yeterlik sınavı", "tez savunma"],
    "Staj": ["staj", "işyeri eğitimi", "uygulamalı eğitim", "staj defteri",
             "staj süresi", "stajyer"],
    "BAP": ["bilimsel araştırma proje", "bap"],
    "Yaz Okulu": ["yaz okulu", "yaz öğretimi", "yaz dönemi"],
    "Disiplin": ["disiplin", "uzaklaştırma", "ceza", "soruşturma", "ihtar"],
    "Sınav": ["sınav", "final", "vize", "bütünleme", "mazeret sınavı", "ara sınav",
             "tek ders sınavı", "muafiyet sınavı", "sınav sonucu"],
    "Kayıt": ["kayıt dondurma", "kayıt silme", "kayıt yenileme",
              "azami süre", "ek süre", "ilişik kesme"],
    "Değerlendirme": ["bağıl değerlendirme", "mutlak değerlendirme", "not aralığı",
                      "harf notu", "not ortalaması", "başarı değerlendirme"],
    "Çift Anadal": ["çift anadal", "yandal", "çap"],
    "Muafiyet": ["muafiyet", "intibak", "ders eşdeğer", "kredi transferi",
                 "yatay geçiş", "dikey geçiş"],
    "Bitirme": ["bitirme", "mühendislik tasarımı", "bitirme çalışması",
                "bitirme projesi", "bitirme tezi"],
    "Personel": ["personel", "atama", "öğretim üyesi", "öğretim elemanı",
                 "akademik kadro", "idari personel"],
    "İdari": ["çalışma usul", "daire başkanlığı", "koordinatörlük"],
    "Merkez": ["uygulama ve araştırma merkezi", "merkez"],
    "Kalite": ["kalite güvence", "kalite yönetim", "doküman yönetim"],
    "Bilgi Güvenliği": ["güvenlik", "şifre", "e-posta", "kişisel veri",
                        "bilgi güvenliği"],
    "Mali": ["mali kontrol", "döner sermaye", "strateji", "bütçe", "ücret",
             "harç", "ödeme"],
}

FACULTY_KEYWORDS: Dict[str, str] = {
    "teknoloji fakültesi": "Teknoloji Fakültesi",
    "sağlık bilimleri": "Sağlık Bilimleri Fakültesi",
    "spor bilimleri": "Spor Bilimleri Fakültesi",
    "turizm fakültesi": "Turizm Fakültesi",
    "ziraat fakültesi": "Ziraat Fakültesi",
    "denizcilik": "Denizcilik MYO",
    "meslek yüksekokul": "Meslek Yüksekokulları",
    "yabancı diller": "Yabancı Diller YO",
}

SYSTEM_PROMPT = """Sen SUBÜ (Sakarya Uygulamalı Bilimler Üniversitesi) mevzuat asistanısın.

KESİN KURALLAR:
1. SADECE aşağıdaki KAYNAKLAR bölümündeki bilgileri kullan.
2. Bilgi UYDURMA. Kaynaklarda yazmayan bir şeyi söyleme.
3. Kaynaklarda cevap yoksa YALNIZCA şunu yaz: "Bu konuda mevzuatlarda bilgi bulunamadı, ilgili birime danışınız." Başka bir şey ekleme.
4. Her bilginin yanına hangi yönerge/yönetmelik ve madde numarası olduğunu yaz.
5. Kısa ve net cevap ver. Gereksiz tekrar yapma.
6. Türkçe cevap ver.

CEVAP FORMATI:
- Doğrudan soruyu cevapla
- Kaynak belirt: (Kaynak: [Yönerge Adı], Madde X)
- Uzun açıklama yapma, özet ver"""

for d in [DATA_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                    YARDIMCI FONKSİYONLAR                        ║
# ╚══════════════════════════════════════════════════════════════════╝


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


def clean_pdf_text(text: str) -> str:
    """PDF metnini temizler: header/footer, sayfa numarası, gereksiz tekrarlar."""
    lines = text.split("\n")
    cleaned: List[str] = []

    # Kaldırılacak pattern'lar
    skip_patterns = [
        re.compile(r"^\s*T\.?\s*C\.?\s*$", re.IGNORECASE),
        re.compile(r"^\s*SAKARYA UYGULAMALI BİLİMLER ÜNİVERSİTESİ\s*$", re.IGNORECASE),
        re.compile(r"^\s*SUBÜ\s*$", re.IGNORECASE),
        re.compile(r"^\s*Sayfa\s*\d+\s*/\s*\d+\s*$", re.IGNORECASE),
        re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),
        re.compile(r"^\s*-\s*\d+\s*-\s*$"),
        re.compile(r"^\s*\d+\s*$"),  # Tek başına sayfa numarası
        re.compile(r"^\s*KYS\.YN[GTP]\.\d+", re.IGNORECASE),  # Doküman kodu
    ]

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        skip = False
        for pat in skip_patterns:
            if pat.match(stripped):
                skip = True
                break
        if not skip:
            cleaned.append(stripped)

    # Baş ve sondaki boş satırları temizle
    result = "\n".join(cleaned).strip()
    # Ardışık boş satırları teke indir
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result


def extract_document_title(full_text: str, filename: str) -> str:
    """Belgenin gerçek başlığını içerikten çıkarır."""
    # İlk 1000 karakterde yönerge/yönetmelik başlığı ara
    header_area = full_text[:1500]

    # Pattern: "... YÖNERGESİ" veya "... YÖNETMELİĞİ" içeren satır
    title_patterns = [
        re.compile(r"([^\n]*YÖNERGESİ[^\n]*)", re.IGNORECASE),
        re.compile(r"([^\n]*YÖNETMELİĞİ[^\n]*)", re.IGNORECASE),
        re.compile(r"([^\n]*USUL VE ESASLARI[^\n]*)", re.IGNORECASE),
    ]

    for pat in title_patterns:
        match = pat.search(header_area)
        if match:
            title = match.group(1).strip()
            # Çok kısaysa veya anlamsızsa atla
            if len(title) > 10:
                return title

    # Bulunamazsa dosya adından çıkar
    name = filename.replace(".pdf", "")
    # KYS.YNG.XXX_X prefix'ini kaldır
    name = re.sub(r"^KYS\.YN[GTP]\.\d+_\d+\s*", "", name)
    return name.strip()


def convert_to_markdown(text: str) -> str:
    """Ham metni yapılandırılmış markdown'a dönüştürür."""
    lines = text.split("\n")
    md_lines: List[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            md_lines.append("")
            continue

        # BÖLÜM başlıkları -> ## başlık
        if BOLUM_PATTERN.match(stripped):
            md_lines.append(f"\n## {stripped}")
            continue

        # MADDE başlıkları -> ### başlık
        if MADDE_PATTERN.match(stripped):
            md_lines.append(f"\n### {stripped}")
            continue

        # Alt maddeler: (a), (b), a), b), (1), (2) -> liste formatı
        sub_match = re.match(r"^\(?([a-zçğıöşü\d]+)\)\s+(.*)", stripped)
        if sub_match:
            md_lines.append(f"- **{sub_match.group(1)})** {sub_match.group(2)}")
            continue

        # Tablo satırları zaten | ile ayrılmış, koruyalim
        if "|" in stripped and stripped.count("|") >= 2:
            md_lines.append(stripped)
            continue

        # Normal satır
        md_lines.append(stripped)

    return "\n".join(md_lines)


# ╔══════════════════════════════════════════════════════════════════╗
# ║                     PDF PARSE                                    ║
# ╚══════════════════════════════════════════════════════════════════╝


def parse_pdf(pdf_path: Path) -> List[Dict[str, Any]]:
    """PDF dosyasını pdfplumber ile okur, temizler, gerekirse OCR uygular."""
    import pdfplumber

    pages: List[Dict[str, Any]] = []
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []

                # Tablo -> markdown format
                table_text = ""
                for table in tables:
                    header_done = False
                    for row in table:
                        if row:
                            cells = [str(c).strip() if c else "" for c in row]
                            table_text += "| " + " | ".join(cells) + " |\n"
                            if not header_done:
                                table_text += "|" + "|".join(["---"] * len(cells)) + "|\n"
                                header_done = True

                # OCR fallback
                if len(text.strip()) < 50:
                    try:
                        img = page.to_image(resolution=300)
                        import pytesseract
                        pil_img = img.original
                        ocr_text = pytesseract.image_to_string(pil_img, lang="tur")
                        if ocr_text.strip():
                            text = ocr_text
                    except Exception:
                        pass

                # Metni temizle
                text = clean_pdf_text(text)

                full_text = text
                if table_text.strip():
                    full_text += "\n\n" + table_text
                if full_text.strip():
                    pages.append({"text": full_text, "page": i + 1, "source": pdf_path.name})
    except Exception as e:
        logger.error(f"PDF okuma hatası {pdf_path.name}: {e}")
    return pages


# ╔══════════════════════════════════════════════════════════════════╗
# ║                  CUSTOM MADDE NODE PARSER                        ║
# ╚══════════════════════════════════════════════════════════════════╝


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
# ║              EMBEDDING & VECTORSTORE                             ║
# ╚══════════════════════════════════════════════════════════════════╝


_embedding_model = None


def load_embedding_model():
    """multilingual-e5-small embedding modelini yükler (singleton)."""
    global _embedding_model
    if _embedding_model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        device = "cpu"
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
        # CPU optimizasyonu
        torch.set_num_threads(min(4, os.cpu_count() or 4))
        logger.info(f"Embedding modeli yüklendi: {EMBEDDING_MODEL_NAME} (device={device})")
    return _embedding_model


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
            # E5 modeli için "passage: " prefix
            texts = [f"passage: {d['text']}" for d in batch]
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
# ║                  HYBRID RETRIEVAL                                ║
# ╚══════════════════════════════════════════════════════════════════╝


def vector_search(
    query: str,
    collection: Any,
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """ChromaDB üzerinde vektör araması yapar."""
    embed_model = load_embedding_model()
    # E5 modeli için "query: " prefix
    q_emb = embed_model.encode(
        [f"query: {query}"], normalize_embeddings=True
    ).tolist()
    results = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    hits: List[Dict[str, Any]] = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            dist = results["distances"][0][i] if results["distances"] else 0
            score = 1 - dist
            if threshold > 0 and score < threshold:
                continue
            hits.append(
                {
                    "text": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": score,
                    "source": "vector",
                }
            )
    return hits


def bm25_search(
    query: str,
    bm25_data: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
) -> List[Dict[str, Any]]:
    """BM25 ile anahtar kelime araması yapar."""
    bm25 = bm25_data["bm25"]
    docs = bm25_data["docs"]
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    hits: List[Dict[str, Any]] = []
    for idx in top_indices:
        if scores[idx] > 0:
            hits.append(
                {
                    "text": docs[idx]["text"],
                    "metadata": docs[idx]["metadata"],
                    "score": float(scores[idx]),
                    "source": "bm25",
                }
            )
    return hits


def hybrid_search(
    query: str,
    collection: Any,
    bm25_data: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> List[Dict[str, Any]]:
    """Vektör ve BM25 sonuçlarını birleştirir (reciprocal rank fusion)."""
    vec_results = vector_search(query, collection, top_k, threshold)
    bm25_results = bm25_search(query, bm25_data, top_k)

    scored: Dict[str, Dict[str, Any]] = {}
    k = 60

    for rank, hit in enumerate(vec_results):
        key = hit["text"][:200]
        rrf = 1.0 / (k + rank + 1)
        if key in scored:
            scored[key]["rrf_score"] += rrf
        else:
            scored[key] = {**hit, "rrf_score": rrf}

    for rank, hit in enumerate(bm25_results):
        key = hit["text"][:200]
        rrf = 1.0 / (k + rank + 1)
        if key in scored:
            scored[key]["rrf_score"] += rrf
        else:
            scored[key] = {**hit, "rrf_score": rrf}

    fused = sorted(scored.values(), key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]


# ╔══════════════════════════════════════════════════════════════════╗
# ║                  ROUTER & QUERY ENGINE                           ║
# ╚══════════════════════════════════════════════════════════════════╝


def detect_query_type(query: str) -> Optional[str]:
    """Sorgudan hangi yönerge türüne ait olduğunu tespit eder."""
    lower = query.lower()
    for type_name, keywords in TYPE_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return type_name
    return None


def route_and_search(
    query: str,
    collections: Dict[str, Any],
    bm25_indices: Dict[str, Any],
    top_k: int = RETRIEVAL_TOP_K,
    threshold: float = 0.0,
) -> Tuple[List[Dict[str, Any]], str]:
    """Sorguyu doğru index'e yönlendirir ve arama yapar."""
    detected_type = detect_query_type(query)

    if detected_type and detected_type in collections and detected_type in bm25_indices:
        results = hybrid_search(
            query, collections[detected_type], bm25_indices[detected_type], top_k, threshold
        )
        return results, detected_type

    all_results: List[Dict[str, Any]] = []
    for doc_type in collections:
        if doc_type in bm25_indices:
            hits = hybrid_search(
                query, collections[doc_type], bm25_indices[doc_type], top_k // 2, threshold
            )
            all_results.extend(hits)

    all_results.sort(key=lambda x: x.get("rrf_score", 0), reverse=True)
    return all_results[:top_k], "Tüm İndeksler"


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
        context_parts.append(f"{header}\n{chunk['text'][:1000]}")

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
                    "num_ctx": 4096,
                    "temperature": 0.3,
                    "top_p": 0.9,
                    "num_thread": min(4, os.cpu_count() or 4),
                },
            },
            timeout=300.0,
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        logger.error(f"LLM cevap hatası: {e}")
        return f"Cevap üretilirken hata oluştu: {e}"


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
