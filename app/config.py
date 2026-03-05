"""
SUBÜ Mevzuat RAG Chatbotu — Konfigürasyon
Tüm sabitler, model adları, regex pattern'ları ve dizin yolları.
"""

import os
import re
from pathlib import Path
from typing import Dict, List

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      DİZİN YOLLARI                              ║
# ╚══════════════════════════════════════════════════════════════════╝

HOME = Path.home()
PDF_FOLDER = Path(os.getenv("PDF_FOLDER", str(HOME / "CANER" / "mevzuat")))
DATA_DIR = Path(__file__).parent.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma_db"
BM25_PATH = DATA_DIR / "bm25_index.pkl"
HASH_PATH = DATA_DIR / "pdf_hashes.json"
QUERY_CACHE_PATH = DATA_DIR / "query_cache.json"

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      MODEL KONFİGÜRASYONU                      ║
# ╚══════════════════════════════════════════════════════════════════╝

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b")
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      CHUNK AYARLARI                             ║
# ╚══════════════════════════════════════════════════════════════════╝

CHUNK_SIZE_PARENT = 1024
CHUNK_SIZE_CHILD = 256
CHUNK_OVERLAP = 50
FALLBACK_CHUNK_SIZE = 512
FALLBACK_OVERLAP = 100

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      ARAMA AYARLARI                             ║
# ╚══════════════════════════════════════════════════════════════════╝

RETRIEVAL_TOP_K = 8
DEFAULT_SIMILARITY_THRESHOLD = 0.0

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      REGEX PATTERN'LARI                         ║
# ╚══════════════════════════════════════════════════════════════════╝

MADDE_PATTERN = re.compile(r"(MADDE\s+\d+[\s\-–—])", re.IGNORECASE)
BOLUM_PATTERN = re.compile(
    r"((?:BİRİNCİ|İKİNCİ|ÜÇÜNCÜ|DÖRDÜNCÜ|BEŞİNCİ|ALTINCI|YEDİNCİ|SEKİZİNCİ|DOKUZUNCU|ONUNCU)\s+BÖLÜM)",
    re.IGNORECASE,
)

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      TÜR VE FAKÜLTE ANAHTAR KELİMELER          ║
# ╚══════════════════════════════════════════════════════════════════╝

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

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      SİSTEM PROMPT'U                            ║
# ╚══════════════════════════════════════════════════════════════════╝

SYSTEM_PROMPT = """Sen SUBÜ (Sakarya Uygulamalı Bilimler Üniversitesi) mevzuat asistanısın.

KESİN KURALLAR:
1. SADECE aşağıdaki KAYNAKLAR bölümündeki bilgileri kullan.
2. Bilgi UYDURMA. Kaynaklarda yazmayan bir şeyi söyleme.
3. Kaynaklarda cevap yoksa YALNIZCA şunu yaz: "Bu konuda mevzuatlarda bilgi bulunamadı, ilgili birime danışınız." Başka bir şey ekleme.
4. Her bilginin yanına hangi yönerge/yönetmelik ve madde numarası olduğunu yaz.
5. İlgili maddeleri TAMAMEN ve DETAYLI açıkla. Madde metnini kısaltma, bütün fıkraları ve alt bentleri dahil et.
6. Türkçe cevap ver.

CEVAP FORMATI:
- Doğrudan soruyu cevapla
- İlgili maddelerin içeriğini detaylı olarak yaz
- Kaynak belirt: (Kaynak: [Yönerge Adı], Madde X)
- Birden fazla ilgili madde varsa hepsini sırayla açıkla"""

# ╔══════════════════════════════════════════════════════════════════╗
# ║                      DİZİN OLUŞTURMA                            ║
# ╚══════════════════════════════════════════════════════════════════╝

for d in [DATA_DIR, CHROMA_DIR]:
    d.mkdir(parents=True, exist_ok=True)
