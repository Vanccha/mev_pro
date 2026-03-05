"""
SUBÜ Mevzuat RAG Chatbotu — PDF Parser
PDF okuma, OCR fallback, metin temizleme, başlık çıkarma, markdown dönüşüm.
"""

import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from app.config import BOLUM_PATTERN, MADDE_PATTERN

logger = logging.getLogger(__name__)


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

        # Tablo satırları zaten | ile ayrılmış, koruyalım
        if "|" in stripped and stripped.count("|") >= 2:
            md_lines.append(stripped)
            continue

        # Normal satır
        md_lines.append(stripped)

    return "\n".join(md_lines)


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
