# PDF İşleme Pipeline İyileştirmeleri — README3

Bu rehber, RAG sisteminin cevap kalitesini artırmak için yapılan 3 temel PDF işleme iyileştirmesini anlatmaktadır.

---

## 🔍 Sorun

Chatbot yanlış veya anlamsız cevaplar veriyordu. Temel nedenleri:

1. **Kirli metin**: PDF'lerden çıkan metinlerde header/footer, sayfa numaraları, doküman kodları gibi gürültü vardı. Bu gürültü embedding kalitesini düşürüyor ve LLM'i şaşırtıyordu.

2. **Bağlam eksikliği**: Chunk'lar hangi belgeden geldiğini bilmiyordu. LLM'e verilen parçalarda "Bu metin X Yönergesi'nden" bilgisi yoktu.

3. **Yapısız metin**: Madde başlıkları, alt maddeler (a, b, c), tablolar yapısız ham metin olarak saklanıyordu. LLM hiyerarşiyi anlayamıyordu.

---

## ✅ İyileştirme 1: PDF Metin Temizliği

### Ne yapıyor?
`clean_pdf_text()` fonksiyonu her sayfanın metnini aşağıdaki pattern'lardan arındırır:

```python
# Kaldırılan pattern'lar:
"T.C."                                    # Antet
"SAKARYA UYGULAMALI BİLİMLER ÜNİVERSİTESİ"  # Tekrarlanan başlık
"SUBÜ"                                    # Kısa ad
"Sayfa 3 / 12", "3/12", "- 3 -"          # Sayfa numaraları
"3"                                       # Tek başına sayfa numarası
"KYS.YNG.045_2"                           # Doküman kodu
```

### Düşünce Süreci
> Her PDF'in her sayfasında aynı header/footer tekrar ediyor. Bir chunk'ta 3 kere "T.C. Sakarya Uygulamalı Bilimler Üniversitesi" yazmak embedding vektörünü "üniversite adı"na doğru çekiyor, bu da asıl madde içeriğinin anlamını seyreltir. Temizlemek embedding kalitesini doğrudan yükseltir.

### Örnek
**Öncesi:**
```
T.C.
SAKARYA UYGULAMALI BİLİMLER ÜNİVERSİTESİ
KYS.YNG.045_2
MADDE 12– (1) Öğrencilerin başarı notları...
3 / 12
```

**Sonrası:**
```
MADDE 12– (1) Öğrencilerin başarı notları...
```

---

## ✅ İyileştirme 2: Zengin Metadata — Belge Başlığı Çıkarma

### Ne yapıyor?
`extract_document_title()` fonksiyonu PDF'in ilk 1500 karakterinde "YÖNERGESİ" veya "YÖNETMELİĞİ" içeren satırı bularak belgenin gerçek başlığını çıkarır.

### Düşünce Süreci
> Daha önce metadata sadece dosya adından (`KYS.YNG.045_2 LİSANS VE ÖN LİSANS EĞİTİM-ÖĞRETİM VE SINAV YÖNERGESİ.pdf`) alınıyordu. Ama dosya adları kısaltılmış olabiliyor. İçerikten çıkarılan başlık daha doğru. Ayrıca bu başlık her chunk'ın başına ekleniyor:

```python
# Her chunk'ın başına eklenen bağlam:
"[Belge: LİSANS VE ÖN LİSANS EĞİTİM-ÖĞRETİM VE SINAV YÖNERGESİ] [İKİNCİ BÖLÜM]"
```

### Etkisi
LLM artık bir chunk okuduğunda hangi belgeden ve hangi bölümden geldiğini biliyor → daha doğru kaynak referansı verebiliyor.

---

## ✅ İyileştirme 3: Markdown Dönüşüm

### Ne yapıyor?
`convert_to_markdown()` fonksiyonu ham metni yapılandırılmış markdown'a dönüştürür:

| Orijinal | Markdown |
|----------|----------|
| `BİRİNCİ BÖLÜM` | `## BİRİNCİ BÖLÜM` |
| `MADDE 5–` | `### MADDE 5–` |
| `(a) Öğrenci...` | `- **a)** Öğrenci...` |
| `(1) Staj süresi...` | `- **1)** Staj süresi...` |
| Ham tablo satırı | Markdown tablo formatı |

### Tablo Dönüşümü
Ayrıca `parse_pdf()` içindeki tablo çıkarma da güncellendi:

**Öncesi:**
```
Harf Notu | Katsayı | Başarı
AA | 4.00 | Başarılı
```

**Sonrası:**
```markdown
| Harf Notu | Katsayı | Başarı |
|---|---|---|
| AA | 4.00 | Başarılı |
```

### Düşünce Süreci
> LLM'ler markdown yapısını çok iyi anlıyor. `###` ile başlıklandırılmış bir madde, LLM'in o maddenin nerede başlayıp bittiğini net görmesini sağlıyor. Liste formatındaki alt maddeler de LLM'in "(a) bölümünde X, (b) bölümünde Y diyor" şeklinde cevap vermesini kolaylaştırıyor.

---

## 📊 Yeni Pipeline Akışı

```
PDF Dosyası
    │
    ▼
┌─────────────────────┐
│  pdfplumber          │  Metin + Tablo çıkarma
│  + OCR fallback      │  (pytesseract)
└─────────┬───────────┘
          ▼
┌─────────────────────┐
│  clean_pdf_text()   │  Header/footer/sayfa no temizliği  ← YENİ
└─────────┬───────────┘
          ▼
┌─────────────────────────────┐
│  extract_document_title()   │  Belge başlığı çıkarma      ← YENİ
└─────────┬───────────────────┘
          ▼
┌─────────────────────────┐
│  convert_to_markdown()  │  Yapısal markdown dönüşüm       ← YENİ
└─────────┬───────────────┘
          ▼
┌─────────────────────┐
│  split_by_madde()   │  MADDE X bazında bölme
└─────────┬───────────┘
          ▼
┌──────────────────────────────┐
│  Bağlam başlığı ekleme       │  "[Belge: ...] [Bölüm: ...]" ← YENİ
└─────────┬────────────────────┘
          ▼
    ChromaDB + BM25
```

---

## 🧪 Test Sonuçları

### "Kayıt dondurma şartları?"

**Öncesi:** E-Posta Yönergesi, Dil Merkezi Yönergesi'nden yanlış sonuçlar

**Sonrası:**
> Kayıt dondurma için aşağıdaki şartlar gereklidir:
> - Öğrencinin mazeretini belirten talebi ve belgeleri ile birlikte başvurusu (Kaynak: KAYIT DONDURMA YÖNERGESİ, Madde 6).
> - Başvuru, ilk dört hafta içinde yapılmalıdır.

### "DD alan birisi dersten geçmiş sayılır mı?"

**Sonrası:**
> DD notu almış bir öğrenci dersten geçmiş kabul edilir. (Kaynak: Muafiyet ve İntibak Yönergesi, Madde 9) DD notu AA-DD not aralığında yer alarak dersten geçme koşullarını karşılıyor.

---

## 📁 Değiştirilen Dosya

**`rag_engine.py`** — Yeni fonksiyonlar:
- `clean_pdf_text()` — Satır 193
- `extract_document_title()` — Satır 231
- `convert_to_markdown()` — Satır 258

Güncellenen fonksiyonlar:
- `parse_pdf()` — Temizleme + tablo markdown formatı eklendi
- `process_all_pdfs()` — Markdown dönüşüm + belge başlığı çıkarma + chunk bağlam başlığı
