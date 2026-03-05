# 🏛️ SUBÜ Mevzuat RAG Chatbotu

**Sakarya Uygulamalı Bilimler Üniversitesi — Yerel Mevzuat Soru-Cevap Sistemi**

Bu proje, üniversitenin PDF formatındaki yönerge, yönetmelik ve mevzuat belgelerini okuyup anlayan ve öğrencilerin/personelin sorularını yanıtlayan **tamamen yerel çalışan** bir yapay zeka chatbotudur.

> **🔒 Gizlilik:** Hiçbir veri internete gönderilmez. Tüm işlemler bilgisayarınızda gerçekleşir.

---

## 📑 İçindekiler

1. [RAG Nedir?](#-rag-nedir)
2. [Sistem Mimarisi](#️-sistem-mimarisi)
3. [Bileşenler ve Ne İşe Yararlar](#-bileşenler-ve-ne-i̇şe-yararlar)
4. [Veri Akışı: Sorudan Cevaba](#-veri-akışı-sorudan-cevaba)
5. [Dosya ve Klasör Yapısı](#-dosya-ve-klasör-yapısı)
6. [Kurulum](#-kurulum)
7. [Çalıştırma](#️-çalıştırma)
8. [Arayüz Kontrolleri](#️-arayüz-kontrolleri)
9. [Kalıcı Veri (Persistent RAG)](#-kalıcı-veri-persistent-rag)
10. [Performans ve Bellek](#-performans-ve-bellek)
11. [Taşıma ve Paylaşım](#-taşıma-ve-paylaşım)
12. [Sık Sorulan Sorular](#-sık-sorulan-sorular)
13. [Kavramlar Sözlüğü](#-kavramlar-sözlüğü)

---

## 🤔 RAG Nedir?

**RAG (Retrieval-Augmented Generation)** = "Bilgi Getirme ile Güçlendirilmiş Üretim"

Normal bir LLM (yapay zeka dil modeli) sadece eğitim verisindeki bilgiyi bilir. RAG sistemi ise şunu yapar:

```
1. Senin sorunu alır
2. İlgili belgeleri ARAR (Retrieval)
3. Bulunan belgeleri LLM'e bağlam olarak verir
4. LLM bu bağlama bakarak CEVAP üretir (Generation)
```

**Analoji:** Bir sınava girdiğini düşün:
- **Normal LLM** = Kapalı kitap sınav (sadece aklındakini yazarsın)
- **RAG** = Açık kitap sınav (kitaba bakarak cevap yazarsın)

Bu sayede LLM, hiç eğitilmediği özel belgeler (SUBÜ yönergeleri) hakkında doğru cevaplar verebilir.

### Neden RAG Kullanıyoruz?

| Problem | Çözüm |
|---|---|
| **Hallüsinasyon** — LLM bilmediği şeyleri uydurabilir | RAG ile LLM'e kaynak veririz, uydurmak zorunda kalmaz |
| **Güncellik** — LLM'in eğitim verisi eski olabilir | RAG ile güncel PDF'lerimizi her zaman kullanabiliriz |
| **Özel bilgi** — LLM, SUBÜ yönergelerini bilmez | RAG ile kendi belgelerimizi LLM'e öğretiriz |
| **Doğruluk** — Hangi kaynaktan geldiğini göremeyiz | RAG ile kaynak referansı (madde no, belge adı) gösterebiliriz |

### RAG Pipeline Adımları (Büyük Resim)

```
                    RAG PIPELINE
                    ═══════════

    ┌─────────────────────────────────────────┐
    │  1. INDEXING (Tek seferlik hazırlık)     │
    │     PDF → Parse → Chunk → Embed → Store │
    └─────────────────────────────────────────┘
                        │
                  (veritabanı hazır)
                        │
    ┌─────────────────────────────────────────┐
    │  2. RETRIEVAL (Her soru için)            │
    │     Soru → Router → Search → Rank       │
    └─────────────────────────────────────────┘
                        │
                  (ilgili kaynaklar)
                        │
    ┌─────────────────────────────────────────┐
    │  3. GENERATION (Her soru için)           │
    │     Kaynaklar + Soru → LLM → Cevap      │
    └─────────────────────────────────────────┘
```

**Önemli kavram:** Indexing bir kere yapılır ve diske kaydedilir. Sonraki çalıştırmalarda sadece Retrieval + Generation çalışır.

---

## 🏗️ Sistem Mimarisi

```
┌──────────────────────────────────────────────────────────┐
│                    KULLANICI ARAYÜZÜ                     │
│              (FastAPI + HTML/CSS/JS Frontend)             │
│              http://localhost:8000                        │
└──────────────┬───────────────────────────────────────────┘
               │ HTTP POST /api/chat
               ▼
┌──────────────────────────────────────────────────────────┐
│                  FastAPI BACKEND (main.py)                │
│          Async workers, semaphore ile LLM kuyruk          │
│              100 eşzamanlı kullanıcı desteği              │
└──────────────┬───────────────────────────────────────────┘
               │
               ▼
┌──────────────────────────────────────────────────────────┐
│                RAG ENGINE (rag_engine.py)                 │
│                                                          │
│  ┌────────────────────────────────────────────────┐      │
│  │  QUERY REWRITING (Kısa sorguları genişlet)     │      │
│  │  "staj süresi" → "Staj süresi ne kadardır..." │      │
│  │  Cache: query_cache.json                       │      │
│  └──────────────┬─────────────────────────────────┘      │
│                 │                                        │
│  ┌──────────────▼─────────────────────────────────┐      │
│  │  ROUTER: Sorunun türünü tespit eder            │      │
│  │  "staj süresi" → Staj indeksine yönlendir      │      │
│  └──────────────┬─────────────────────────────────┘      │
│                 │                                        │
│  ┌──────────────▼─────────────────────────────────┐      │
│  │  HYBRID SEARCH (İkili Arama)                    │      │
│  │                                                 │      │
│  │  ┌─────────────────┐  ┌──────────────────┐     │      │
│  │  │  Vector Search   │  │   BM25 Search     │     │      │
│  │  │  (Anlam bazlı)   │  │ (Kelime bazlı)    │     │      │
│  │  │  ChromaDB +      │  │ rank-bm25         │     │      │
│  │  │  BGE-M3          │  │                   │     │      │
│  │  └────────┬─────────┘  └────────┬──────────┘     │      │
│  │           └────────┬────────────┘                │      │
│  │                    │ RRF (Reciprocal Rank Fusion) │      │
│  │                    ▼                              │      │
│  │           Birleştirilmiş Top-8 sonuç             │      │
│  └──────────────────────────────────────────────────┘      │
│                 │                                        │
│  ┌──────────────▼─────────────────────────────────┐      │
│  │  RERANKER (CrossEncoder)                        │      │
│  │  BGE-reranker-v2-m3 ile skorlama                │      │
│  │  Top-8 → En iyi 5 sonuç                        │      │
│  └──────────────┬─────────────────────────────────┘      │
│                 │                                        │
│  ┌──────────────▼─────────────────────────────────┐      │
│  │  LLM CEVAP ÜRETİMİ                             │      │
│  │  Ollama + Qwen2.5:7b                            │      │
│  │  Kaynakları bağlam olarak alır, Türkçe cevap    │      │
│  └──────────────┬─────────────────────────────────┘      │
│                 │                                        │
└──────────────────▼───────────────────────────────────────┘
               │ Cevap + Kaynak referansları
               ▼
┌──────────────────────────────────────────────────────────┐
│                    KULLANICIYA GÖSTER                     │
│         Cevap + Kaynak badge'leri + Debug bilgisi         │
└──────────────────────────────────────────────────────────┘
```

### Neden Bu Mimari?

| Karar | Neden |
|---|---|
| **FastAPI (Streamlit yerine)** | 100 eşzamanlı kullanıcı desteği, async yapı, production-grade |
| **Qwen2.5:7b (3b yerine)** | Daha kaliteli Türkçe cevaplar, GPU ile hızlı |
| **BAAI/bge-m3 (E5-small yerine)** | Daha yüksek kaliteli çok dilli embedding, 1024 boyutlu vektör |
| **BGE-reranker-v2-m3** | Hybrid search sonuçlarını CrossEncoder ile yeniden skorlar, doğruluğu artırır |
| **Query Rewriting + Cache** | Kısa sorguları LLM ile genişletir, aynı sorularda cache kullanır |
| **Semaphore ile LLM kuyruk** | Aynı anda max 4 LLM çağrısı → sunucu çökmez |
| **workers=1** | Tek process ile RAG state paylaşımı, GPU bellek optimizasyonu |

---

## 🧩 Bileşenler ve Ne İşe Yararlar

### 1. PDF Parser + Temizleme + Markdown Dönüşüm

PDF'ler üç aşamadan geçer:

```
PDF Sayfası
    │
    ├─ pdfplumber ile metin çıkar ─── Başarılı? ─── ✅ Metni al
    │                                     │
    │                                    Hayır (metin < 50 karakter)
    │                                     │
    └─ pytesseract ile OCR ────────────── ✅ Görüntüden metin oku
    │
    ▼
    clean_pdf_text()  → Header/footer/sayfa no temizliği
    ▼
    convert_to_markdown()  → MADDE→###, BÖLÜM→##, alt maddeler→liste
    ▼
    extract_document_title()  → Belge başlığını içerikten çıkar
```

**pdfplumber:** Dijital PDF'lerden metin ve tablo çıkarır. Çoğu PDF bu yöntemle okunur.

**pytesseract (OCR):** Taranmış PDF'ler için görüntüden metin okur.

**clean_pdf_text():** "T.C.", "SUBÜ", sayfa numaraları, doküman kodları gibi gürültüyü temizler.

**convert_to_markdown():** MADDE başlıkları `###`, BÖLÜM başlıkları `##`, alt maddeler (a,b,c) liste formatına dönüştürülür.

**extract_document_title():** PDF'in ilk sayfasından gerçek yönerge/yönetmelik başlığını çıkarır ve her chunk'a `[Belge: X Yönergesi]` bağlamı eklenir.

**Tablo desteği:** PDF'lerdeki tablolar markdown tablo formatında çıkarılır.

### 2. Madde Node Parser (`split_by_madde` fonksiyonu)

Türkçe mevzuata özel metin bölme. Neden basit "500 karakterde böl" yöntemi kullanmıyoruz?

```
❌ Kötü bölme (sabit boyut):
   "...MADDE 5 — Staj süresi her program" | "için 40 iş günüdür..."
   → Madde 5 ikiye bölündü, anlam kayboldu!

✅ İyi bölme (madde bazlı):
   "MADDE 5 — Staj süresi her program için 40 iş günüdür..."
   → Madde 5 tek parça, anlam korundu!
```

Sistem `MADDE X —` formatını tanır ve metni madde madde parçalar. Maddeler bulunamazsa fallback olarak 512 karakterlik parçalara böler (overlap ile, yani parçalar arası 100 karakter örtüşür — böylece sınırda kalan bilgi kaybolmaz).

### 3. Embedding Modeli — multilingual-e5-small

**Embedding nedir?** Metni sayısal vektörlere çevirir:

```
"Staj süresi ne kadar?" → [0.12, -0.34, 0.56, ...] (384 boyutlu vektör)
```

**Neden vektör?** Çünkü bilgisayar "staj" ve "iş yeri eğitimi" kelimelerinin aynı anlama geldiğini bilmez. Ama vektör uzayında bu iki ifade **birbirine yakın** konumlanır:

```
Vektör Uzayı (sadeleştirilmiş 2D gösterim):

    "staj süresi" ●────── yakın ──────● "iş yeri eğitim süresi"
                                    
    
          "bütçe planı" ●──────────── uzak ──────────● "staj süresi"
```

**Neden multilingual-e5-small?**
- **Çok dilli:** Türkçe dahil 100+ dil destekler
- **Küçük ve hızlı:** ~120 MB (BGE-M3'ün ~2.3 GB'ına karşılık)
- **CPU dostu:** Düşük RAM, hızlı hesaplama
- **E5 prefix sistemi:** Arama sorgularına `"query: "`, kaynak metinlere `"passage: "` eklenir — bu, modelin arama mı yoksa depolama mı yaptığını anlamasını sağlar

### 4. ChromaDB (Vektör Veritabanı)

Embedding vektörlerini depolayan ve benzerlik araması yapan veritabanı.

```
Nasıl çalışır:

    KAYIT AŞAMASI (Indexing):
    "MADDE 5 — Staj süresi 40 iş günüdür" 
        → embedding → [0.12, -0.34, ...]
        → ChromaDB'ye kaydet (metin + vektör + metadata)

    ARAMA AŞAMASI (Search):
    "staj kaç gün" 
        → embedding → [0.11, -0.33, ...]
        → ChromaDB'de en yakın vektörleri bul
        → Sonuç: "MADDE 5 — Staj süresi 40 iş günüdür" (skor: 0.92)
```

**Kalıcı (persistent):** Veriler `data/chroma_db/` klasöründe SSD'ye kaydedilir. Sunucu kapatılıp açılsa bile veriler korunur.

**Cosine similarity:** İki vektör arasındaki açıyı ölçer. Açı küçükse → benzerlik yüksek.

**Collection yapısı:** Her mevzuat türü için ayrı collection:
- `mevzuat_Lisans`, `mevzuat_Staj`, `mevzuat_Merkez` vb.
- Bu sayede "staj" sorusu sadece staj collection'ında aranır (hızlı ve doğru).

### 5. BM25 (Kelime Bazlı Arama)

Klasik arama motoru algoritması. Vektör aramanın **tamamlayıcısıdır**.

**BM25 neden gerekli?** Vektör arama anlam yakalar ama bazen kelime eşleşmesini kaçırır:

```
Soru: "BAP başvuru koşulları"

Vector Search:  "Bilimsel araştırma projesi başvurusu yapılır..." (anlamı yakaladı)
BM25 Search:    "BAP başvuru koşulları şunlardır: 1)..." (tam kelimeyi buldu!)
```

**Özellikle Türkçe kısaltmalar** (BAP, YÖK, ÖSYM) için BM25 çok etkilidir çünkü vektör modeli bu kısaltmaları anlamlandıramayabilir.

### 6. Hybrid Search + RRF (Reciprocal Rank Fusion)

İki arama yönteminin sonuçlarını **akıllıca birleştirir:**

```
Vector Search → [Sonuç_A(1.sıra), Sonuç_B(2.sıra), Sonuç_C(3.sıra)]
BM25 Search   → [Sonuç_B(1.sıra), Sonuç_D(2.sıra), Sonuç_A(3.sıra)]

RRF Formülü: skor = Σ 1/(k + sıralama)    (k=60)

Sonuç_B → Vektörde 2.sıra + BM25'te 1.sıra = 1/62 + 1/61 = EN YÜKSEK
Sonuç_A → Vektörde 1.sıra + BM25'te 3.sıra = 1/61 + 1/63 = Yüksek
Sonuç_C → Sadece vektörde = 1/63 = Orta
Sonuç_D → Sadece BM25'te = 1/62 = Orta

Final sıralama: B > A > D > C
```

**Neden iki yöntem birden?** Her ikisinin de güçlü ve zayıf yanları var:

| | Vector Search | BM25 |
|---|---|---|
| **Güçlü** | Eş anlamlıları bulur | Tam kelime eşleşmesi |
| **Zayıf** | Kısaltmaları kaçırabilir | Semantik anlam yaklamaz |

Birlikte kullanınca her ikisinin de güçlü yanlarını alırız.

### 7. Router (`detect_query_type` fonksiyonu)

Sorgudan hangi mevzuat türüne ait olduğunu otomatik tespit eder:

```
"Staj süresi ne kadar?"     → "staj" kelimesi    → Staj indeksi
"Lisans mezuniyet şartları"  → "lisans" kelimesi   → Lisans indeksi
"Bütçe planı nasıl yapılır?" → "bütçe" kelimesi    → Mali indeksi
"Yönetim kurulu ne yapar?"   → tür bulunamadı      → TÜM indekslerde ara
```

Bu optimizasyon sayesinde:
- **Hız artar:** 18 indeks yerine 1 indekste aranır
- **Doğruluk artar:** Lisans sorusuna yanlışlıkla lisansüstü kaynağı gelmez

### 8. LLM — Ollama + Qwen2.5:7b

Bulunan kaynakları kullanarak Türkçe cevap üreten dil modeli.

**Neden Qwen2.5:7b?**
- **7 milyar parametre:** 3B'den çok daha kaliteli Türkçe cevaplar
- **Quantized:** Sıkıştırılmış model (~4.7 GB)
- **Multilingual:** Türkçe performansı çok iyi
- **GPU destekli:** RTX 5090 ile hızlı cevap üretimi
- **Ollama entegrasyonu:** Kolay kurulum, API üzerinden çalışır

**System Prompt neden önemli?** LLM'e sıkı format kuralları verilir:
- SADECE kaynaklardaki bilgiyi kullan (hallüsinasyon önleme)
- Bilgi bulamazsan "bilgi bulunamadı" de, başka bir şey ekleme
- Her bilginin yanına kaynak + madde numarası yaz
- Kısa ve net cevap ver, gereksiz tekrar yapma

### 9. Concurrency (Eşzamanlılık) Yönetimi

**Problem:** 100 kullanıcı aynı anda soru sorarsa ne olur?

**Çözüm:** `asyncio.Semaphore` ile LLM çağrıları kuyruğa alınır:

```
MAX_CONCURRENT_LLM = 4 (aynı anda max 4 LLM çağrısı)

Kullanıcı 1 → [LLM çalışıyor]
Kullanıcı 2 → [LLM çalışıyor]
Kullanıcı 3 → [LLM çalışıyor]
Kullanıcı 4 → [LLM çalışıyor]
Kullanıcı 5 → [Kuyrukta bekliyor...]  ← Semaphore engeller
Kullanıcı 6 → [Kuyrukta bekliyor...]
```

Bu sayede sunucu çökmez, her kullanıcı sırasını bekler.

---

## 🔄 Veri Akışı: Sorudan Cevaba

Bir kullanıcı "Staj kaç gün?" diye sorduğunda neler olur:

```
1. HTTP İSTEĞİ
   Tarayıcı → POST /api/chat → FastAPI alır

2. QUERY REWRITING (Yeni!)
   Kısa sorgu mu? (<5 kelime) → Ollama ile genişlet
   "staj süresi" → "Staj süresi ne kadardır ve nerede yapılır?"
   Cache kontrol: Aynı soru daha önce sorulmuş mu?

3. ROUTER
   "staj" kelimesi tespit edildi → Staj indeksine yönlendir

4. EMBEDDING
   Soru → BGE-M3 → [0.12, -0.34, ...] 1024 boyutlu vektör

5. VECTOR SEARCH (ChromaDB)
   Soru vektörü vs kayıtlı vektörler → En benzer 8 chunk

6. BM25 SEARCH
   "staj kaç gün" kelimeleri → En alakalı 8 chunk

7. RRF FUSION
   Vektör + BM25 sonuçları birleştirilir → Top 8

8. RERANKER (Yeni!)
   BGE-reranker-v2-m3 ile (soru, chunk) çiftlerini skorla
   Top 8 → En iyi 5 sonuç

9. LLM CEVAP (Ollama/Qwen2.5:7b)
   5 kaynak + soru → System Prompt ile → Türkçe cevap

10. GÖSTER
    "Madde 5'e göre, staj süresi 40 iş günüdür..."
    + Kaynak badge'leri (hangi PDF'den, hangi maddeden)
    + Süre bilgisi (ör: 23400 ms)
```

---

## 📁 Dosya ve Klasör Yapısı

```
SUBUAGENT/
├── README.md                    ← Bu dosya (ana dokümantasyon)
├── requirements.txt             ← Python bağımlılıkları
├── run.py                       ← Giriş noktası (python run.py)
├── .env.example                 ← Örnek ortam değişkenleri
├── .gitignore
│
├── app/                         ← Ana uygulama paketi
│   ├── __init__.py
│   ├── main.py                  ← FastAPI app, lifespan, middleware
│   ├── config.py                ← Tüm sabitler, model adları, regex
│   ├── models.py                ← Pydantic request/response modelleri
│   ├── routes.py                ← API endpoint'leri
│   ├── state.py                 ← Paylaşılan durum ve concurrency
│   │
│   ├── core/                    ← RAG motoru bileşenleri
│   │   ├── pdf_parser.py        ← PDF okuma, OCR, metin temizleme
│   │   ├── chunker.py           ← Madde bazlı metin bölme
│   │   ├── embeddings.py        ← Embedding model (BGE-M3)
│   │   ├── search.py            ← Vector + BM25 + Hybrid search
│   │   ├── reranker.py          ← CrossEncoder reranker
│   │   ├── router.py            ← Sorgu yönlendirme
│   │   ├── llm.py               ← LLM cevap üretimi + query rewriting
│   │   └── indexer.py           ← Index oluşturma ve yükleme
│   │
│   └── utils/                   ← Yardımcı fonksiyonlar
│       └── helpers.py           ← Ollama check, hash, dosya analizi
│
├── static/                      ← Frontend
│   └── index.html               ← Chat arayüzü
│
├── docs/                        ← Ek dokümantasyon
│   ├── deployment.md            ← Sunucu deploy rehberi
│   └── pipeline.md              ← Pipeline iyileştirmeleri
│
└── data/                        ← Otomatik oluşturulur (.gitignore'da)
    ├── chroma_db/               ← Vektör veritabanı (ChromaDB)
    ├── bm25_index.pkl           ← BM25 anahtar kelime indeksi
    ├── pdf_hashes.json          ← PDF değişiklik takibi
    └── query_cache.json         ← Query rewriting önbelleği
```

### Modüller Ne İş Yapar?

| Modül | Sorumluluk |
|---|---|
| `app/main.py` | FastAPI uygulaması, lifespan, CORS middleware |
| `app/config.py` | Tüm sabitler, model adları, regex pattern'ları, dizin yolları |
| `app/models.py` | Pydantic request/response modelleri |
| `app/routes.py` | API endpoint'leri (`/api/chat`, `/api/health`, `/api/rebuild`) |
| `app/state.py` | Paylaşılan state, semaphore, HTTP client |
| `app/core/pdf_parser.py` | PDF okuma, OCR, metin temizleme, markdown dönüşüm |
| `app/core/chunker.py` | Madde bazlı metin bölme, fallback chunking |
| `app/core/embeddings.py` | BGE-M3 embedding modeli (singleton) |
| `app/core/search.py` | Vector, BM25 ve Hybrid search (RRF fusion) |
| `app/core/reranker.py` | CrossEncoder reranker |
| `app/core/router.py` | Sorgu türü tespiti ve doğru index'e yönlendirme |
| `app/core/llm.py` | Query rewriting (cache) + LLM cevap üretimi |
| `app/core/indexer.py` | ChromaDB/BM25 index oluşturma ve yükleme |
| `app/utils/helpers.py` | Ollama bağlantı kontrolü, PDF hash, dosya adı analizi |
| `static/index.html` | Chat arayüzü, sidebar, responsive tasarım |

---

## 📥 Kurulum

### Gereksinimler

| Gereksinim | Minimum | Önerilen |
|---|---|---|
| **Python** | 3.9+ | 3.11+ |
| **RAM** | 8 GB | 16+ GB |
| **Disk** | 5 GB boş | 10 GB boş |
| **Ollama** | Kurulu | Kurulu |
| **İnternet** | Sadece ilk kurulum | Sadece ilk kurulum |

### Adım Adım Kurulum

```powershell
# 1. Ollama'yı kurun (https://ollama.com adresinden indirin)
#    Kurulduktan sonra model çekin:
ollama pull qwen2.5:7b

# 2. Proje klasörüne gidin
cd "C:\Users\<KullanıcıAdınız>\Desktop\SUBUAGENT"

# 3. (Önerilen) Sanal ortam oluşturun
python -m venv venv
.\venv\Scripts\activate

# 4. Bağımlılıkları yükleyin
pip install -r requirements.txt
```

> **💡 İpucu:** `venv` (sanal ortam) nedir? Python projelerinin bağımlılıklarını izole eder. Böylece bu projenin paketleri bilgisayarınızdaki diğer Python projelerini etkilemez. Zorunlu değildir ama önerilir.

### PDF'leri Hazırlama

Mevzuat PDF dosyalarını şu klasöre koyun:

- **Yerel:** `C:\Users\<KullanıcıAdınız>\Desktop\mevzuat\`
- **Sunucu:** `/home/canerkulac/CANER/mevzuat/`

Sistem bu klasördeki tüm `.pdf` uzantılı dosyaları otomatik bulur ve türlerine göre sınıflandırır (dosya adından tespit eder).

---

## ▶️ Çalıştırma

### Her Seferinde Yapılacaklar

```powershell
# 1. Ollama'nın çalıştığından emin olun
ollama serve
# "bind: address already in use" hatası alırsanız zaten çalışıyor demektir ✅

# 2. Uygulamayı başlatın
cd "C:\Users\<KullanıcıAdınız>\Desktop\SUBUAGENT"
python run.py
```

Tarayıcıda açın: **Yerel:** `http://localhost:8000` | **Sunucu:** `http://10.80.0.175:8000`

> **Not:** `ollama serve` yazmanıza gerek olmayabilir. Windows'ta Ollama genellikle sistem başlatıldığında otomatik çalışır. Hata alıyorsanız zaten çalışıyordur.

### İlk Çalıştırma

1. Tarayıcıda `http://localhost:8000` açın
2. Sol menüden **"Veritabanı Oluştur"** butonuna tıklayın
3. Sistem PDF'leri okuyacak, embedding'leri hesaplayacak (CPU'da 10-30 dk sürebilir)
4. İlerleme durumunu sidebar'da görebilirsiniz
5. Tamamlandığında soru sormaya başlayın

### Sonraki Çalıştırmalar

PDF'lerde değişiklik yoksa veritabanı **yeniden oluşturulmaz**. Sistem, SSD'deki mevcut indeksleri yükleyip doğrudan kullanır. Konsolda `✅ X indeks yüklendi` mesajını göreceksiniz.

---

## 🎛️ Arayüz Kontrolleri

### Sol Menü (Sidebar)

| Kontrol | Açıklama |
|---|---|
| **Ollama Durumu** | Ollama bağlantısı ve model kontrolü (yeşil = bağlı, sarı = sorun) |
| **PDF Durumu** | Kaç PDF dosyası algılandığı |
| **Veritabanı Durumu** | ChromaDB ve BM25 indekslerinin durumu |
| **Veritabanı Oluştur** | PDF'lerden indeks oluşturma butonu |
| **Benzerlik Eşiği** | Sonuç filtreleme hassasiyeti (slider) |
| **Debug Modu** | Arama detaylarını göster/gizle (toggle) |

### Benzerlik Eşiği Ne İşe Yarar?

Bu slider, vektör aramanın minimum benzerlik skorunu belirler:

| Değer | Etki | Ne Zaman Kullanılır |
|---|---|---|
| **0.0** (varsayılan) | Filtre yok, tüm sonuçlar gelir | Genel kullanım |
| **0.1 - 0.3** | Çok alakasız sonuçları eler | Çok fazla gereksiz sonuç geliyorsa |
| **0.4 - 0.6** | Sadece alakalı sonuçlar | Daha kesin cevaplar istiyorsanız |
| **0.7+** | Çok sıkı, mükemmel eşleşmeler | Kullanmayın — çoğu sonucu kaçırır |

> **💡 İpucu:** Emin değilseniz 0.0'da bırakın. Sistem kendi içinde RRF ile en alakalı sonuçları üste çıkarır.

### Debug Modu

Açıldığında her cevabın altında şunları görürsünüz:
- Hangi indekse yönlendirildiği (Router çıktısı)
- Kaç sonuç bulunduğu
- Sonuçların RRF skorları
- Kaynak detayları
- Toplam süre (ms)

---

## 💾 Kalıcı Veri (Persistent RAG)

### Neler SSD'ye Kaydedilir?

| Dosya | İçerik | Boyut (tahmini) |
|---|---|---|
| `chroma_db/` | Metin chunk'ları + embedding vektörleri | 50MB - 500MB |
| `bm25_index.pkl` | BM25 kelime frekans indeksi | ~5 MB |
| `pdf_hashes.json` | PDF dosyalarının MD5 hash'leri | <1 KB |

### Neler RAM'e Yüklenir? (Her Başlatmada)

| Bileşen | Boyut | Neden RAM'de? |
|---|---|---|
| E5-small (embedding) | ~120 MB | Soruyu vektöre çevirmek için (CPU RAM — varsayılan, sunucuda GPU VRAM) |
| Qwen2.5:7b (Ollama) | ~4.7 GB | Cevap üretmek için (GPU varsa VRAM, yoksa RAM) |
| ChromaDB + BM25 | ~100-500 MB | Arama yapmak için |

**Analoji:**
- **SSD** = Kütüphanedeki kitaplar (kalıcı veri) 📚
- **RAM** = Kütüphanecinin masası ve kafası (aktif çalışma alanı) 🧑‍🏫

Kitapları her gün yeniden yazmak gerekmez (SSD'de kalır), ama kütüphaneci her gün göreve başlamalıdır (RAM'e yüklenir).

### Yeniden İndeksleme Ne Zaman Gerekir?

Sistem PDF dosyalarını **MD5 hash** ile takip eder:
- ✅ PDF'ler değişmediyse → mevcut indeksler kullanılır (hızlı başlangıç)
- 🔄 Yeni PDF eklendi/silindi/değiştirildi → "Veritabanını Yeniden Oluştur" butonuna tıklayın

**MD5 Hash nedir?** Her dosyanın benzersiz parmak izi. Dosya 1 byte bile değişse hash tamamen farklı olur. Sistem bu hash'leri karşılaştırarak değişiklik tespit eder.

---

## ⚡ Performans ve Bellek

### Beklenen Cevap Süreleri

| İşlem | CPU (tipik) | GPU (RTX 5090) |
|---|---|---|
| **Bir soruya cevap** | 15-60 saniye | 10-25 saniye |
| **Veritabanı oluşturma** (103 PDF) | 10-30 dakika | ~60 saniye |
| **Embedding hesaplama** | ~50 chunk/sn | ~300 chunk/sn |

> **Not:** İlk soru biraz daha yavaş olabilir çünkü Ollama, LLM modelini GPU VRAM'e yükler.

### RAM Kullanımı

**GPU'lu sunucu (ör: RTX 5090):**

| Bileşen | Tahmini Kullanım |
|---|---|
| Ubuntu OS | ~2-3 GB RAM |
| Ollama + Qwen2.5:7b | ~4.7 GB GPU VRAM |
| E5-small embedding | ~120 MB GPU VRAM (sunucuda `cuda` olarak değiştirilir) |
| Python + FastAPI + ChromaDB | ~500 MB - 1 GB RAM |
| **Toplam RAM** | **~4-5 GB** |
| **Toplam GPU VRAM** | **~5 GB / 32 GB** |

**CPU-only (yerel geliştirme):**

| Bileşen | Tahmini Kullanım |
|---|---|
| Ollama + Qwen2.5:7b | ~4.7 GB RAM |
| E5-small embedding | ~120 MB RAM (varsayılan `cpu` modunda) |
| Python + FastAPI + ChromaDB | ~500 MB - 1 GB RAM |
| **Toplam RAM** | **~6-7 GB** |

> **Not:** Yerel kodda embedding `device="cpu"` olarak ayarlıdır. Sunucuda GPU kullanmak için `README2.md`'deki deploy adımlarına bakın.

### Kod Optimizasyonları

| Optimizasyon | Nerede | Etkisi |
|---|---|---|
| `torch.no_grad()` | Embedding hesaplama | Gradient hesaplama kapalı → RAM tasarrufu |
| `torch.set_num_threads(4)` | Global | CPU çekirdek kullanımını sınırla |
| `batch_size = 8` | Embedding indexing | CPU'da optimal batch boyutu |
| `normalize_embeddings=True` | Embedding | Cosine similarity için normalize et |
| `Semaphore(4)` | LLM çağrıları | Max 4 eşzamanlı LLM → RAM taşması yok |
| `num_ctx: 4096` | LLM | Bağlam penceresi — yeterli ama aşırı değil |
| `chunk[:1000]` | LLM prompt | Her chunk max 1000 karakter → prompt sınırlı |

---

## 📦 Taşıma ve Paylaşım

### Sistemi Başka Bilgisayara Aktarma

USB flash diske şunları kopyalayın:

```
USB/
├── SUBUAGENT/          ← Tüm klasör (data/ hariç*)
│   ├── main.py
│   ├── rag_engine.py
│   ├── requirements.txt
│   └── static/
└── mevzuat/            ← PDF klasörü
```

> **\*`data/` klasörünü kopyalamayı tercih edebilirsiniz.** Eğer kopyalarsanız hedef makinede veritabanı yeniden oluşturmaya gerek kalmaz. Ancak GPU'lu bir makinede test etmek istiyorsanız, veritabanını orada yeniden oluşturmak daha performanslıdır.

### Veritabanını Birine Verme (Farklı LLM ile)

RAG veritabanı (`data/` klasörü) **LLM'den bağımsızdır**. Alan kişi:

| Değiştirilebilir | Nasıl |
|---|---|
| ✅ **LLM modeli** | `rag_engine.py` satır 33: `LLM_MODEL = "qwen2.5:14b"` veya `"llama3.2"` vb. |
| ✅ **Ollama URL** | `rag_engine.py` satır 32: farklı sunucu adresi |
| ⚠️ **Embedding modeli** | DEĞİŞTİRMEMELİ — yoksa veritabanını sıfırdan oluşturması gerekir |

**Neden embedding modeli değiştirilemez?** Çünkü ChromaDB'deki vektörler `multilingual-e5-small` ile oluşturuldu. Farklı bir model farklı boyutlu veya farklı uzayda vektörler üretir → arama sonuçları anlamsız çıkar.

---

## ❓ Sık Sorulan Sorular

### "Her çalıştırmada yeniden mi indeksliyor?"
**Hayır.** PDF'ler değişmediyse mevcut indeksler `data/` klasöründen yüklenir. Sadece ilk seferde veya PDF değişikliğinde yeniden indekslenir.

### "İlk soru neden yavaş?"
İlk soruda Ollama, LLM modelini (Qwen2.5:7b) GPU VRAM'e yükler. Bu tek seferlik bir işlem. Sonraki sorular daha hızlıdır.

### "İnternet gerekli mi?"
Sadece ilk kurulumda (Ollama modeli ve Python paketleri indirmek için). Sonrasında tamamen offline çalışır.

### "'Bilgi bulunamadı' diyor ama bilgi var?"
1. Benzerlik eşiğini 0.0'a düşürün
2. Debug modunu açıp hangi indekste aradığını kontrol edin
3. PDF'in `Desktop/mevzuat/` klasöründe olduğundan emin olun
4. Veritabanını yeniden oluşturun

### "İndeks sayısı az değil mi 103 PDF için?"
İndeks sayısı = tür sayısı (Lisans, Lisansüstü, Staj, BAP, Yaz Okulu, Disiplin, Sınav, Kayıt, Değerlendirme, Çift Anadal, Muafiyet, Bitirme, Personel, İdari, Merkez, Kalite, Bilgi Güvenliği, Mali — toplam 18 tür), PDF sayısı değil. 103 PDF **türüne göre** gruplanır. Tüm PDF'ler bir türle eşleşmeyebilir, eşleşmeyenler "Genel" türüne atanır. Her indekste onlarca PDF'den yüzlerce chunk bulunur.

### "Sunucuya nasıl deploy edilir?"
Detaylı rehber için `README2.md` dosyasına bakın. **Önemli:** Sunucuda `WORKERS=1 python main.py` şeklinde çalıştırın veya `main.py`'deki `workers` değerini `1` yapın. Varsayılan kod `workers=4` içerir, ancak çoklu worker RAG state paylaşım sorununa neden olur (rebuild bir worker'da yapılınca diğerleri görmez).

### "GPU kullanıyor mu?"
- **Ollama (LLM):** GPU varsa otomatik kullanır. Kontrol: `ollama ps`
- **Embedding:** Yerel kodda `device="cpu"` olarak ayarlıdır. Sunucuda GPU kullanmak için `rag_engine.py` satır 495'te `device = "cuda" if torch.cuda.is_available() else "cpu"` olarak değiştirin (bkz. `README2.md` Adım 4)

---

## 📖 Kavramlar Sözlüğü

Projede geçen teknik terimlerin açıklamaları:

| Terim | Açıklama |
|---|---|
| **RAG** | Retrieval-Augmented Generation — belge arayarak cevap üreten AI sistemi |
| **LLM** | Large Language Model — dil anlayan ve üreten yapay zeka modeli (ör: Qwen, GPT) |
| **Embedding** | Metin → sayısal vektör dönüşümü. Anlamsal benzerlik ölçmek için kullanılır |
| **Vektör** | Çok boyutlu sayı dizisi. Metni temsil eder (ör: 384 boyutlu dizi) |
| **Chunk** | Büyük metni küçük parçalara bölme. "Madde" bazlı veya sabit boyutlu olabilir |
| **ChromaDB** | Vektör veritabanı — embedding'leri depolar ve benzerlik araması yapar |
| **BM25** | Best Match 25 — kelime frekansına dayalı klasik arama algoritması |
| **RRF** | Reciprocal Rank Fusion — farklı arama sonuçlarını birleştirme yöntemi |
| **Cosine Similarity** | İki vektör arasındaki açıyı ölçen benzerlik metriği (1.0 = aynı, 0.0 = ilgisiz) |
| **Collection** | ChromaDB'de bir veri grubu. Her mevzuat türü bir collection'dır |
| **Ollama** | LLM modellerini yerel olarak çalıştıran sunucu yazılımı |
| **Quantized** | Model sıkıştırma — daha az RAM kullanır, biraz kalite kaybı |
| **FastAPI** | Python web framework — async, production-grade HTTP sunucu |
| **Async** | Asenkron programlama — birden fazla işi aynı anda yürütme |
| **Semaphore** | Eşzamanlı işlem sayısını sınırlayan mekanizma |
| **OCR** | Optical Character Recognition — görüntüden metin okuma |
| **Hallüsinasyon** | LLM'in bilmediği şeyleri uydurması — RAG ile minimize edilir |
| **Persistent** | Kalıcı — sunucu kapatılsa bile verilerin korunması |
| **Hash (MD5)** | Dosyanın benzersiz parmak izi — değişiklik tespiti için kullanılır |
| **Reranker** | İlk arama sonuçlarını CrossEncoder ile yeniden skorlayarak sıralayan model |
| **CrossEncoder** | (soru, metin) çiftini birlikte değerlendiren derin öğrenme modeli |
| **Query Rewriting** | Kısa/belirsiz sorguları LLM ile genişleterek arama kalitesini artırma tekniği |
| **Query Cache** | Daha önce genişletilmiş sorguların JSON dosyasında saklanması |

---

## 🛠️ Kullanılan Teknolojiler

| Teknoloji | Versiyon | Rolü |
|---|---|---|
| Python | 3.9+ | Programlama dili |
| FastAPI | ≥0.115 | HTTP sunucu + API |
| Uvicorn | ≥0.32 | ASGI sunucu (FastAPI'yi çalıştırır) |
| Ollama + Qwen2.5:7b | - | Yerel LLM (cevap üretimi, GPU destekli) |
| ChromaDB | ≥0.5 | Vektör veritabanı (kalıcı) |
| sentence-transformers | ≥3.0 | Embedding + Reranker modeli yükleme |
| BAAI/bge-m3 | - | Çok dilli embedding modeli (1024 boyut) |
| BAAI/bge-reranker-v2-m3 | - | CrossEncoder reranker modeli |
| rank-bm25 | ≥0.2 | BM25 anahtar kelime araması |
| pdfplumber | ≥0.11 | PDF metin ve tablo çıkarma |
| pytesseract | ≥0.3 | OCR (taranmış PDF'ler için) |
| httpx | ≥0.27 | Async HTTP client (Ollama API çağrıları) |
| Pillow | ≥10.0 | Görüntü işleme (OCR için) |

---

*SUBÜ Mevzuat Asistanı v2.2 — FastAPI + Qwen2.5:7b + BGE-M3 + Reranker + Query Rewriting + Hybrid Search + GPU — Tamamen yerel, gizlilik odaklı, Türkçe mevzuat soru-cevap sistemi.*

> **📌 Ek Dokümanlar:** Sunucu deploy rehberi için `docs/deployment.md`, PDF işleme iyileştirmeleri için `docs/pipeline.md` dosyalarına bakınız.
