# SUBÜ Mevzuat RAG Chatbotu — Ubuntu Sunucusuna Deploy Rehberi

Bu rehber, SUBUAGENT projesinin Windows bilgisayarından Ubuntu sunucusuna (GPU destekli) deploy edilme sürecini adım adım anlatmaktadır.

---

## 📋 Başlangıç Durumu

| Öğe | Detay |
|-----|-------|
| **Windows'taki proje** | `C:\Users\Fuat Caner\Desktop\SUBUAGENT\` |
| **Mevzuat PDF'leri** | `C:\Users\Fuat Caner\Desktop\mevzuat\` (103 adet PDF) |
| **Hedef sunucu** | Ubuntu 22.04, IP: `10.80.0.175` |
| **Sunucu GPU** | NVIDIA GeForce RTX 5090 (32GB VRAM) |
| **SSH kullanıcısı** | `canerkulac` |
| **Hedef klasör** | `/home/canerkulac/CANER/` |

### Düşünce Süreci

> **Neden sunucu?** Proje, embedding modeli ve LLM kullanıyor. Windows'ta CPU'da çalışıyor, yavaş. Sunucudaki RTX 5090 GPU ile embedding hesaplamaları çok daha hızlı olacak.
>
> **Neden CANER klasörü?** Hem proje dosyaları hem mevzuat PDF'leri tek bir yerde organize olsun. Proje PDF'leri ayrı bir klasörden okuyor, bu yapı bunu destekliyor.

---

## 🔗 Adım 1: Sunucu Bağlantısını Test Et

### Düşünce
> Önce sunucuya erişebildiğimizden emin olmamız gerekiyor. VPN (GlobalProtect) üzerinden bağlantı var mı?

### Komutlar

```powershell
# Sunucuya ping at — erişilebilir mi?
ping -n 3 10.80.0.175
```

**Beklenen çıktı:**
```
Reply from 10.80.0.175: bytes=32 time=29ms TTL=62
```

> ✅ Sunucu yanıt verdi, ağ bağlantısı çalışıyor.

---

## 📦 Adım 2: Dosyaları Sunucuya Aktar (SFTP)

### Düşünce
> Windows'tan SSH/SCP kullanmak interaktif şifre girişinde sorun çıkarabilir. Python'un `paramiko` kütüphanesi ile programatik SFTP bağlantısı yaparak dosyaları güvenle aktarabiliriz.

### Hazırlık — Paramiko Kurulumu

```powershell
pip install paramiko
```

### Deploy Script'i

`deploy_to_server.py` adında bir script oluşturuyoruz:

```python
import paramiko
import os

HOST = "10.80.0.175"
USERNAME = "canerkulac"
PASSWORD = "şifreniz"
REMOTE_BASE = "/home/canerkulac/CANER"

PROJECT_DIR = r"C:\Users\Fuat Caner\Desktop\SUBUAGENT"
MEVZUAT_DIR = r"C:\Users\Fuat Caner\Desktop\mevzuat"
SKIP = {"__pycache__", ".git", "data"}  # Bunları aktarmaya gerek yok

# SSH bağlantısı kur
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect(HOST, username=USERNAME, password=PASSWORD, timeout=15)

# Klasörleri oluştur
ssh.exec_command(f"mkdir -p {REMOTE_BASE}/SUBUAGENT")
ssh.exec_command(f"mkdir -p {REMOTE_BASE}/mevzuat")

# SFTP ile dosyaları aktar
sftp = ssh.open_sftp()

# Proje dosyalarını yükle (__pycache__ ve data hariç)
for item in os.listdir(PROJECT_DIR):
    if item in SKIP:
        continue
    local = os.path.join(PROJECT_DIR, item)
    remote = f"{REMOTE_BASE}/SUBUAGENT/{item}"
    if os.path.isfile(local):
        sftp.put(local, remote)
        print(f"Yüklendi: {item}")

# static/ klasörünü yükle
sftp.mkdir(f"{REMOTE_BASE}/SUBUAGENT/static")
for item in os.listdir(os.path.join(PROJECT_DIR, "static")):
    local = os.path.join(PROJECT_DIR, "static", item)
    sftp.put(local, f"{REMOTE_BASE}/SUBUAGENT/static/{item}")

# Mevzuat PDF'lerini yükle (103 adet)
for pdf in os.listdir(MEVZUAT_DIR):
    sftp.put(os.path.join(MEVZUAT_DIR, pdf), f"{REMOTE_BASE}/mevzuat/{pdf}")
    print(f"Yüklendi: {pdf}")

sftp.close()
ssh.close()
```

### Düşünce — Neden `data/` klasörünü aktarmıyoruz?

> `data/` klasöründe Windows'ta oluşturulmuş ChromaDB ve BM25 indeksleri var. Bunlar:
> 1. Windows yollarına göre oluşturulmuş
> 2. CPU ile hesaplanmış embedding'ler içeriyor
> 3. Sunucuda GPU ile yeniden oluşturacağız
>
> Bu yüzden `data/` klasörünü aktarmak gereksiz, hatta sorun çıkarabilir.

### Çalıştır

```powershell
python deploy_to_server.py
```

**Sonuç:** 108 dosya (25MB), sunucuya başarıyla aktarıldı.

```
/home/canerkulac/CANER/
├── SUBUAGENT/          # Proje dosyaları
│   ├── main.py
│   ├── rag_engine.py
│   ├── requirements.txt
│   ├── README.md
│   └── static/
│       └── index.html
└── mevzuat/            # 103 PDF dosyası
    ├── KYS.YNG.001_0 KARİYER TEMSİLCİSİ YÖNERGESİ.pdf
    ├── KYS.YNG.002_0 TEKNOLOJİ TRANSFER OFİSİ YÖNERGESİ.pdf
    └── ... (toplam 103 dosya)
```

---

## 🖥️ Adım 3: Sunucuda Ortamı Hazırla

### Düşünce
> Sunucuda Python 3.10 var ama `pip3` ve `python3-venv` eksik olabilir. Ayrıca PDF'lerden metin çıkarmak için `tesseract-ocr` gerekiyor (özellikle taranmış PDF'ler için).

### SSH ile Sunucuya Bağlan

```bash
ssh canerkulac@10.80.0.175
# Şifreyi girin
```

Veya Termius gibi bir GUI SSH istemcisi kullanabilirsiniz.

### Sistem Paketlerini Kur

```bash
# pip3 ve venv paketlerini yükle
sudo apt update
sudo apt install -y python3-venv python3-pip

# OCR için tesseract kur (Türkçe dil paketi dahil)
sudo apt install -y tesseract-ocr tesseract-ocr-tur
```

### Python Sanal Ortam Oluştur

```bash
cd /home/canerkulac/CANER/SUBUAGENT

# Sanal ortam oluştur
python3 -m venv venv

# Aktifleştir
source venv/bin/activate

# pip'i güncelle
pip install --upgrade pip

# Bağımlılıkları yükle (bu birkaç dakika sürebilir)
pip install -r requirements.txt
```

### Düşünce — Bağımlılıklar ne kadar sürer?

> `requirements.txt` şunları içeriyor:
> - `torch` (~2GB indirme, GPU destekli versiyonu otomatik yüklenir)
> - `transformers`, `sentence-transformers` (embedding modeli için)
> - `chromadb` (vektör veritabanı)
> - `fastapi`, `uvicorn` (web sunucu)
> - `pdfplumber`, `pytesseract` (PDF okuma)
>
> İlk kurulum internet hızına bağlı olarak 3-10 dakika sürebilir.

### GPU Doğrulama

```bash
# GPU'nun PyTorch tarafından görüldüğünü doğrula
python3 -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
"
```

**Beklenen çıktı:**
```
PyTorch: 2.10.0+cu128
CUDA: True
GPU: NVIDIA GeForce RTX 5090
```

---

## ⚙️ Adım 4: Proje Yapılandırmasını Sunucuya Göre Düzenle

### Düşünce
> `rag_engine.py` dosyasında 3 önemli ayar Windows'a göre yazılmış, sunucuya göre değiştirmemiz gerekiyor:
> 1. **PDF_FOLDER**: Windows masaüstü yolu → sunucu yolu
> 2. **Embedding device**: `cpu` → `cuda` (GPU kullanmak için)
> 3. **Thread sayısı**: Sunucu daha güçlü, artırabiliriz

### Değişiklik 1: PDF Yolunu Güncelle

`rag_engine.py` dosyasında satır 26:

```python
# ESKİ (Windows yolu):
PDF_FOLDER = HOME / "Desktop" / "mevzuat"

# YENİ (sunucu yolu):
PDF_FOLDER = Path("/home/canerkulac/CANER/mevzuat")
```

**Terminal komutu ile:**
```bash
cd /home/canerkulac/CANER/SUBUAGENT
sed -i 's|PDF_FOLDER = HOME / "Desktop" / "mevzuat"|PDF_FOLDER = Path("/home/canerkulac/CANER/mevzuat")|' rag_engine.py
```

### Değişiklik 2: GPU'yu Etkinleştir

`rag_engine.py` dosyasında embedding model yükleme kısmı (~satır 344):

```python
# ESKİ:
device = "cpu"

# YENİ:
device = "cuda" if torch.cuda.is_available() else "cpu"
```

**Terminal komutu ile:**
```bash
sed -i 's|device = "cpu"|device = "cuda" if torch.cuda.is_available() else "cpu"|' rag_engine.py
```

### Değişiklik 3: Thread Sayısını Artır

```bash
sed -i 's|min(4, os.cpu_count() or 4)|min(8, os.cpu_count() or 8)|g' rag_engine.py
```

### 🐛 Kritik Bug Fix: `build_vector_stores` Fonksiyonu

### Düşünce
> Testlerde fark ettim ki chatbot hiçbir soruya cevap veremiyordu — her seferinde "bilgi bulunamadı" diyordu. Debug yapınca gördüm ki `build_vector_stores` fonksiyonu ChromaDB'ye veriyi yazıyor ama **collection nesnelerini return dict'ine eklemiyordu**. Yani fonksiyon her zaman boş dict `{}` döndürüyordu.

`rag_engine.py` dosyasında `build_vector_stores` fonksiyonunun for döngüsünün sonuna şu satırı ekleyin:

```python
# for doc_type, docs in type_docs.items(): döngüsünün SONUNA ekle
# (return collections satırından ÖNCE)
        collections[doc_type] = collection  # ← BU SATIR EKSİKTİ!

    return collections
```

### Değişiklik 4: `load_existing_indices` Key Matching Fix

### Düşünce
> Yeni ChromaDB sürümünde `list_collections()` string döndürebiliyor (eski sürümde obje döndürüyordu). Ayrıca collection isimlerini TYPE_KEYWORDS anahtarlarına eşlerken `replace("_", " ")` yapılıyordu ki bu yanlış eşleşmelere sebep oluyordu. Doğrudan `suffix == normalized` karşılaştırması daha güvenilir.

```python
# ESKİ (sorunlu):
col_name = col.name if hasattr(col, "name") else str(col)
type_name = col_name.replace("mevzuat_", "").replace("_", " ").strip()
if normalized.replace("_", " ").strip().lower() == type_name.lower():

# YENİ (düzeltilmiş):
col_name = col if isinstance(col, str) else (col.name if hasattr(col, "name") else str(col))
suffix = col_name[len("mevzuat_"):]
if normalized == suffix:
```

### Değişiklik 5: Worker Sayısını 1 Yap

### Düşünce
> `main.py`'de `workers=4` olarak ayarlanmış. Bu 4 ayrı process başlatıyor ve her biri kendi belleğinde çalışıyor. Rebuild bir process'te yapılınca diğer 3'ü bunu görmüyor — kullanıcı bağlantının hangi process'e düştüğüne göre çalışıyor veya çalışmıyor. FastAPI async mimarisi zaten tek process'te yüzlerce eşzamanlı bağlantıyı kaldırır.

`main.py` satır 399:

```python
# ESKİ:
workers=int(os.getenv("WORKERS", "4")),

# YENİ:
workers=1,
```

```bash
sed -i 's|workers=int(os.getenv("WORKERS", "4"))|workers=1|' main.py
```

> **Not:** Bu değişiklik sunucu üzerinde yapılır. Yerel geliştirme kodunda `workers=4` varsayılan olarak kalabilir.

---

## 🤖 Adım 5: Ollama Kurulumu (LLM için)

### Düşünce
> Sistem, cevap üretmek için Ollama üzerinden LLM kullanıyor. Sunucuda Ollama yoksa kurmamız ve modeli çekmemiz gerekiyor.

### Ollama'yı Kontrol Et / Kur

```bash
# Kontrol
ollama --version

# Eğer yoksa kur
curl -fsSL https://ollama.com/install.sh | sudo sh

# Servisi başlat
sudo systemctl start ollama

# qwen2.5:7b modelini çek (~4.7 GB)
ollama pull qwen2.5:7b

# Doğrula
ollama list
```

**Beklenen çıktı:**
```
NAME           SIZE      MODIFIED
qwen2.5:7b     4.7 GB    Just now
```

---

## 🚀 Adım 6: Uygulamayı Başlat

### Düşünce
> `nohup` komutu ile uygulamayı başlatacağız. Bu sayede SSH bağlantısı kopsa bile uygulama çalışmaya devam edecek. Logları da bir dosyaya yazacağız.

### Eski İndeksleri Temizle

```bash
# Windows'tan gelen eski indeksler varsa sil
rm -rf /home/canerkulac/CANER/SUBUAGENT/data/chroma_db
rm -f /home/canerkulac/CANER/SUBUAGENT/data/bm25_index.pkl
rm -f /home/canerkulac/CANER/SUBUAGENT/data/pdf_hashes.json
```

### Uygulamayı Arka Planda Başlat

```bash
cd /home/canerkulac/CANER/SUBUAGENT
source venv/bin/activate
nohup python3 main.py > /tmp/subuagent.log 2>&1 &
echo "PID: $!"
```

### Başlangıcı Kontrol Et

```bash
# Logları izle
tail -f /tmp/subuagent.log

# Port dinliyor mu?
ss -tlnp | grep 8000

# Process çalışıyor mu?
ps aux | grep main.py
```

**Beklenen log çıktısı:**
```
INFO:rag_engine:Embedding modeli yüklendi: intfloat/multilingual-e5-small (device=cuda)
INFO:main:✅ Embedding modeli hazır.
WARNING:main:⚠️ Veritabanı bulunamadı. /api/rebuild ile oluşturun.
INFO:     Application startup complete.
```

---

## 🔨 Adım 7: RAG Veritabanını Oluştur (Rebuild)

### Düşünce
> Uygulama başladı ama henüz PDF'leri işlemedi. `/api/rebuild` endpoint'ini çağırarak 103 PDF'yi GPU ile hızlıca işleyeceğiz. Bu işlem:
> 1. PDF'leri okur ve metin çıkarır (pdfplumber + OCR)
> 2. Metinleri "Madde X" formatına göre chunk'lara böler
> 3. Her chunk için GPU'da embedding hesaplar
> 4. ChromaDB'ye vektörleri yazar
> 5. BM25 anahtar kelime indeksini oluşturur

```bash
curl -X POST http://localhost:8000/api/rebuild
```

**Beklenen çıktı:**
```json
{
  "success": true,
  "message": "Veritabanı başarıyla oluşturuldu.",
  "type_count": 7,
  "total_chunks": 2073,
  "elapsed_seconds": 57.8
}
```

> ✅ 103 PDF → 2073 chunk, GPU ile sadece ~58 saniyede tamamlandı!

---

## ✅ Adım 8: Test Et

### Sağlık Kontrolü

```bash
curl -s http://localhost:8000/api/health | python3 -m json.tool
```

**Beklenen çıktı:**
```json
{
    "status": "healthy",
    "ollama_ok": true,
    "db_ready": true,
    "collection_count": 7,
    "pdf_count": 103,
    "llm_model": "qwen2.5:7b",
    "embedding_model": "intfloat/multilingual-e5-small"
}
```

### Chat Testi

```bash
curl -s -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Staj süresi ne kadar?"}' | python3 -m json.tool
```

### Tarayıcıdan Erişim

Tarayıcınızda `http://10.80.0.175:8000` adresine gidin.
VPN bağlı olan herkes bu adrese erişebilir.

---

## 🛠️ Yönetim Komutları

```bash
# SSH ile bağlan
ssh canerkulac@10.80.0.175

# Sanal ortamı aktifleştir
cd /home/canerkulac/CANER/SUBUAGENT
source venv/bin/activate

# Logları izle
tail -f /tmp/subuagent.log

# Uygulamayı durdur
pkill -f "python3 main.py"

# Uygulamayı yeniden başlat
pkill -f "python3 main.py"
sleep 2
nohup python3 main.py > /tmp/subuagent.log 2>&1 &

# Veritabanını yeniden oluştur (yeni PDF ekledikten sonra)
curl -X POST http://localhost:8000/api/rebuild

# GPU durumunu kontrol et
nvidia-smi

# Disk kullanımını kontrol et
du -sh /home/canerkulac/CANER/*
```

---

## 📊 Sonuç Özeti

| Metrik | Değer |
|--------|-------|
| **Aktarılan dosya** | 108 (proje + 103 PDF) |
| **Toplam boyut** | ~25 MB |
| **GPU** | NVIDIA RTX 5090 (32GB VRAM) |
| **CUDA** | 12.8 / PyTorch 2.10.0+cu128 |
| **Embedding model** | BAAI/bge-m3 |
| **Embedding device** | CUDA (GPU) |
| **Reranker** | BAAI/bge-reranker-v2-m3 (CPU) |
| **Query Rewriting** | Ollama ile kısa sorgu genişletme + cache |
| **LLM** | qwen2.5:7b (Ollama) |
| **Workers** | 1 (tek process, GPU bellek optimizasyonu) |
| **İşlenen PDF** | 103 |
| **Oluşturulan chunk** | 2073 |
| **Rebuild süresi** | ~90 saniye |
| **Erişim URL** | `http://10.80.0.175:8000` |

### Karşılaşılan Sorunlar ve Çözümler

| Sorun | Neden | Çözüm |
|-------|-------|-------|
| SSH bağlantısı askıda kalıyor | Interaktif şifre girişi | Python paramiko ile programatik bağlantı |
| `python3-venv` yok | Ubuntu minimal kurulum | `sudo apt install python3-venv python3-pip` |
| `build_vector_stores` boş dönüyor | Collection nesneleri dict'e eklenmemiş | `collections[doc_type] = collection` satırı eklendi |
| "Veritabanı hazır değil" hatası | 4 worker, sadece 1'inde rebuild | `workers=1` yapıldı |
| `load_existing_indices` eşleşmiyor | ChromaDB API değişikliği (string vs obje) | Key matching mantığı düzeltildi |
| CUDA out of memory | `workers=4` ile 4 process GPU paylaşıyor | `workers=1` ile tek process, ~2.7 GB VRAM |
| "body stream already read" | Frontend'de Response iki kez okunuyor | `r.text()` ile tek okuma, `JSON.parse()` ile parse |
