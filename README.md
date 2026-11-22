# Firaza Order Extraction

Asisten input pesanan berbasis AI yang mengubah pesan customer berbahasa Indonesia menjadi data pesanan terstruktur untuk **Firaza**, bisnis retail hampers dan personalized gifts.

> Capstone Project Dicoding Bootcamp · ID Tim **DB15-I021**
> Tema: *AI-Assisted Custom Order Management: Natural Language Processing untuk Retail Hampers dan Personalized Gifts*

## Daftar Isi

1. [Project Overview](#1-project-overview)
2. [Features](#2-features)
3. [System Architecture](#3-system-architecture)
4. [Machine Learning Approach](#4-machine-learning-approach)
5. [Model Evaluation](#5-model-evaluation)
6. [Tech Stack](#6-tech-stack)
7. [Project Structure](#7-project-structure)
8. [Installation & Setup](#8-installation--setup)
9. [How to Use](#9-how-to-use)
10. [Limitations & Future Improvements](#10-limitations--future-improvements)
11. [Author & Acknowledgement](#11-author--acknowledgement)

---

## 1. Project Overview

### Latar belakang

Firaza menerima pesanan custom, misalnya sajadah, handuk, dan kado pernikahan. Informasi pesanan seperti nama personalisasi, produk, jumlah, dan kebutuhan produksi harus diterjemahkan admin dari percakapan customer menjadi detail pesanan, lalu dicatat melalui marketplace dan spreadsheet.

### Masalah

Proses manual tersebut berpotensi menimbulkan kesalahan pencatatan, informasi yang tidak lengkap, dan kesulitan melacak status pesanan. Langkah "teks bebas menjadi data terstruktur" adalah bagian yang paling menyita waktu dan paling rawan salah.

### Tujuan

Membangun asisten input pesanan yang membantu admin mengubah pesan customer menjadi ringkasan pesanan terstruktur, dengan prinsip bahwa **informasi yang tidak ada tidak ditebak** dan **admin selalu memverifikasi hasilnya**.

### Solusi

| Komponen | Peran |
|---|---|
| Model ekstraksi entitas (BiLSTM-CRF, dilatih dari nol) | Menemukan 8 jenis entitas pada pesan customer |
| Klasifier jenis pesanan (TF-IDF + Logistic Regression) | Menentukan salah satu dari 5 jenis pesanan |
| Aturan (normalizer, katalog, field wajib) | Merapikan nilai produk dan warna, serta menandai field wajib yang kosong atau nilai di luar katalog |
| Generative AI (Gemini) | Menyusun ringkasan pesanan dari JSON terstruktur, dengan cadangan ringkasan berbasis template |
| Admin | Memeriksa dan mengoreksi form sebelum ringkasan dibuat |

### Ruang lingkup

- **Di luar scope:** integrasi langsung WhatsApp atau marketplace, login multi-pengguna, pelacakan produksi penuh, prediksi durasi produksi, pemrosesan gambar atau OCR, dan pelatihan dengan data asli Firaza.
- **Belum diimplementasikan:** fitur tambahan dari rencana awal (draft kartu ucapan, draft balasan klarifikasi, dan ekspor CSV).

### Kepatuhan terhadap aturan capstone

- Model ekstraksi dibangun dan dilatih sendiri dari nol (PyTorch), tanpa model pretrained, AutoML, atau repositori proyek AI milik pihak lain.
- Layer CRF memakai library `pytorch-crf` (hanya layer; seluruh bobot model dilatih dari nol pada data sendiri).
- Gemini hanya dipakai sebagai fitur tambahan untuk ringkasan, bukan untuk ekstraksi. Tanpa Gemini, aplikasi tetap berjalan dengan ringkasan template.
- Tidak ada dataset publik yang dipakai. Seluruh data latih dan uji dibuat sendiri (sintetis dan tulisan tangan).

---

## 2. Features

| Fitur | Deskripsi |
|---|---|
| **Ekstraksi informasi pesanan** | Mengekstrak 8 entitas: nama personalisasi, produk, jumlah, warna, ukuran, tenggat, teks kartu, dan penerima/acara. Setiap entitas disertai posisi karakter dan confidence. |
| **Normalisasi produk dan warna** | Mencocokkan nilai yang bertypo atau disingkat ke istilah katalog, misalnya `sjadah bordir` menjadi `sajadah bordir`. Kemiripan dihitung dengan `difflib` (ambang 0,8); singkatan tanpa vokal (misalnya `sjdh`) hanya dipetakan jika cocok dengan tepat satu kata katalog; akhiran *-nya* dibuang pada kata sepanjang minimal 7 huruf. Nilai asli tetap disimpan dan nilai yang kurang mirip dibiarkan apa adanya. |
| **Klasifikasi jenis pesanan** | Memprediksi `Ready Stock`, `Custom Sajadah`, `Custom Handuk`, `Hampers`, atau `Other`, lengkap dengan tingkat keyakinan. |
| **Deteksi field wajib kosong** | Menandai field wajib yang belum ada menurut aturan per kategori produk. Nilai yang tidak diketahui dibiarkan kosong, tidak ditebak. |
| **Penandaan confidence rendah** | Entitas dengan confidence token di bawah 0,60 ditandai agar dicek admin. |
| **Validasi terhadap katalog** | Form menandai nilai produk, warna, ukuran, dan jumlah yang tidak cocok dengan katalog. Katalog dimuat dari backend (`GET /catalog`). |
| **Ringkasan pesanan** | Dibuat dari isi form yang sudah dikoreksi admin. Memakai Gemini dengan input hanya JSON terstruktur, atau ringkasan template jika kunci API tidak tersedia atau panggilan gagal. |
| **Antarmuka web** | Sorotan entitas pada teks, form yang bisa diedit, badge peringatan, kartu ringkasan, dan kartu katalog. |

### Katalog contoh

> Katalog dan aturan field wajib di bawah ini adalah **asumsi desain**, bukan data operasional Firaza (data asli tidak tersedia). Daftar yang sama dipakai oleh generator data latih dan oleh endpoint `/catalog`.

| Kategori | Istilah produk |
|---|---|
| Sajadah | sajadah, sajadah travel, sajadah anak, sajadah bordir |
| Handuk | handuk, handuk mandi, handuk bordir, handuk kimono, handuk bayi |
| Hampers dan kado | hampers, hampers lebaran, hampers ramadan, hampers wisuda, kado pernikahan, paket kado |
| Mukena | mukena |
| Mug dan tumbler | mug, tumbler |

- **Warna (14):** navy, maroon, hitam, putih, abu-abu, hijau sage, dusty pink, cream, coklat, biru muda, emerald, mocca, tosca, ungu
- **Ukuran:** huruf S, M, L, XL, XXL (untuk sajadah, handuk, dan mukena) dan dimensi 30x50, 50x100, 60x120, 70x140, 100x200
- **Satuan jumlah:** pcs, buah, set, pasang, lusin, biji

### Aturan field wajib

`Produk` dan `Jumlah` wajib untuk semua pesanan. Field tambahan menurut kategori:

| Kategori | Wajib tambahan |
|---|---|
| Sajadah, Handuk | nama personalisasi, ukuran, tenggat |
| Mug dan tumbler | nama personalisasi, tenggat |
| Hampers dan kado | tenggat |
| Mukena | ukuran |
| Produk tidak dikenali | tenggat |

Kategori ditentukan dari kata kunci pada produk. Jika produk bertypo parah sehingga kata kunci gagal, kategori diturunkan dari jenis pesanan hasil klasifier.

---

## 3. System Architecture

```mermaid
flowchart TD
    A["Pesan customer (teks bebas)"] --> B["Frontend React: POST /extract"]
    B --> C["Tokenizer + posisi karakter"]
    C --> D["BiLSTM-CRF word_crf: tag BIO per token"]
    D --> E["Span entitas + confidence"]
    B --> F["Klasifier jenis pesanan (TF-IDF + Logistic Regression)"]
    E --> G["Normalizer produk dan warna ke katalog"]
    E --> H["Cek field wajib per produk"]
    F --> H
    G --> I["Respons JSON"]
    H --> I
    F --> I
    I --> J["Frontend: sorotan entitas, form yang bisa diedit, badge peringatan"]
    J --> K["Admin memeriksa dan mengoreksi form"]
    K --> L["POST /summarize"]
    L --> M["Gemini (input JSON terstruktur) atau ringkasan template"]
    M --> N["Ringkasan pesanan"]
```

**Alur singkat**

1. Admin menempelkan pesan customer di frontend. Frontend mengirimnya ke `POST /extract`.
2. Backend memecah teks menjadi token (beserta posisi karakter), lalu BiLSTM-CRF memprediksi tag BIO per token. Tag dijadikan span entitas dengan confidence.
3. Klasifier menentukan jenis pesanan dari teks. Normalizer memetakan produk dan warna ke istilah katalog. Aturan field wajib menentukan field yang masih kosong.
4. Frontend menampilkan sorotan pada teks asli dan mengisi form. Admin mengoreksi form bila perlu.
5. Admin menekan "Buat ringkasan pesanan". Isi form dikirim ke `POST /summarize`, yang menghitung ulang field wajib kosong dan membuat ringkasan.

**Endpoint backend**

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Status layanan, model aktif, status klasifier, dan ambang confidence |
| `GET /catalog` | Katalog contoh, ukuran, satuan, dan aturan field wajib |
| `POST /extract` | Ekstraksi entitas, jenis pesanan, field wajib kosong, dan normalisasi |
| `POST /summarize` | Ringkasan pesanan dari isi form yang sudah dikoreksi |

---

## 4. Machine Learning Approach

### 4.1 Dataset

Tidak ada data operasional Firaza, sehingga data dibuat sendiri dalam dua bagian.

| Set | Jumlah pesan | Proporsi data sintetis | Fungsi |
|---|---|---|---|
| Train (sintetis) | 6.000 | 78,9% | Melatih model dan klasifier |
| Validasi (sintetis) | 800 | 10,5% | Memilih epoch terbaik (early stopping) |
| Test (sintetis) | 800 | 10,5% | Evaluasi akhir pada data sintetis |
| Test tulisan tangan | 87 | n/a | Evaluasi di luar data sintetis (tidak dipakai untuk melatih) |
| **Total** | **7.687** | | |

**Data sintetis** dibuat oleh generator berbasis template dengan seed 42:

- **Template:** 21 template latih, 8 template validasi, dan 8 template uji. Keluarga template tidak dibagi antar set, sehingga set uji mengukur generalisasi ke pola kalimat yang belum pernah dilihat. Template dibedakan untuk pesanan custom, hampers, dan pertanyaan stok.
- **Nilai entitas:** nama personalisasi, teks kartu, dan nilai lain diambil dari kamus buatan sendiri. Nama dipisah per set (310 nama untuk train, 70 untuk validasi, 70 untuk test), terdiri dari nama nyata dan nama sintetis hasil rangkaian suku kata. 12 teks kartu dibagi 8/2/2.
- **Augmentasi gaya chat:** singkatan (`yg`, `tgl`, `nm`, dan sejenisnya), typo, sapaan dan penutup, huruf kecil semua, urutan klausa diacak, klausa opsional dihilangkan, dan kata pengisi obrolan (hanya untuk data latih).
- **Jenis pesanan** pada data sintetis ditentukan oleh jenis produk yang dipilih generator.
- Pesan yang identik antar set dibuang.

**Data tulisan tangan** terdiri dari 87 pesan yang ditulis dan dianotasi sendiri dengan format ringan `[LABEL: teks]`, lalu dikonversi ke format BIO yang sama. Jumlah entitas: 213 span (produk 79, penerima/acara 31, jumlah 31, warna 30, nama personalisasi 15, ukuran 13, tenggat 9, teks kartu 5). Distribusi jenis pesanan: Custom Sajadah 22, Custom Handuk 20, Hampers 20, Ready Stock 15, Other 10. File sumber: `data/handwritten_raw.txt`.

### 4.2 Entitas dan BIO tagging

Ada 8 entitas dan 17 tag (`O`, serta `B-` dan `I-` untuk tiap entitas).

| Entitas | Deskripsi | Contoh |
|---|---|---|
| `NAMA_PERSONALISASI` | Nama yang dicetak atau dibordir (bukan nama pemesan) | `Aisyah`, `Rizky & Salsa` |
| `PRODUK` | Frasa produk | `sajadah travel`, `hampers lebaran` |
| `JUMLAH` | Angka atau kata bilangan beserta satuannya | `2 pcs`, `dua lusin` |
| `WARNA` | Kata warna | `navy`, `dusty pink` |
| `UKURAN` | Ukuran huruf atau dimensi | `XL`, `70x140 cm` |
| `TENGGAT` | Frasa waktu | `tanggal 20 november`, `H-3 acara` |
| `TEKS_KARTU` | Isi ucapan di kartu (di dalam tanda kutip) | `Selamat Idul Fitri` |
| `PENERIMA_ACARA` | Penerima atau acara, termasuk kata "untuk" atau "acara" di depannya | `untuk ibu`, `acara wisuda` |

Contoh anotasi BIO:

| Token | sajadah | travel | 2 | pcs | nama | Aisyah |
|---|---|---|---|---|---|---|
| Tag | `B-PRODUK` | `I-PRODUK` | `B-JUMLAH` | `I-JUMLAH` | `O` | `B-NAMA_PERSONALISASI` |

Untuk data sintetis, anotasi BIO dihasilkan otomatis oleh generator.

### 4.3 Preprocessing

1. **Tokenisasi:** regex `\w+|[^\w\s]` (kata atau angka utuh menjadi satu token, tiap tanda baca menjadi satu token). Tokenizer yang sama dipakai saat training dan inferensi, termasuk untuk menghitung posisi karakter bagi sorotan di UI.
2. **Normalisasi kata:** huruf kecil, dan angka murni menjadi token `<NUM>`.
3. **Kosakata:** dibangun hanya dari data latih (frekuensi minimal 2): 936 kata dan 71 karakter. Huruf besar dan kecil dibedakan pada kosakata karakter karena kapitalisasi adalah petunjuk nama.
4. **Encoding dan padding:** token menjadi id kata dan id karakter (maksimal 20 karakter per token), dengan mask untuk padding. Batch dibentuk dengan `DataLoader`.
5. **Regularisasi saat training:** *word dropout* (token entitas diganti `<UNK>` dengan peluang 0,2 dan token non-entitas 0,12) serta penyembunyian karakter pada kata entitas yang dijatuhkan (peluang 0,3). Tujuannya agar model belajar dari konteks, bukan menghafal ejaan nama.

### 4.4 Arsitektur model

```text
token
 ├─ embedding kata (100) ───────────────────────┐
 └─ [varian char] CharCNN (embedding karakter 30, 50 filter, kernel 3) ─┴─► concat
      ─► dropout 0,5 ─► BiLSTM (1 lapis, 128 unit per arah)
      ─► dropout 0,5 ─► Linear (256 → 17 tag)
      ─► CRF (pytorch-crf)  atau  softmax
```

- **Dengan CRF:** loss berupa negative log-likelihood CRF dan dekode memakai Viterbi.
- **Tanpa CRF:** loss cross-entropy per token dan dekode dengan argmax.
- **Confidence:** per token berupa probabilitas softmax dari emission pada tag terpilih (penanda kasar). Per kalimat berupa probabilitas jalur Viterbi dari CRF.
- Semua bobot dilatih dari nol.

### 4.5 Konfigurasi training

| Parameter | Nilai |
|---|---|
| Optimizer | Adam (learning rate 1e-3, weight decay 1e-5) |
| Batch size | 32 |
| Epoch maksimal | 25 |
| Early stopping | patience 5, checkpoint terbaik berdasarkan micro F1 validasi |
| Gradient clipping | 5,0 |
| Seed | 42 |

### 4.6 Model yang dibandingkan

| Model | Embedding | Lapisan keluaran | Parameter | Epoch terbaik | F1 validasi terbaik |
|---|---|---|---|---|---|
| `word_softmax` | kata | softmax | 333.489 | 14 | 0,9448 |
| **`word_crf`** (dipakai aplikasi) | kata | CRF | 333.812 | 19 | 0,9535 |
| `char_softmax` | kata + CharCNN | softmax | 391.369 | 10 | 0,9438 |
| `char_crf` | kata + CharCNN | CRF | 391.692 | 14 | 0,9500 |

Sebagai pembanding juga dibuat **baseline berbasis aturan** (gazetteer dan regex, tanpa pembelajaran). Kamus baseline sama dengan kamus generator data.

### 4.7 Klasifier jenis pesanan

TF-IDF n-gram karakter (rentang 2 sampai 5, `char_wb`, `sublinear_tf`, `min_df=2`) dengan Logistic Regression (`C=5`, `class_weight="balanced"`). N-gram karakter dipilih agar tahan terhadap typo. Pembandingnya adalah aturan kata kunci produk sederhana.

---

## 5. Model Evaluation

### 5.1 Metrik dan protokol

- **Ekstraksi entitas:** micro F1 pada tingkat entitas (`seqeval`), yaitu sebuah entitas dianggap benar hanya jika batas dan labelnya sama persis dengan gold. Selain itu dilaporkan precision, recall, dan F1 per entitas.
- **Klasifier:** akurasi dan macro F1.
- **Set evaluasi:** validasi sintetis (800), test sintetis (800), dan test tulisan tangan (87, dilaporkan terpisah).
- Semua hasil berasal dari **satu seed** (42).
- Seluruh angka bersumber dari `docs/eval_*.json`, `docs/baseline_scores.json`, `docs/clf_scores.json`, dan `docs/train_*.json`.

### 5.2 Hasil ekstraksi entitas (micro F1)

| Model | Validasi | Test sintetis | Tulisan tangan |
|---|---|---|---|
| Baseline aturan | 0,9773 | 0,9787 | **0,6880** |
| `word_softmax` | 0,9448 | **0,9669** | 0,6271 |
| **`word_crf`** (dipakai aplikasi) | **0,9535** | 0,9642 | 0,6507 |
| `char_softmax` | 0,9438 | 0,9256 | 0,6229 |
| `char_crf` | 0,9500 | 0,9336 | 0,6237 |

### 5.3 Hasil per entitas (`word_crf` dibandingkan baseline)

Format: precision / recall / F1.

**Test sintetis (800 pesan)**

| Entitas | `word_crf` | Baseline |
|---|---|---|
| `NAMA_PERSONALISASI` | 0,974 / 0,805 / 0,882 | 1,000 / 0,956 / 0,978 |
| `PRODUK` | 0,991 / 0,991 / 0,991 | 0,980 / 0,955 / 0,967 |
| `JUMLAH` | 0,979 / 0,972 / 0,976 | 1,000 / 0,980 / 0,990 |
| `WARNA` | 0,956 / 0,990 / 0,973 | 1,000 / 0,958 / 0,979 |
| `UKURAN` | 0,974 / 1,000 / 0,987 | 1,000 / 0,991 / 0,996 |
| `TENGGAT` | 0,985 / 0,991 / 0,988 | 0,994 / 0,965 / 0,980 |
| `TEKS_KARTU` | 0,805 / 0,805 / 0,805 | 1,000 / 1,000 / 1,000 |
| `PENERIMA_ACARA` | 0,994 / 0,977 / 0,985 | 0,964 / 0,936 / 0,950 |

**Test tulisan tangan (87 pesan)**

| Entitas | `word_crf` | Baseline |
|---|---|---|
| `NAMA_PERSONALISASI` | 0,550 / 0,733 / 0,629 | 0,600 / 0,600 / 0,600 |
| `PRODUK` | 0,652 / 0,734 / 0,691 | 0,760 / 0,722 / 0,740 |
| `JUMLAH` | 0,737 / 0,903 / 0,812 | 1,000 / 0,581 / 0,735 |
| `WARNA` | 0,744 / 0,967 / 0,841 | 1,000 / 0,667 / 0,800 |
| `UKURAN` | 0,889 / 0,615 / 0,727 | 1,000 / 0,846 / 0,917 |
| `TENGGAT` | 0,500 / 0,778 / 0,609 | 0,875 / 0,778 / 0,824 |
| `TEKS_KARTU` | 1,000 / 1,000 / 1,000 | 1,000 / 1,000 / 1,000 |
| `PENERIMA_ACARA` | 0,097 / 0,097 / 0,097 | 0,200 / 0,065 / 0,098 |

### 5.4 Hasil klasifier jenis pesanan

| Set | Akurasi klasifier | Macro F1 klasifier | Akurasi aturan kata kunci | Macro F1 aturan |
|---|---|---|---|---|
| Validasi | 1,0000 | 1,0000 | 0,9700 | 0,9703 |
| Test sintetis | 1,0000 | 1,0000 | 0,9762 | 0,9758 |
| Tulisan tangan | 0,7471 | 0,6154 | 0,7931 | 0,7110 |

### 5.5 Analisis

**Pemilihan model.**
- `word_crf` dipakai aplikasi karena terbaik di validasi dan di tulisan tangan di antara model terlatih, serta hanya 0,27 poin di bawah `word_softmax` pada test sintetis.
- Selisih antar model terlatih kecil dan berasal dari satu seed, sehingga tidak diklaim signifikan.
- Penambahan CharCNN tidak memberi keuntungan pada test sintetis dan tulisan tangan. Efek CRF tidak konsisten: unggul pada validasi dan tulisan tangan, tetapi sedikit di bawah `word_softmax` pada test sintetis.

**Baseline aturan unggul secara keseluruhan.**
- Pada data sintetis, baseline sedikit lebih tinggi dari model terlatih (0,9787 vs 0,9642 pada test). Ini wajar karena kamus baseline sama dengan kamus generator, sehingga skor sintetisnya cenderung menggelembung.
- Pada tulisan tangan baseline juga lebih tinggi (0,688 vs 0,6507). Set ini kecil (87 pesan, 213 span) dan dianotasi satu orang, sehingga selisihnya perlu dibaca hati-hati.

**Pola per entitas pada tulisan tangan.**
- Model lebih unggul pada `NAMA_PERSONALISASI`, `JUMLAH`, dan `WARNA`; baseline lebih unggul pada `PRODUK`, `UKURAN`, dan `TENGGAT`; kedua metode sama pada `TEKS_KARTU` dan hampir sama pada `PENERIMA_ACARA`.
- Recall model lebih tinggi pada 5 dari 8 entitas, tetapi presisinya lebih rendah atau sama pada seluruh entitas. Model lebih sering menemukan entitas sekaligus lebih sering salah menandai, sedangkan baseline konservatif (presisi tinggi, recall rendah). Karena itu penandaan confidence rendah dan pemeriksaan admin tetap penting.

**`PENERIMA_ACARA` pada tulisan tangan (F1 0,097).**
- Hanya 4 dari 31 span gold yang diawali "untuk", "acara", atau "buat", padahal data latih memakai bentuk seperti `untuk ibu` dan `acara wisuda`. Banyak gold berbentuk `souvenir umroh`, `hadiah guru`, atau `jamaah masjid`.
- Skor ini mencerminkan perbedaan konvensi anotasi dan kosakata, selain kualitas model.

**`NAMA_PERSONALISASI` pada test sintetis (recall 0,805).** Dugaan: template uji memakai kata penunjuk (misalnya "tertulis" dan "personalisasi") yang tidak muncul di template latih dan nama uji tidak pernah dilihat saat training. Dugaan ini belum diuji secara terpisah.

**`TEKS_KARTU` pada test sintetis (F1 0,805).** Dugaan: hanya 2 teks kartu yang dipakai pada test (dari pool 12 kalimat yang dibagi 8/2/2), sehingga isinya belum pernah dilihat model. Belum diverifikasi.

**Klasifier.** Skor sempurna pada data sintetis tidak mencerminkan kemampuan nyata, karena di data sintetis kelas ditentukan oleh jenis produk. Pada tulisan tangan, kelas ditentukan oleh maksud pesan (misalnya menanyakan stok), dan akurasi klasifier (0,7471) berada di bawah aturan kata kunci (0,7931). Kelas `Ready Stock` dan `Other` adalah asumsi desain.

### 5.6 Catatan evolusi eksperimen

Pada iterasi awal, model dengan CharCNN gagal mengenali nama baru (recall nama pada test sintetis sekitar 0,62) karena hanya ada 30 nama latih sehingga ejaannya dihafal. Perbaikan yang diterapkan: kumpulan nama diperluas dengan nama sintetis, karakter kata entitas disembunyikan saat training, kata pengisi obrolan ditambahkan, dan template latih ditambah. F1 validasi naik dari sekitar 0,89 menjadi sekitar 0,95. Anotasi tulisan tangan juga diperbaiki setelah evaluasi awal menunjukkan banyak entitas produk belum ditandai. Karena set tulisan tangan sudah dipakai untuk analisis kesalahan, ia berfungsi seperti *development set*, bukan test yang benar-benar baru.

---

## 6. Tech Stack

| Kategori | Teknologi |
|---|---|
| Bahasa | Python 3.14.7, JavaScript (JSX) |
| Deep learning | PyTorch 2.14.1, pytorch-crf 0.7.2 |
| Machine learning klasik | scikit-learn 1.9.1, joblib 1.6.0 |
| Evaluasi | seqeval 1.2.2 |
| Data | NumPy 2.5.4, pandas 3.1.0 |
| Backend | FastAPI 0.162.0, Uvicorn 0.54.0, Pydantic 2.14.1 |
| Generative AI | Gemini API lewat `google-genai` 3.6.1 (kunci dari Google AI Studio) |
| Frontend | React 19, Vite 8, Tailwind CSS 4 (plugin Vite; tema di `index.css`), gaya antarmuka di `App.css` |
| Tools | Kaggle Notebook (pelatihan), Node.js 22, Git dan GitHub |

Versi di atas adalah versi yang digunakan pada saat pengembangan (lihat `requirements.txt` dan `frontend/package.json`).

---

## 7. Project Structure

```text
firaza-order-extraction/
├── notebooks/
│   └── capstone-project-firaza.ipynb   # pipeline lengkap: data, baseline, training, evaluasi, klasifier
├── src/                                # kode yang dipakai aplikasi
│   ├── api/main.py                     # FastAPI: /health, /catalog, /extract, /summarize
│   ├── schema.py                       # entitas, tag BIO, katalog, aturan field wajib
│   ├── tokenizer.py                    # tokenizer (+ posisi karakter)
│   ├── preprocess.py                   # kosakata, encoding, DataLoader
│   ├── model.py                        # BiLSTM, CharCNN, CRF, confidence, load checkpoint
│   ├── classifier.py                   # klasifier jenis pesanan (TF-IDF + Logistic Regression)
│   ├── normalizer.py                   # normalisasi produk dan warna ke katalog
│   └── summarizer.py                   # ringkasan: Gemini dengan cadangan template
├── frontend/                           # antarmuka React (Vite)
│   ├── src/App.jsx                     # komponen utama (form, sorotan, katalog, ringkasan)
│   ├── src/App.css, index.css          # gaya antarmuka dan tema
│   └── package.json
├── models/                             # model terlatih
│   ├── word_crf.pt                     # model yang dipakai aplikasi
│   ├── word_softmax.pt, char_softmax.pt, char_crf.pt
│   └── order_clf.joblib                # klasifier jenis pesanan
├── data/
│   ├── processed/                      # train, val, test sintetis (.jsonl) dan statistik
│   ├── handwritten_raw.txt             # sumber test tulisan tangan (anotasi [LABEL: teks])
│   └── handwritten_test.jsonl          # hasil konversi ke format BIO
├── docs/                               # skor evaluasi dan riwayat training (.json)
├── legacy/                             # skrip versi lokal awal (arsip)
├── requirements.txt
└── README.md
```

Catatan:

- **Pipeline final yang menghasilkan model dan angka evaluasi ada di notebook.** Skrip di `legacy/` (`generator.py`, `train.py`, `evaluate.py`, `baseline.py`, `make_handwritten.py`) adalah versi lokal awal; tidak dipakai aplikasi dan tidak dijamin menghasilkan model yang sama persis.
- Kosakata yang dipakai aplikasi tersimpan di dalam setiap checkpoint `.pt`, bukan di `data/processed`.
- `docs/` berisi `eval_*.json` (hasil evaluasi per model), `train_*.json` (riwayat training), `baseline_scores.json`, dan `clf_scores.json`.

---

## 8. Installation & Setup

### Prasyarat

- Python 3.14.7 (versi yang diuji; versi 3.11 atau lebih baru yang didukung oleh PyTorch 2.14 seharusnya dapat dipakai)
- Node.js 22 dan npm
- (Opsional) kunci Gemini API dari [Google AI Studio](https://aistudio.google.com) untuk ringkasan berbasis Gemini

### Backend

```bash
git clone <URL-REPOSITORI>
cd firaza-order-extraction

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export GEMINI_API_KEY="..."        # opsional; tanpa ini ringkasan memakai template
uvicorn src.api.main:app --reload
```

Backend berjalan di `http://127.0.0.1:8000` dan dokumentasi API interaktif tersedia di `http://127.0.0.1:8000/docs`. Cek `GET /health`: nilai `model` harus `word_crf.pt` dan `classifier_loaded` harus `true`.

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Buka `http://localhost:5173`. Pada mode pengembangan, frontend memanggil backend di `http://127.0.0.1:8000`.

**Opsional, satu server:** jalankan `npm run build` di folder `frontend`, lalu jalankan `uvicorn` dari root repositori. Backend akan menyajikan hasil build di `http://127.0.0.1:8000`.

### Variabel lingkungan

| Variabel | Default | Fungsi |
|---|---|---|
| `MODEL_PATH` | `models/word_crf.pt` | Checkpoint model ekstraksi yang dimuat backend |
| `LOW_CONF` | `0.60` | Ambang confidence token untuk penanda "cek" |
| `GEMINI_API_KEY` | tidak ada | Kunci Gemini API; tanpa kunci ini ringkasan memakai template |
| `GEMINI_MODELS` | `gemini-3.5-flash,gemini-2.5-flash` | Daftar model Gemini yang dicoba berurutan |
| `GEMINI_MAX_CALLS` | `50` | Batas panggilan Gemini per proses server |
| `VITE_API_URL` | `http://127.0.0.1:8000` (mode dev) | Alamat backend yang dipakai frontend |

Contoh mengganti model: `MODEL_PATH=models/char_crf.pt uvicorn src.api.main:app --reload`.

> Jangan menyimpan `GEMINI_API_KEY` di dalam kode atau di repositori. Gunakan variabel lingkungan.

### Melatih ulang model (opsional)

Jalankan `notebooks/capstone-project-firaza.ipynb` (dikembangkan di Kaggle; koneksi internet diperlukan untuk `pip install pytorch-crf seqeval`). Notebook menghasilkan data, model, dan skor evaluasi. Salin hasilnya ke folder `models/`, `data/`, dan `docs/`. Normalisasi kata di `src/preprocess.py` harus sama dengan yang dipakai saat training. Klasifier dapat dilatih ulang secara lokal dengan `python -m src.classifier` (membaca `data/processed`).

---

## 9. How to Use

### Tampilan aplikasi

<!--
Tambahkan screenshot UI final di sini, simpan di docs/images/, lalu aktifkan baris di bawah.

![Pesan lengkap](docs/images/ui-pesan-lengkap.png)
![Pesan tidak lengkap](docs/images/ui-pesan-tidak-lengkap.png)
-->

### Langkah penggunaan

1. Tempel pesan customer di kotak **Pesan customer**, atau pilih salah satu tombol contoh (#1 sampai #4).
2. Klik **Ekstrak pesanan**. Teks akan ditampilkan dengan sorotan berwarna untuk tiap entitas, dan form terisi otomatis.
3. Periksa badge pada form (lihat tabel di bawah), lalu koreksi isi form bila perlu.
4. Klik **Buat ringkasan pesanan**. Ringkasan dibuat dari isi form yang sudah dikoreksi. Keterangan **Sumber** menunjukkan apakah ringkasan berasal dari Gemini atau dari template.
5. Kartu **Katalog tersedia** di bagian bawah menampilkan produk, warna, ukuran, satuan, dan aturan field wajib.

### Arti penanda di form

| Penanda | Arti |
|---|---|
| **wajib, kosong** (merah) | Field wajib untuk produk tersebut belum terisi |
| **cek** (kuning) / garis putus-putus pada sorotan | Model kurang yakin (confidence di bawah 0,60) |
| **di luar katalog** (abu-abu) | Nilai produk, warna, ukuran, atau jumlah tidak cocok dengan katalog |
| **Dikoreksi otomatis** (hijau) | Nilai dipetakan ke istilah katalog; tombol "pakai teks asli" mengembalikan tulisan customer |

### API Reference

**`POST /extract`**

```bash
curl -s -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text":"kak mau pesan sajadah 2 pcs"}'
```

Struktur respons:

| Field | Isi |
|---|---|
| `model` | Nama checkpoint yang dipakai |
| `text` | Teks asli |
| `jenis_pesanan`, `jenis_confidence` | Jenis pesanan dan keyakinan klasifier |
| `entities` | Nilai entitas per label |
| `spans` | Daftar span: `label`, `text`, `start`, `end`, `confidence`, `low_confidence` |
| `missing_fields` | Field wajib yang masih kosong |
| `low_confidence` | Label yang memiliki span dengan confidence rendah |
| `sentence_confidence` | Probabilitas jalur Viterbi untuk kalimat |
| `normalisasi` | Untuk `PRODUK` dan `WARNA`: nilai asli dan hasil normalisasi (atau `null`) |

Contoh respons (diringkas; `spans`, confidence, dan `normalisasi` dihilangkan):

```json
{
  "model": "word_crf.pt",
  "text": "kak mau pesan sajadah 2 pcs",
  "jenis_pesanan": "Custom Sajadah",
  "entities": {
    "PRODUK": ["sajadah"],
    "JUMLAH": ["2 pcs"]
  },
  "missing_fields": ["NAMA_PERSONALISASI", "UKURAN", "TENGGAT"]
}
```

Informasi yang tidak ada di pesan (nama, ukuran, tenggat) tidak ditebak, melainkan ditandai sebagai field wajib yang kosong.

**`POST /summarize`**

Menerima isi form yang sudah dikoreksi:

```json
{
  "jenis_pesanan": "Custom Sajadah",
  "entities": {
    "PRODUK": ["sajadah travel"],
    "JUMLAH": ["2 pcs"],
    "NAMA_PERSONALISASI": ["Aisyah"],
    "WARNA": ["navy"],
    "UKURAN": ["70x140"],
    "TENGGAT": ["tanggal 20 november"]
  }
}
```

Contoh respons (teks dari Gemini dapat bervariasi):

```json
{
  "summary": "Pesanan Custom Sajadah terdiri dari 2 pcs sajadah travel berwarna navy ukuran 70x140 dengan personalisasi nama \"Aisyah\". Tenggat waktu penyelesaian pesanan ini adalah tanggal 20 november dan seluruh field wajib telah terisi lengkap.",
  "source": "gemini:gemini-3.5-flash",
  "note": null,
  "missing_fields": []
}
```

Perlindungan pada ringkasan: input ke Gemini hanya JSON terstruktur (bukan chat mentah), instruksi sistem melarang penambahan informasi, suhu 0, semua angka pada ringkasan diperiksa terhadap data terstruktur, hasil di-cache, dan jumlah panggilan dibatasi. Jika kunci tidak ada, panggilan gagal, atau pemeriksaan tidak lolos, ringkasan template dipakai dan `note` menjelaskan alasannya.

**`GET /health`** dan **`GET /catalog`** tidak membutuhkan input.

---

## 10. Limitations & Future Improvements

### Keterbatasan

- **Tidak ada data asli Firaza.** Data latih sepenuhnya sintetis. Terdapat jarak jelas antara performa pada data sintetis dan tulisan tangan (F1 `word_crf` 0,9642 pada test sintetis vs 0,6507 pada tulisan tangan).
- **Baseline aturan mengungguli model terlatih** pada seluruh set evaluasi, termasuk tulisan tangan (0,688 vs 0,6507). Pada data sintetis hal ini dipengaruhi kamus yang sama dengan generator; pada tulisan tangan perlu hati-hati karena set kecil.
- **Test tulisan tangan terbatas:** 87 pesan, dianotasi satu orang, dan sudah dipakai untuk analisis kesalahan (bukan test yang benar-benar baru). Konvensi anotasi `PENERIMA_ACARA` tidak seragam (hanya 4 dari 31 span yang memakai kata depan "untuk", "acara", atau "buat"), sehingga skor entitas tersebut (0,097) sulit ditafsirkan.
- **Satu seed pelatihan.** Selisih kecil antar model tidak dapat dinyatakan signifikan.
- **Generalisasi ke chat bebas masih lemah.** Pada pengujian manual, model dapat salah melabeli kata di luar kosakata latih (misalnya kata obrolan seperti "ga" diberi label produk) dan tidak mengenali ukuran di luar daftar ukuran latih (misalnya `20x40cm`). Masalah lain yang tercatat: nama dua kata tanpa penghubung, warna di luar daftar, dan angka yang menempel pada satuan (misalnya `10lusin`).
- **Klasifier jenis pesanan:** kelas `Ready Stock` dan `Other` adalah asumsi desain. Akurasi pada tulisan tangan (0,7471) lebih rendah daripada aturan kata kunci (0,7931).
- **Katalog dan aturan field wajib adalah asumsi desain** dan belum divalidasi dengan Firaza.
- **Confidence per token** adalah probabilitas softmax emission (penanda kasar), bukan marginal CRF, dan ambang 0,60 belum dikalibrasi.
- **Normalizer** hanya mencakup produk dan warna, berbasis kemiripan huruf, dan tidak memahami makna.
- **Ringkasan Gemini** bergantung pada layanan eksternal (ketersediaan model dan kuota). Pemeriksaan kesetiaan baru mencakup angka.
- **Cakupan fitur:** tidak ada autentikasi, penyimpanan pesanan, atau integrasi dengan WhatsApp dan marketplace.

### Rencana pengembangan

- Menyeragamkan konvensi anotasi dan melibatkan penulis atau penanda lain, serta menambah test set independen dari penulis lain.
- Memperluas kosakata dan variasi data latih (nama, penerima/acara, warna, ukuran, kata obrolan) dan menambah template.
- Menangani angka yang menempel pada satuan melalui tokenisasi yang memisahkan angka dan huruf.
- Menjalankan beberapa seed dan melaporkan rata-rata beserta simpangan.
- Mengganti confidence token dengan marginal probability CRF dan mengkalibrasi ambang dari data nyata.
- Mendefinisikan ulang kelas jenis pesanan berdasarkan maksud pesan, dengan acuan dari Firaza.
- Mengumpulkan data asli Firaza (dengan persetujuan) untuk pelatihan dan evaluasi.
- Menambahkan fitur tambahan dari rencana awal: draft kartu ucapan, draft balasan klarifikasi, dan ekspor CSV.

---

## 11. Author & Acknowledgement

### Author

**Tasya Aulia Darmawan** (proyek individu)
Dicoding Bootcamp, learning path Generative AI · ID Tim **DB15-I021**

Proyek ini dikerjakan sebagai Capstone Project Dicoding Bootcamp dengan tema *AI-Assisted Custom Order Management: Natural Language Processing untuk Retail Hampers dan Personalized Gifts*. Firaza dan deskripsi kasus penggunaannya berasal dari materi capstone; tidak ada data operasional Firaza yang digunakan.

### Referensi

Rujukan berikut menjadi dasar konsep arsitektur; implementasi ditulis sendiri.

1. Huang, Z., Xu, W., & Yu, K. (2015). *Bidirectional LSTM-CRF Models for Sequence Tagging*. arXiv:1508.01991.
2. Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., & Dyer, C. (2016). *Neural Architectures for Named Entity Recognition*. NAACL-HLT 2016.
3. Ma, X., & Hovy, E. (2016). *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF*. ACL 2016.

### Library dan layanan yang digunakan

- [PyTorch](https://pytorch.org) dan [pytorch-crf](https://github.com/kmkurn/pytorch-crf) (layer CRF)
- [scikit-learn](https://scikit-learn.org), [seqeval](https://github.com/chakki-works/seqeval), NumPy, pandas, joblib
- [FastAPI](https://fastapi.tiangolo.com), Uvicorn, Pydantic
- [React](https://react.dev), [Vite](https://vite.dev), [Tailwind CSS](https://tailwindcss.com)
- [Gemini API](https://ai.google.dev) (`google-genai`) dan Google AI Studio
- Kaggle Notebooks sebagai lingkungan pelatihan
