<div align="center">

# Firaza Order Extraction

**Chat pesanan yang berantakan masuk, data pesanan yang rapi keluar.**

Asisten pesanan berbasis AI untuk toko hampers dan hadiah personal. Pesan customer berbahasa Indonesia, lengkap dengan singkatan dan typo, diubah menjadi data pesanan terstruktur yang siap diperiksa admin.

[![Demo](https://img.shields.io/badge/▶_Coba_demo-firaza--order--extraction.streamlit.app-047857?style=for-the-badge)](https://firaza-order-extraction.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-training-EE4C2C?logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-inferensi-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-klasifier-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-web_app-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-ringkasan-8E75B2?logo=googlegemini&logoColor=white)

</div>

---

## Fast Walkthrough

Customer menulis seperti biasa di chat:

```text
min, sjadah bordir 2 pc nm Dewi wrn maroon tgl 5 des
```

Model yang **dilatih dari nol** membaca pesannya, lalu admin menerima form yang sudah terisi:

| Field | Hasil | Catatan |
|---|---|---|
| Produk | `sajadah bordir` | typo `sjadah` dikoreksi otomatis ke istilah katalog |
| Jumlah | `2 pc` | |
| Nama personalisasi | `Dewi` | nama yang akan dibordir |
| Warna | `maroon` | |
| Tenggat | `tgl 5 des` | |
| Ukuran | *(kosong)* | ⚠️ wajib untuk sajadah, ditandai untuk ditanyakan ke customer |
| Jenis pesanan | `Custom Sajadah` | dari klasifier teks |

Informasi yang tidak ada **tidak ditebak**. Field yang kosong ditandai, admin bisa meminta info tambahan ke customer dengan satu klik, dan semuanya diperiksa manusia sebelum pesanan dikonfirmasi.

<!-- Tambahkan screenshot di sini, misalnya:
![Tampilan customer](docs/images/customer.png)
![Tampilan admin](docs/images/admin.png)
-->

## 📑 Daftar Isi

- [Kenapa proyek ini dibuat](#-kenapa-proyek-ini-dibuat)
- [Fitur](#-fitur)
- [Cara kerjanya](#-cara-kerjanya)
- [Entitas, katalog, dan aturan](#️-entitas-katalog-dan-aturan)
- [Di balik layar: machine learning](#-di-balik-layar-machine-learning)
- [Hasil evaluasi](#-hasil-evaluasi)
- [Tech stack](#️-tech-stack)
- [Menjalankan sendiri](#-menjalankan-sendiri)
- [Panduan demo](#-panduan-demo)
- [Struktur proyek](#️-struktur-proyek)
- [Keterbatasan dan rencana](#️-keterbatasan-dan-rencana)
- [Tentang proyek ini](#-tentang-proyek-ini)

---

## Kenapa proyek ini dibuat

Firaza menjual hampers dan hadiah personal seperti sajadah bordir, handuk bernama, dan kado pernikahan. Pesanan datang lewat chat, dan setiap pesan harus diterjemahkan admin menjadi detail pesanan: produk apa, berapa, nama siapa yang dibordir, warna, ukuran, kapan dibutuhkan. Hasilnya lalu dicatat manual ke marketplace dan spreadsheet.

Langkah *teks bebas → data terstruktur* inilah yang paling menyita waktu dan paling rawan salah: nama tertukar, ukuran lupa ditanyakan, tenggat terlewat.

Proyek ini mengotomatiskan langkah tersebut dengan dua prinsip:

1. **Informasi yang tidak ada tidak ditebak.** Field yang kosong ditandai, tidak diisi karangan.
2. **Admin selalu memverifikasi.** AI mengisi form dan memberi tanda, manusia yang memutuskan.

---

## Fitur

Aplikasi demo punya dua peran yang bisa diganti dengan satu tombol, sehingga alur lengkap dari customer sampai admin bisa dicoba dalam satu layar.

### Sisi customer

- **Katalog** dengan filter kategori dan pencarian.
- **Pesan lewat chat bebas.** Singkatan dan typo tidak masalah.
- **Pilihan "Polos saja" atau "Pakai nama"** untuk sajadah, handuk, dan mug. Info yang diminta menyesuaikan pilihan ini.
- **Cek kelengkapan sebelum kirim.** AI memberi tahu info yang belum disebut, misalnya *"Sepertinya kamu belum menyebutkan ukuran, warna"*.
- **Pelacakan pesanan** (dibuat → dikonfirmasi → diproduksi → selesai) beserta percakapan dengan admin.

### Sisi admin

- **Kotak masuk** dengan ringkasan jumlah per status dan filter.
- **Analisis AI per pesanan**: sorotan entitas berwarna pada chat, jenis pesanan, dan tingkat keyakinan model.
- **Form yang terisi otomatis dan bisa diedit**, dengan penanda *wajib, belum ada*, *AI kurang yakin*, *di luar katalog*, dan *dikoreksi otomatis*.
- **Minta info tambahan.** Draft pesan dibuat dari field wajib yang kosong. Saat customer membalas, AI mengekstrak balasannya dan **hanya mengisi field yang masih kosong**.
- **Konfirmasi pesanan** baru aktif setelah semua field wajib terisi. Ringkasan pesanan disusun oleh **Gemini**, dengan cadangan template.
- **Input pesan manual** untuk chat dari WhatsApp atau marketplace.

### API

Endpoint JSON (FastAPI) untuk memakai model yang sama dari program lain: `/extract`, `/summarize`, `/catalog`, dan `/health`.

---

## Cara kerjanya

```mermaid
flowchart TD
    A["💬 Pesan customer (teks bebas)"] --> B["Tokenizer + posisi karakter"]
    B --> C["BiLSTM-CRF: tag BIO per token"]
    C --> D["Span entitas + confidence"]
    A --> E["Klasifier jenis pesanan<br/>(TF-IDF + Logistic Regression)"]
    D --> F["Normalizer: produk & warna → istilah katalog"]
    D --> G["Cek field wajib<br/>(per kategori, polos vs personalisasi)"]
    E --> G
    F --> H["🧑‍💼 Halaman admin: sorotan, form, penanda"]
    G --> H
    H -->|info kurang| I["Minta info tambahan ke customer"]
    I -->|balasan diekstrak lagi| H
    H -->|lengkap| J["✨ Gemini menyusun ringkasan<br/>(cadangan: template)"]
    J --> K["✅ Pesanan dikonfirmasi"]
```

| Komponen | Peran |
|---|---|
| **BiLSTM-CRF** (dilatih dari nol) | Menemukan 8 jenis entitas pada pesan |
| **Klasifier** (TF-IDF + Logistic Regression) | Menentukan 1 dari 5 jenis pesanan |
| **Normalizer, katalog, aturan field wajib** | Merapikan typo produk dan warna, menandai field kosong atau nilai di luar katalog |
| **Gemini** | Menyusun ringkasan dari JSON terstruktur (bukan dari chat mentah), diperiksa agar tidak mengarang angka |
| **Inferensi NumPy** | LSTM dua arah dan Viterbi ditulis ulang dengan NumPy, sehingga aplikasi online jalan tanpa PyTorch |
| **Admin** | Memeriksa, mengoreksi, dan mengonfirmasi |

Model punya dua pintu: **antarmuka web Streamlit** (yang di-deploy) dan **API FastAPI**. Keduanya memakai modul `src/` yang sama.

---

## Entitas, katalog, dan aturan

### Entitas yang diekstrak

| Entitas | Isi | Contoh |
|---|---|---|
| `PRODUK` | Frasa produk | `sajadah travel`, `hampers lebaran` |
| `JUMLAH` | Angka atau kata bilangan beserta satuan | `2 pcs`, `dua lusin` |
| `NAMA_PERSONALISASI` | Nama yang dibordir atau dicetak (bukan nama pemesan) | `Aisyah`, `Rizky & Salsa` |
| `WARNA` | Kata warna | `navy`, `dusty pink` |
| `UKURAN` | Ukuran huruf atau dimensi | `XL`, `70x140 cm` |
| `TENGGAT` | Frasa waktu | `tanggal 20 november`, `H-3 acara` |
| `TEKS_KARTU` | Isi ucapan kartu (dalam tanda kutip) | `Selamat Idul Fitri` |
| `PENERIMA_ACARA` | Penerima atau acara | `untuk ibu`, `acara wisuda` |

Setiap token diberi tag BIO (17 tag: `O` serta `B-`/`I-` untuk tiap entitas):

| Token | sajadah | travel | 2 | pcs | nama | Aisyah |
|---|---|---|---|---|---|---|
| Tag | `B-PRODUK` | `I-PRODUK` | `B-JUMLAH` | `I-JUMLAH` | `O` | `B-NAMA_PERSONALISASI` |

### Katalog contoh

| Kategori | Produk |
|---|---|
| 🕌 Sajadah | sajadah, sajadah travel, sajadah anak, sajadah bordir |
| 🛁 Handuk | handuk, handuk mandi, handuk bordir, handuk kimono, handuk bayi |
| 🎁 Hampers & kado | hampers, hampers lebaran, hampers ramadan, hampers wisuda, kado pernikahan, paket kado |
| 🧕 Mukena | mukena |
| ☕ Mug & tumbler | mug, tumbler |

- **Warna (14):** navy, maroon, hitam, putih, abu-abu, hijau sage, dusty pink, cream, coklat, biru muda, emerald, mocca, tosca, ungu
- **Ukuran:** S, M, L, XL, XXL dan 30x50, 50x100, 60x120, 70x140, 100x200
- **Satuan:** pcs, buah, set, pasang, lusin, biji

### Aturan field wajib

`Produk` dan `Jumlah` selalu wajib. Field tambahan bergantung pada kategori, dan dibedakan antara pesanan **polos** dan pesanan yang **dipersonalisasi** (bordir atau cetak nama):

| Kategori | Wajib tambahan | + Jika dipersonalisasi |
|---|---|---|
| Sajadah, Handuk | ukuran, warna | nama personalisasi, tenggat |
| Mug & tumbler | – | nama personalisasi, tenggat |
| Hampers & kado | tenggat | – |
| Mukena | ukuran, warna | – |
| Produk tidak dikenali | tenggat | – |

Status personalisasi diambil dari pilihan customer ("Polos saja" atau "Pakai nama"). Produk yang namanya mengandung "bordir" selalu dianggap dipersonalisasi. Untuk chat bebas tanpa pilihan, nilai awalnya ditebak dari isi pesan (ada nama personalisasi, atau kata seperti "bordir", "custom", "cetak", "nama"), dan admin bisa mengubahnya lewat toggle.

Kategori ditentukan dari kata kunci produk. Jika produk bertypo parah sehingga kata kunci gagal, kategori diturunkan dari jenis pesanan hasil klasifier.

> Katalog, harga, dan aturan di atas adalah **asumsi desain** untuk demo, bukan data operasional Firaza. Daftar yang sama dipakai generator data latih dan validasi form, jadi keduanya selalu konsisten.

---

## Di balik layar: machine learning

### Dataset

Tidak ada data operasional Firaza, jadi semua data dibuat sendiri.

| Set | Pesan | Fungsi |
|---|---|---|
| Train (sintetis) | 6.000 | Melatih model dan klasifier |
| Validasi (sintetis) | 800 | Memilih epoch terbaik (early stopping) |
| Test (sintetis) | 800 | Evaluasi akhir pada data sintetis |
| Test tulisan tangan | 87 | Evaluasi di luar data sintetis (tidak dipakai melatih) |
| **Total** | **7.687** | |

**Data sintetis** dibuat oleh generator berbasis template (seed 42), dengan pembagian 78,9% / 10,5% / 10,5%:

- **Template terpisah antar set:** 21 template latih, 8 validasi, 8 uji. Set uji mengukur generalisasi ke pola kalimat yang belum pernah dilihat.
- **Nama terpisah antar set:** 310 / 70 / 70 nama, gabungan nama nyata dan nama sintetis dari rangkaian suku kata. 12 teks kartu dibagi 8 / 2 / 2.
- **Augmentasi gaya chat:** singkatan (`yg`, `tgl`, `nm`), typo, sapaan dan penutup, huruf kecil semua, urutan klausa diacak, klausa opsional dihilangkan, dan kata pengisi obrolan (khusus data latih).
- Pesan yang identik antar set dibuang.

**Data tulisan tangan:** 87 pesan yang ditulis dan dianotasi sendiri dengan format `[LABEL: teks]`, lalu dikonversi ke BIO. Isinya 213 span (produk 79, penerima/acara 31, jumlah 31, warna 30, nama personalisasi 15, ukuran 13, tenggat 9, teks kartu 5). Distribusi jenis pesanan: Custom Sajadah 22, Custom Handuk 20, Hampers 20, Ready Stock 15, Other 10.

### Preprocessing

1. **Tokenisasi** dengan regex `\w+|[^\w\s]`. Tokenizer yang sama dipakai saat training, inferensi, dan untuk menghitung posisi sorotan di UI.
2. **Normalisasi kata:** huruf kecil, angka murni menjadi `<NUM>`.
3. **Kosakata** hanya dari data latih (frekuensi minimal 2): 936 kata dan 71 karakter. Kosakata karakter membedakan huruf besar, karena kapitalisasi adalah petunjuk nama.
4. **Encoding dan padding:** id kata dan id karakter (maksimal 20 karakter per token) dengan mask.
5. **Regularisasi:** *word dropout* (token entitas diganti `<UNK>` dengan peluang 0,2, token lain 0,12) dan penyembunyian karakter pada kata entitas yang dijatuhkan (0,3). Tujuannya agar model belajar dari **konteks**, bukan menghafal ejaan nama.

### Arsitektur

```text
token
 ├─ embedding kata (100) ──────────────────────────────────────────────┐
 └─ [varian char] CharCNN (embedding karakter 30, 50 filter, kernel 3) ─┴─► concat
      ─► dropout 0,5 ─► BiLSTM (1 lapis, 128 unit per arah)
      ─► dropout 0,5 ─► Linear (256 → 17 tag)
      ─► CRF (Viterbi)   atau   softmax (argmax)
```

- **Dengan CRF:** loss negative log-likelihood CRF, dekode Viterbi. **Tanpa CRF:** cross-entropy per token, dekode argmax.
- **Confidence:** per token berupa probabilitas softmax dari emission pada tag terpilih (penanda kasar); per kalimat berupa probabilitas jalur Viterbi.
- Semua bobot dilatih dari nol.

| Parameter training | Nilai |
|---|---|
| Optimizer | Adam (lr 1e-3, weight decay 1e-5) |
| Batch size | 32 |
| Epoch maksimal | 25, early stopping patience 5 (micro F1 validasi) |
| Gradient clipping | 5,0 |
| Seed | 42 |

### Empat varian yang dibandingkan

| Model | Embedding | Output | Parameter | Epoch terbaik | F1 validasi |
|---|---|---|---|---|---|
| `word_softmax` | kata | softmax | 333.489 | 14 | 0,9448 |
| **`word_crf`** ⭐ | kata | CRF | 333.812 | 19 | **0,9535** |
| `char_softmax` | kata + CharCNN | softmax | 391.369 | 10 | 0,9438 |
| `char_crf` | kata + CharCNN | CRF | 391.692 | 14 | 0,9500 |

Sebagai pembanding juga dibuat **baseline berbasis aturan** (gazetteer dan regex, tanpa pembelajaran), dengan kamus yang sama dengan generator data.

### Inferensi tanpa PyTorch

Agar ringan di hosting gratis, bobot `word_crf.pt` diekspor oleh `export_numpy.py` ke `models/word_crf_np.npz`. `src/np_infer.py` menghitung ulang LSTM dua arah, Viterbi, dan confidence dengan NumPy (float64).

**Uji paritas:** NumPy dibandingkan dengan PyTorch pada 304 kalimat (4 contoh manual dan 300 pesan test sintetis). Lolos jika tag identik di semua kalimat dan selisih confidence di bawah 1e-4. Hasilnya: **tag identik 304/304**. Hanya varian `word_crf` yang didukung; varian lain tetap butuh PyTorch.

### Klasifier jenis pesanan

TF-IDF n-gram karakter (2–5, `char_wb`, `sublinear_tf`, `min_df=2`) dengan Logistic Regression (`C=5`, `class_weight="balanced"`). N-gram karakter dipilih agar tahan typo. Pembandingnya adalah aturan kata kunci produk sederhana.

---

## 📊 Hasil evaluasi

Metrik utama adalah **micro F1 tingkat entitas** (`seqeval`): entitas dianggap benar hanya jika batas dan labelnya sama persis. Semua angka berasal dari satu seed (42) dan bersumber dari `docs/*.json`.

### Ekstraksi entitas (micro F1)

| Model | Validasi | Test sintetis | Tulisan tangan |
|---|---|---|---|
| Baseline aturan | 0,9773 | 0,9787 | **0,6880** |
| `word_softmax` | 0,9448 | **0,9669** | 0,6271 |
| **`word_crf`** ⭐ | **0,9535** | 0,9642 | 0,6507 |
| `char_softmax` | 0,9438 | 0,9256 | 0,6229 |
| `char_crf` | 0,9500 | 0,9336 | 0,6237 |

<details>
<summary><b>Hasil per entitas: <code>word_crf</code> vs baseline</b> (precision / recall / F1)</summary>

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

</details>

### Klasifier jenis pesanan

| Set | Akurasi klasifier | Macro F1 klasifier | Akurasi aturan | Macro F1 aturan |
|---|---|---|---|---|
| Validasi | 1,0000 | 1,0000 | 0,9700 | 0,9703 |
| Test sintetis | 1,0000 | 1,0000 | 0,9762 | 0,9758 |
| Tulisan tangan | 0,7471 | 0,6154 | 0,7931 | 0,7110 |

### Apa artinya

- **Kenapa `word_crf`?** Terbaik di validasi dan di tulisan tangan di antara model terlatih, dan hanya 0,27 poin di bawah `word_softmax` pada test sintetis. Selisih antar model kecil dan berasal dari satu seed, jadi tidak diklaim signifikan. CharCNN tidak memberi keuntungan, dan efek CRF tidak konsisten.
- **Baseline aturan unggul, dan itu bisa dijelaskan.** Di data sintetis, kamus baseline sama persis dengan kamus generator, sehingga skornya cenderung menggelembung. Di tulisan tangan, selisihnya (0,688 vs 0,651) berasal dari set kecil yang dianotasi satu orang, jadi perlu dibaca hati-hati.
- **Model dan baseline punya karakter berbeda.** Pada tulisan tangan, recall model lebih tinggi di 5 dari 8 entitas, tetapi presisinya lebih rendah atau sama di semua entitas. Model lebih sering *menemukan* entitas sekaligus lebih sering *salah menandai*, sedangkan baseline konservatif. Inilah alasan aplikasi menandai confidence rendah dan mewajibkan pemeriksaan admin.
- **`PENERIMA_ACARA` di tulisan tangan (F1 0,097)** lebih mencerminkan perbedaan konvensi anotasi daripada kualitas model. Hanya 4 dari 31 span gold yang diawali "untuk", "acara", atau "buat", padahal data latih memakai bentuk seperti `untuk ibu`. Banyak gold berbentuk `souvenir umroh` atau `hadiah guru`.
- **Recall `NAMA_PERSONALISASI` (0,805) dan F1 `TEKS_KARTU` (0,805) di test sintetis.** Dugaannya, template uji memakai kata penunjuk yang tidak ada di template latih, dan hanya 2 teks kartu yang dipakai di test. Dugaan ini belum diuji terpisah.
- **Skor klasifier 1,0 di data sintetis bukan berarti sempurna.** Di data sintetis, kelas ditentukan oleh jenis produk. Di tulisan tangan, kelas mengikuti maksud pesan (misalnya bertanya stok), dan di sana klasifier kalah dari aturan kata kunci.

<details>
<summary><b>Catatan evolusi eksperimen</b></summary>

Pada iterasi awal, model dengan CharCNN gagal mengenali nama baru (recall nama di test sintetis sekitar 0,62), karena hanya ada 30 nama latih sehingga ejaannya dihafal. Perbaikannya: kumpulan nama diperluas dengan nama sintetis, karakter kata entitas disembunyikan saat training, kata pengisi obrolan ditambahkan, dan template latih ditambah. F1 validasi naik dari sekitar 0,89 menjadi sekitar 0,95.

Anotasi tulisan tangan juga diperbaiki setelah evaluasi awal menunjukkan banyak entitas produk belum ditandai. Karena set tulisan tangan sudah dipakai untuk analisis kesalahan, fungsinya lebih mirip *development set* daripada test yang benar-benar baru.

</details>

---

## Tech stack

| Bagian | Teknologi |
|---|---|
| Bahasa | Python 3.14.7 |
| Training & ekspor | PyTorch 2.14.1, pytorch-crf 0.7.2, seqeval 1.2.2, pandas 3.1.0 |
| Inferensi (deploy) | NumPy 2.5.4, scikit-learn 1.9.1, joblib 1.6.0 |
| Antarmuka web | Streamlit 1.67.0, di-deploy di Streamlit Community Cloud |
| API | FastAPI 0.162.0, Uvicorn 0.54.0, Pydantic 2.14.1 |
| Generative AI | Gemini API lewat `google-genai` 3.6.1 |
| Lingkungan training | Kaggle Notebooks |

---

## Menjalankan sendiri

```bash
git clone https://github.com/baksoogoreng/firaza-order-extraction.git
cd firaza-order-extraction
python -m venv .venv && source .venv/bin/activate
```

### Antarmuka web (Streamlit)

```bash
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
```

Untuk ringkasan Gemini, buat `.streamlit/secrets.toml`:

```toml
GEMINI_API_KEY = "kunci-api-kamu"
```

File ini tidak ikut di-commit. Di Streamlit Community Cloud, isi kunci yang sama di **App settings → Secrets**. Tanpa kunci, aplikasi tetap berjalan dengan ringkasan template. Model Gemini dicoba berurutan (`gemini-3.5-flash`, `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`) dan bisa diganti lewat environment variable `GEMINI_MODELS`.

### API (FastAPI)

```bash
pip install -r requirements.txt
uvicorn src.api.main:app --reload
```

Dokumentasi interaktif tersedia di `http://127.0.0.1:8000/docs`.

```bash
curl -X POST http://127.0.0.1:8000/extract \
  -H "Content-Type: application/json" \
  -d '{"text": "mau pesan sajadah travel 2 pcs nama Aisyah warna navy ukuran 70x140"}'
```

| Endpoint | Fungsi |
|---|---|
| `GET /health` | Status layanan, model aktif, klasifier, dan ambang confidence |
| `GET /catalog` | Katalog, ukuran, satuan, dan aturan field wajib |
| `POST /extract` | Entitas (dengan posisi karakter dan confidence), jenis pesanan, field wajib kosong, dan normalisasi |
| `POST /summarize` | Ringkasan pesanan dari isi form yang sudah dikoreksi |

API tidak menerima pilihan polos/personalisasi, sehingga tetap menganggap sajadah, handuk, dan mug sebagai pesanan custom.

### Melatih ulang model

Jalankan `notebooks/capstone-project-firaza.ipynb` (dikembangkan di Kaggle; butuh internet untuk `pip install pytorch-crf seqeval`). Notebook menghasilkan data, model, dan skor evaluasi; salin hasilnya ke `models/`, `data/`, dan `docs/`. Normalisasi kata di `src/preprocess.py` harus sama dengan saat training. Klasifier bisa dilatih ulang secara lokal dengan `python -m src.classifier`.

---

## Panduan demo

Buka [demo](https://firaza-order-extraction.streamlit.app), lalu ganti peran lewat tombol **Customer / Admin** di kanan atas. Tidak perlu login. Pesanan disimpan per sesi browser, dan sudah ada beberapa pesanan contoh dari customer lain.

**Sebagai customer**

1. Buka **Katalog**, pilih produk, klik **Pesan sekarang**.
2. Untuk sajadah, handuk, atau mug, pilih **Polos saja** atau **Pakai nama**.
3. Tulis pesanan seperti chat biasa. Kalau ada info yang belum disebut, AI memberi tahu sebelum pesan terkirim.
4. **Tulis pesanan** dipakai untuk pesanan tanpa memilih produk dulu.
5. **Pesanan saya** menampilkan status, percakapan dengan admin, dan kotak balasan.

**Sebagai admin**

1. **Pesanan masuk**: pilih pesanan untuk melihat analisis AI dan form yang terisi otomatis.
2. Koreksi form bila perlu, atau klik **Minta info tambahan**.
3. Kembali ke peran customer, balas pertanyaannya, lalu lihat field kosong terisi otomatis di sisi admin.
4. **Konfirmasi pesanan** untuk membuat ringkasan dengan Gemini, lalu lanjutkan ke **Mulai produksi** dan **Tandai selesai**.

| Penanda di form admin | Arti |
|---|---|
| 🔴 **wajib, belum ada** | Field wajib untuk produk tersebut belum terisi |
| 🟠 **AI kurang yakin** / garis putus-putus pada sorotan | Confidence di bawah 0,60 |
| ⚪ **di luar katalog** | Nilai produk, warna, ukuran, atau jumlah tidak cocok dengan katalog |
| 🟢 **dikoreksi otomatis** | Nilai dipetakan ke istilah katalog; "Pakai teks asli" mengembalikan tulisan customer |

---

## 🗂️ Struktur proyek

```text
firaza-order-extraction/
├── streamlit_app/
│   ├── app.py                          # entry point web app (tombol ganti peran)
│   ├── view_customer.py, view_admin.py # tampilan customer dan admin
│   ├── fz_pipeline.py, fz_store.py     # pipeline AI dan penyimpanan pesanan per sesi
│   ├── fz_catalog.py, fz_ui.py, style.css
│   └── requirements.txt                # dependensi deploy
├── src/
│   ├── np_infer.py                     # inferensi BiLSTM-CRF dengan NumPy
│   ├── model.py                        # BiLSTM, CharCNN, CRF (PyTorch)
│   ├── schema.py                       # label, katalog, aturan field wajib (sumber tunggal)
│   ├── classifier.py, normalizer.py, summarizer.py
│   ├── tokenizer.py, preprocess.py
│   └── api/main.py                     # FastAPI
├── notebooks/capstone-project-firaza.ipynb   # pipeline data, training, evaluasi
├── models/                             # word_crf.pt, word_crf_np.npz, varian lain, order_clf.joblib
├── data/                               # data sintetis (processed/) dan tulisan tangan
├── docs/                               # hasil training dan evaluasi (JSON)
├── legacy/                             # skrip lokal versi awal (tidak dipakai aplikasi)
├── export_numpy.py                     # ekspor .pt ke .npz + uji paritas
├── .streamlit/config.toml              # tema aplikasi
└── requirements.txt                    # dependensi lengkap (training, API)
```

Pipeline final yang menghasilkan model dan angka evaluasi ada di notebook. Kosakata yang dipakai aplikasi tersimpan di dalam checkpoint dan file `.npz`, bukan di `data/processed`.

---

## ⚠️ Keterbatasan dan rencana

Bagian ini sengaja ditulis lengkap, karena batas sebuah model sama pentingnya dengan skornya.

<details>
<summary><b>Data dan evaluasi</b></summary>

- **Tidak ada data asli Firaza.** Data latih sepenuhnya sintetis, dan ada jarak jelas antara data sintetis dan tulisan tangan (F1 `word_crf` 0,9642 vs 0,6507).
- **Baseline aturan mengungguli model terlatih** di semua set evaluasi. Di data sintetis ini dipengaruhi kamus yang sama dengan generator; di tulisan tangan set-nya kecil.
- **Test tulisan tangan terbatas:** 87 pesan, satu penganotasi, dan sudah dipakai untuk analisis kesalahan. Konvensi `PENERIMA_ACARA` tidak seragam.
- **Satu seed pelatihan,** sehingga selisih kecil antar model tidak bisa dinyatakan signifikan.

</details>

<details>
<summary><b>Model</b></summary>

- **Generalisasi ke chat bebas masih lemah.** Kata di luar kosakata latih bisa salah dilabeli (misalnya "ga" diberi label produk), dan ukuran di luar daftar tidak dikenali (`20x40cm`). Masalah serupa terjadi pada nama dua kata tanpa penghubung, warna di luar daftar, dan angka yang menempel pada satuan (`10lusin`).
- **Klasifier tidak membedakan pesanan polos dan custom.** Di data latih, label ditentukan oleh produk (semua handuk berlabel `Custom Handuk`, termasuk 125 pesan tanpa nama). Aplikasi mengubah jenis menjadi `Ready Stock` hanya jika customer memilih "Polos saja".
- **Klasifier pada tulisan tangan** (akurasi 0,7471) lebih rendah dari aturan kata kunci (0,7931). Kelas `Ready Stock` dan `Other` adalah asumsi desain.
- **Pesanan berisi beberapa item tidak dipasangkan.** Pada "2 sajadah navy dan 3 handuk cream", tidak diketahui warna mana untuk produk mana.
- **Confidence per token** adalah probabilitas softmax emission (penanda kasar), bukan marginal CRF, dan ambang 0,60 belum dikalibrasi.
- **Normalizer** hanya mencakup produk dan warna, berbasis kemiripan huruf.
- **Inferensi NumPy hanya untuk `word_crf`,** dengan perulangan LSTM Python murni (cukup untuk pesan pendek, batas 300 token).

</details>

<details>
<summary><b>Aplikasi</b></summary>

- **Katalog, harga, dan aturan field wajib adalah asumsi desain** yang belum divalidasi dengan Firaza.
- **Pesanan hanya tersimpan per sesi browser.** Belum ada database, autentikasi, atau integrasi WhatsApp dan marketplace.
- **Ringkasan Gemini** bergantung pada layanan eksternal (ketersediaan model dan kuota). Pemeriksaan kesetiaan baru mencakup angka.
- **Hosting gratis** bisa tertidur saat tidak dipakai, dan butuh waktu memuat model saat pertama dibuka.
- **Klasifier bergantung versi scikit-learn.** Jika `order_clf.joblib` gagal dimuat, aplikasi melatih ulang dari data latih, sehingga hasilnya bisa sedikit berbeda dari yang dievaluasi.

</details>

### Rencana pengembangan

- Mengubah label jenis pesanan di generator agar berdasarkan maksud pesan dan personalisasi, lalu melatih ulang.
- Memperluas kosakata dan variasi data latih (nama, acara, warna, ukuran, kata obrolan), serta memisahkan angka yang menempel pada satuan saat tokenisasi.
- Menyeragamkan konvensi anotasi dan menambah test set dari penulis lain.
- Menjalankan beberapa seed dan melaporkan rata-rata beserta simpangannya.
- Memakai marginal probability CRF sebagai confidence dan mengkalibrasi ambangnya.
- Menyimpan pesanan ke database, serta menambah ekspor CSV dan draft kartu ucapan.
- Mengumpulkan data asli Firaza (dengan persetujuan) untuk pelatihan dan evaluasi.

---

## Tentang proyek ini

Dibuat oleh **Tasya Aulia Darmawan** sebagai proyek individu.

Proyek ini awalnya dikerjakan sebagai capstone project **Dicoding Bootcamp, learning path Generative AI** (ID tim DB15-I021), dengan tema *AI-Assisted Custom Order Management: Natural Language Processing untuk Retail Hampers dan Personalized Gifts*. Firaza dan deskripsi kasusnya berasal dari materi capstone; tidak ada data operasional Firaza yang digunakan.

<details>
<summary><b>Kepatuhan terhadap aturan capstone</b></summary>

- Model ekstraksi dibangun dan dilatih sendiri dari nol (PyTorch), tanpa model pretrained, AutoML, atau repositori proyek AI milik pihak lain.
- Library `pytorch-crf` hanya dipakai saat training sebagai layer CRF; seluruh bobotnya dilatih dari nol pada data sendiri. Saat deploy, inferensi tidak memakai PyTorch maupun `pytorch-crf`.
- Gemini hanya dipakai untuk ringkasan, bukan untuk ekstraksi. Tanpa Gemini, aplikasi tetap berjalan dengan ringkasan template.
- Tidak ada dataset publik yang dipakai. Seluruh data latih dan uji dibuat sendiri (sintetis dan tulisan tangan).

</details>

### Referensi

Rujukan berikut menjadi dasar konsep arsitektur; implementasinya ditulis sendiri.

1. Huang, Z., Xu, W., & Yu, K. (2015). *Bidirectional LSTM-CRF Models for Sequence Tagging*. arXiv:1508.01991.
2. Lample, G., Ballesteros, M., Subramanian, S., Kawakami, K., & Dyer, C. (2016). *Neural Architectures for Named Entity Recognition*. NAACL-HLT 2016.
3. Ma, X., & Hovy, E. (2016). *End-to-end Sequence Labeling via Bi-directional LSTM-CNNs-CRF*. ACL 2016.

### Library dan layanan

[PyTorch](https://pytorch.org) · [pytorch-crf](https://github.com/kmkurn/pytorch-crf) · [scikit-learn](https://scikit-learn.org) · [seqeval](https://github.com/chakki-works/seqeval) · NumPy · pandas · joblib · [Streamlit](https://streamlit.io) · [FastAPI](https://fastapi.tiangolo.com) · Uvicorn · Pydantic · [Gemini API](https://ai.google.dev) · Kaggle Notebooks
