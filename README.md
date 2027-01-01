# DermaVision — Klasifikasi Penyakit Kulit

**Aplikasi Klasifikasi Penyakit Kulit Berbasis Deep Learning Menggunakan Convolutional Neural Network, Transfer Learning, dan Vision Transformer**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Application-FF4B4B)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-Image%20Classification-green)
![Purpose](https://img.shields.io/badge/Purpose-Academic%20Research-blueviolet)

## 1. Gambaran Umum

**DermaVision** merupakan aplikasi berbasis web yang memanfaatkan teknologi Deep Learning dan Computer Vision untuk melakukan klasifikasi citra penyakit kulit ke dalam delapan kategori penyakit.

Proyek ini dikembangkan sebagai tugas akhir mata kuliah Computer Vision dengan tujuan mengeksplorasi, mengimplementasikan, dan membandingkan berbagai metode Deep Learning dalam menyelesaikan permasalahan klasifikasi citra dermatologi.

Pengembangan proyek mencakup keseluruhan tahapan penelitian, mulai dari Exploratory Data Analysis (EDA), pembersihan dataset, preprocessing citra, pengembangan model, evaluasi performa, hingga implementasi model ke dalam aplikasi berbasis web.

Berdasarkan 12 eksperimen yang telah dilakukan, **PanDerm Base** dipilih sebagai model akhir karena menghasilkan performa klasifikasi terbaik. Model tersebut kemudian diintegrasikan ke dalam aplikasi DermaVision menggunakan Streamlit.

## 2. Fitur Aplikasi

- Klasifikasi citra penyakit kulit.
- Pengunggahan gambar melalui antarmuka berbasis web.
- Preprocessing citra secara otomatis.
- Prediksi menggunakan model PanDerm hasil fine-tuning.
- Klasifikasi terhadap delapan kategori penyakit kulit.
- Penyajian hasil prediksi model.
- Antarmuka interaktif dan mudah digunakan.
- Proses inference model secara lokal.

## 3. Kategori Penyakit Kulit

DermaVision mampu melakukan klasifikasi terhadap delapan kategori berikut:

| No. | Kategori | Keterangan |
|---|---|---|
| 1 | Acne | Jerawat |
| 2 | Actinic Keratosis | Keratosis aktinik |
| 3 | Eczema | Eksim |
| 4 | Psoriasis | Psoriasis |
| 5 | Skin Cancer | Kanker kulit |
| 6 | Tinea | Infeksi jamur dermatofita |
| 7 | Vitiligo | Gangguan pigmentasi kulit |
| 8 | Warts | Kutil |

## 4. Alur Pengembangan Proyek

```mermaid
flowchart TD
    A[Dataset Awal] --> B[Exploratory Data Analysis]
    B --> C[Pembersihan Data dan Deteksi Duplikasi]
    C --> D[Seleksi Kategori Penyakit]
    D --> E[Preprocessing Citra]
    E --> F[Pembagian Dataset]
    F --> G[Eksperimen Model]
    G --> H[Evaluasi Performa]
    H --> I[Pemilihan Model Terbaik]
    I --> J[Implementasi DermaVision]
```

## 5. Dataset

Dataset awal terdiri dari 15.444 citra yang terbagi ke dalam 22 kategori penyakit kulit.

Setelah melalui tahapan Exploratory Data Analysis, deteksi duplikasi, pembersihan data, dan seleksi kategori penyakit, diperoleh 6.451 citra dari delapan kategori yang digunakan dalam eksperimen klasifikasi.

### Distribusi Dataset

| Kategori Penyakit | Jumlah Citra |
|---|---:|
| Acne | 647 |
| Actinic Keratosis | 801 |
| Eczema | 1.042 |
| Psoriasis | 875 |
| Skin Cancer | 750 |
| Tinea | 983 |
| Vitiligo | 738 |
| Warts | 615 |
| **Total** | **6.451** |

### Pembagian Dataset

| Subset | Jumlah Citra | Proporsi |
|---|---:|---:|
| Training | 4.515 | 70% |
| Validation | 968 | 15% |
| Testing | 968 | 15% |
| **Total** | **6.451** | **100%** |

Pembagian dataset dilakukan menggunakan metode stratified split agar proporsi setiap kategori tetap terjaga pada masing-masing subset.

Pembagian dataset yang sama digunakan dalam eksperimen utama untuk menjaga konsistensi proses evaluasi dan perbandingan performa model.

### Preprocessing Citra

Tahapan preprocessing yang diterapkan meliputi:

- Konversi citra ke format RGB.
- Penyesuaian ukuran citra menjadi 224 × 224 piksel.
- Mempertahankan rasio aspek citra.
- Penambahan padding untuk menyesuaikan dimensi citra.
- Normalisasi sesuai kebutuhan model.
- Augmentasi data pada tahapan pelatihan sesuai konfigurasi eksperimen.

## 6. Eksperimen Model

Sebanyak 12 eksperimen dilakukan untuk mengeksplorasi berbagai arsitektur dan pendekatan Deep Learning.

| Eksperimen | Metode atau Arsitektur |
|---|---|
| Experiment 1–6 | Custom Convolutional Neural Network (CNN) |
| Experiment 7–8 | Transfer Learning EfficientNetB0 |
| Experiment 9 | SCIN dan EfficientNet |
| Experiment 10 | Derm Foundation |
| Experiment 11 | Vision Transformer (ViT) |
| Experiment 12 | PanDerm Base |

Eksperimen dilakukan untuk mempelajari pengaruh penggunaan arsitektur model, feature extraction, transfer learning, fine-tuning, serta penggunaan foundation model yang secara khusus dikembangkan untuk bidang dermatologi.

Seluruh notebook EDA dan eksperimen tersedia pada folder [EDA & All Experiments Notebook](EDA%20%26%20All%20Experiments%20Notebook/).

## 7. Hasil Evaluasi Model

Berikut merupakan beberapa hasil eksperimen yang digunakan dalam perbandingan performa model.

| Eksperimen | Model | Test Accuracy | Test Macro F1-Score |
|---|---|---:|---:|
| Experiment 8 | EfficientNetB0 | 77,79% | 78,61% |
| Experiment 11 | Vision Transformer | 79,13% | 79,85% |
| **Experiment 12** | **PanDerm Base** | **83,68%** | **84,35%** |

### Model Terbaik — PanDerm Base

| Metrik Evaluasi | Hasil |
|---|---:|
| Test Accuracy | 83,68% |
| Test Macro F1-Score | 84,35% |
| Best Validation Macro F1-Score | 85,26% |
| Jumlah Prediksi Benar | 810 dari 968 citra |
| Ukuran Input | 224 × 224 piksel |
| Jumlah Kategori | 8 |

PanDerm Base dipilih sebagai model akhir karena menghasilkan performa klasifikasi terbaik dari eksperimen yang telah dilakukan.

Model hasil Experiment 12 kemudian digunakan sebagai model utama pada aplikasi DermaVision.

## 8. Arsitektur Aplikasi

```mermaid
flowchart TD
    A[Pengguna Mengunggah Citra] --> B[Preprocessing Citra]
    B --> C[PanDerm Base]
    C --> D[Ekstraksi Fitur]
    D --> E[Classification Head]
    E --> F[Hasil Prediksi]
    F --> G[Antarmuka DermaVision]
```

Citra yang diunggah oleh pengguna akan melalui tahapan preprocessing sebelum dimasukkan ke dalam model PanDerm.

Model kemudian melakukan ekstraksi fitur visual dari citra tersebut. Fitur yang dihasilkan diteruskan ke classification head untuk menentukan kategori penyakit kulit berdasarkan hasil prediksi model.

Hasil klasifikasi selanjutnya ditampilkan melalui antarmuka aplikasi Streamlit.

## 9. Tampilan Aplikasi

DermaVision menyediakan antarmuka berbasis web untuk melakukan pengunggahan citra dan menampilkan hasil klasifikasi penyakit kulit.

Dokumentasi tampilan aplikasi akan ditambahkan pada bagian ini.

## 10. Video Demonstrasi

Video demonstrasi penggunaan aplikasi DermaVision akan ditambahkan pada bagian ini sebagai bagian dari pengumpulan tugas akhir mata kuliah Computer Vision.

## 11. Struktur Repository

```text
Skin-Disease-Computer-Vision-Experiment/
│
├── .streamlit/
├── assets/
├── EDA & All Experiments Notebook/
├── tests/
│
├── vendor/
│   └── README.md
│
├── weights/
│   └── README.md
│
├── app.py
├── check_checkpoint.py
├── cli_predict.py
├── inference_engine.py
├── setup_panderm.py
├── requirements.txt
└── README.md
```

### Keterangan File dan Folder

| File atau Folder | Keterangan |
|---|---|
| `.streamlit/` | Konfigurasi aplikasi Streamlit |
| `assets/` | Aset pendukung tampilan aplikasi |
| `EDA & All Experiments Notebook/` | Notebook EDA dan seluruh eksperimen model |
| `tests/` | File pengujian aplikasi |
| `vendor/` | Direktori dependensi pihak ketiga |
| `weights/` | Direktori penyimpanan checkpoint model |
| `app.py` | Program utama aplikasi DermaVision |
| `inference_engine.py` | Proses pemuatan model dan inference |
| `cli_predict.py` | Prediksi melalui command-line interface |
| `check_checkpoint.py` | Pemeriksaan checkpoint model |
| `setup_panderm.py` | Persiapan source code PanDerm |
| `requirements.txt` | Daftar dependensi Python |
| `README.md` | Dokumentasi utama proyek |

## 12. Instalasi dan Persiapan Aplikasi

### Tahap 1 — Clone Repository

Pastikan Git dan Python telah terinstal pada komputer.

Jalankan perintah berikut melalui terminal atau Command Prompt:

```bash
git clone https://github.com/hudawattuqa/Skin-Disease-Computer-Vision-Experiment.git
```

Masuk ke direktori proyek:

```bash
cd Skin-Disease-Computer-Vision-Experiment
```

### Tahap 2 — Membuat Virtual Environment

```bash
python -m venv .venv
```

Aktifkan virtual environment.

Untuk Windows:

```bash
.venv\Scripts\activate
```

Untuk Linux atau macOS:

```bash
source .venv/bin/activate
```

### Tahap 3 — Instalasi Dependensi

Instal seluruh library yang dibutuhkan menggunakan perintah berikut:

```bash
pip install -r requirements.txt
```

### Tahap 4 — Persiapan Source Code PanDerm

Jalankan script berikut untuk mempersiapkan source code PanDerm yang dibutuhkan oleh aplikasi:

```bash
python setup_panderm.py
```

Informasi lebih lanjut tersedia pada [Dokumentasi Vendor](vendor/README.md).

### Tahap 5 — Persiapan Checkpoint Model

Aplikasi membutuhkan checkpoint model hasil fine-tuning Experiment 12 dengan nama:

```text
ft_best_state.pt
```

Checkpoint harus ditempatkan pada direktori berikut:

```text
weights/
├── README.md
└── ft_best_state.pt
```

Checkpoint model tidak didistribusikan secara publik untuk menghormati ketentuan lisensi model PanDerm.

Checkpoint yang diperoleh atau dihasilkan secara sah diperlukan agar proses inference dapat dijalankan.

Informasi lebih lanjut tersedia pada [Dokumentasi Model Weights](weights/README.md).

### Tahap 6 — Pemeriksaan Checkpoint

Setelah checkpoint dan source code PanDerm tersedia, jalankan perintah berikut:

```bash
python check_checkpoint.py
```

Tahapan ini digunakan untuk memeriksa checkpoint sebelum menjalankan aplikasi.

### Tahap 7 — Menjalankan Aplikasi

Jalankan aplikasi DermaVision menggunakan perintah berikut:

```bash
streamlit run app.py
```

Setelah aplikasi berhasil dijalankan, buka alamat lokal yang ditampilkan pada terminal, biasanya:

```text
http://localhost:8501
```

## 13. Cara Penggunaan Aplikasi

### Langkah 1 — Membuka Aplikasi

Jalankan aplikasi DermaVision dan buka halaman aplikasi melalui browser.

### Langkah 2 — Mengunggah Citra

Unggah gambar penyakit atau kondisi kulit melalui fitur pengunggahan gambar yang tersedia pada aplikasi.

### Langkah 3 — Preprocessing Citra

Aplikasi akan melakukan preprocessing terhadap citra yang diunggah agar sesuai dengan format input yang dibutuhkan oleh model.

### Langkah 4 — Klasifikasi Citra

Model PanDerm akan melakukan ekstraksi fitur dan klasifikasi terhadap citra yang telah diproses.

### Langkah 5 — Melihat Hasil Prediksi

Pengguna dapat melihat kategori penyakit kulit yang diprediksi oleh model beserta informasi hasil prediksi yang tersedia pada aplikasi.

## 14. Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| PyTorch | Pengembangan dan inference model Deep Learning |
| TensorFlow / Keras | Pengembangan model pada eksperimen |
| Streamlit | Pengembangan aplikasi berbasis web |
| Scikit-learn | Pengolahan data dan evaluasi model |
| NumPy | Komputasi numerik |
| Pandas | Pengolahan dan analisis data |
| Matplotlib | Visualisasi data dan hasil eksperimen |
| OpenCV | Pengolahan citra |
| Pillow | Pemrosesan citra |
| CNN | Ekstraksi fitur dan klasifikasi citra |
| Transfer Learning | Pemanfaatan model pretrained |
| Vision Transformer | Pemodelan representasi visual berbasis attention |
| PanDerm | Foundation model khusus dermatologi |

## 15. Tujuan Akademik

Proyek DermaVision dikembangkan secara khusus untuk memenuhi tugas akhir mata kuliah Computer Vision.

Tujuan pengembangan proyek ini meliputi:

- Mengimplementasikan konsep Computer Vision dalam permasalahan klasifikasi citra penyakit kulit.
- Memahami pengaruh kualitas dataset terhadap performa model.
- Menerapkan Exploratory Data Analysis dan preprocessing citra.
- Mengembangkan dan membandingkan berbagai arsitektur Deep Learning.
- Mempelajari penerapan Transfer Learning dan Fine-Tuning.
- Mengeksplorasi penggunaan foundation model khusus dermatologi.
- Melakukan evaluasi performa model secara sistematis.
- Mengimplementasikan model terbaik ke dalam aplikasi berbasis web.

Proyek ini tidak dikembangkan untuk kepentingan komersial.

## 16. Lisensi dan Atribusi

Proyek ini menggunakan PanDerm sebagai foundation model pihak ketiga.

Model PanDerm beserta source code terkait dirilis menggunakan lisensi **Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0)** dan diperuntukkan bagi penelitian akademik nonkomersial dengan atribusi yang sesuai.

- Repository resmi: [SiyuanYan1/PanDerm](https://github.com/SiyuanYan1/PanDerm)
- Lisensi: [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)

Seluruh hak dan kredit atas arsitektur, pretrained weights, serta source code asli PanDerm merupakan milik penulis dan kontributor PanDerm.

Checkpoint hasil fine-tuning PanDerm tidak didistribusikan secara publik melalui repository ini.

DermaVision merupakan proyek akademik independen dan tidak memiliki afiliasi resmi dengan tim pengembang PanDerm.

## 17. Disclaimer

DermaVision merupakan aplikasi yang dikembangkan untuk kepentingan akademik, pendidikan, dan penelitian.

Aplikasi ini belum melalui proses validasi klinis dan bukan merupakan perangkat diagnosis medis.

Hasil prediksi yang diberikan oleh aplikasi tidak dapat digunakan sebagai pengganti diagnosis, pemeriksaan, konsultasi, maupun penanganan medis oleh tenaga kesehatan profesional.

## 18. Ucapan Terima Kasih

Ucapan terima kasih disampaikan kepada:

- Dosen pengampu mata kuliah Computer Vision.
- Penyedia dataset penyakit kulit.
- Tim peneliti dan pengembang PanDerm.
- Pengembang library dan framework yang digunakan dalam proyek ini.
- Komunitas open-source yang mendukung perkembangan teknologi Computer Vision dan Deep Learning.

---

**DermaVision — Computer Vision Final Project**

Dikembangkan untuk kepentingan akademik, pendidikan, dan penelitian nonkomersial.
