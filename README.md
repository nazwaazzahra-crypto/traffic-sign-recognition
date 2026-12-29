# 🚦 TrafficSign AI — Klasifikasi Rambu Lalu Lintas (GTSRB)

Aplikasi web interaktif berbasis **Streamlit** untuk mengklasifikasikan **43 jenis rambu lalu lintas** menggunakan dataset **German Traffic Sign Recognition Benchmark (GTSRB)** serta membandingkan performa dua arsitektur Deep Learning: **Custom CNN** vs **ResNet50**.

Proyek ini disusun sebagai bagian dari Ujian Akhir Praktikum (UAP) oleh **Nazwa**.

---

## ✨ Fitur Utama Web

Dashboard dibangun dengan tampilan **Dark Mode modern** menggunakan **Top Navigation Bar** yang terbagi ke dalam 6 halaman terpisah:

1. **Beranda:** Ringkasan proyek, kartu metrik utama (43 kelas, akurasi kedua model, status sistem), dan pratinjau sampel gambar rambu.
2. **Identifikasi:** Unggah gambar rambu (`JPG`, `PNG`, `JPEG`, `PPM`) atau gunakan contoh cepat dari `assets/sign_examples/` untuk membandingkan prediksi **Custom CNN** vs **ResNet50** lengkap dengan *progress bar* keyakinan dan **Top-3 Probabilitas**.
3. **Dataset & EDA:** Visualisasi distribusi jumlah gambar per kelas, sebaran dimensi gambar, dan contoh hasil augmentasi data.
4. **Evaluasi model:** Perbandingan performa aktual kedua model dengan grafik perbandingan akurasi, efisiensi jumlah parameter, dan tabel ringkasan metrik.
5. **Riwayat:** Mencatat daftar gambar rambu yang telah dianalisis selama sesi web berjalan.
6. **Tentang:** Penjelasan arsitektur model beserta cuplikan detail layer (`cnn_architecture.txt` dan `resnet50_architecture.txt`).

---

## 📊 Hasil Perbandingan Model

| Model | Pendekatan | Ukuran Input | Akurasi Validasi |
| :--- | :--- | :---: | :---: |
| **Custom CNN** *(Rekomendasi)* | Dibangun dari nol (*Scratch*) | `32 × 32 × 3` | **99.80%** |
| **ResNet50** | *Transfer Learning* (50 layer) | `64 × 64 × 3` | **39.33%** |

### Mengapa Custom CNN Unggul Jauh atas ResNet50?
* **Kesesuaian resolusi input:** Arsitektur **ResNet50** dirancang untuk gambar resolusi tinggi (`224×224`, ImageNet). Pada input kecil (`64×64`), proses *downsampling* berulang menyebabkan detail fitur rambu banyak yang hilang.
* **Kompleksitas vs ukuran data:** ResNet50 memiliki puluhan juta parameter yang cenderung mengalami *underfitting* pada epoch terbatas untuk pola rambu yang relatif sederhana.
* **Efisiensi Custom CNN:** Arsitektur ringkas dengan input `32×32` sangat sesuai dengan ukuran asli dataset GTSRB sehingga lebih cepat konvergen dan akurat.

---

## 📈 Visualisasi Dataset & Evaluasi

### 1. Perbandingan Performa Model
![Perbandingan Performa Model](results/model_performance_comparison.png)

### 2. Perbandingan Efisiensi Parameter
![Perbandingan Efisiensi Model](results/model_efficiency_comparison.png)

### 3. Distribusi Kelas Dataset GTSRB
![Distribusi Kelas GTSRB](results/class_distribution.png)

### 4. Sebaran Dimensi Gambar
![Dimensi Gambar](results/image_dimensions.png)

### 5. Contoh Augmentasi Data
![Contoh Augmentasi](results/augmentation_examples.png)

### 6. Contoh Rambu Lalu Lintas (`assets/sign_examples/`)
| Class 0 | Class 1 | Class 2 | Class 3 |
| :---: | :---: | :---: | :---: |
| ![Class 0](assets/sign_examples/class_0.png) | ![Class 1](assets/sign_examples/class_1.png) | ![Class 2](assets/sign_examples/class_2.png) | ![Class 3](assets/sign_examples/class_3.png) |

---

## 🗂️ Struktur Folder Proyek

```text
traffic-sign-recognition/
├── .streamlit/
│   └── config.toml                # Konfigurasi tema Dark Mode Streamlit
├── assets/
│   └── sign_examples/             # 43 contoh gambar rambu (class_0 - class_42) untuk uji cepat
├── models/
│   ├── cnn_gtsrb.keras            # Model terlatih Custom CNN
│   ├── resnet_gtsrb.keras         # Model terlatih ResNet50
│   ├── labels.json                # Pemetaan ID kelas ke nama rambu
│   └── metrics.json               # Akurasi validasi model
├── notebooks/
│   └── training_gtsrb.ipynb       # Notebook eksplorasi, preprocessing & training
├── results/                       # Hasil EDA, grafik evaluasi, ringkasan JSON/CSV & arsitektur
├── utils/
│   ├── preprocessing.py           # Fungsi bantuan resize & normalisasi citra
│   ├── prepare_assets.py          # Script menyalin sampel gambar ke assets/sign_examples
│   └── generate_results.py        # Script otomatis pembuat file EDA & grafik evaluasi
├── app.py                         # Aplikasi web utama (Streamlit multi-page)
├── requirements.txt               # Daftar library Python yang dibutuhkan
├── .gitignore                     # Mengecualikan folder dataset/ agar repo tetap ringan
└── README.md                      # Dokumentasi proyek