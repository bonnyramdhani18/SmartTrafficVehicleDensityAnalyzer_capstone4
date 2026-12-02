# 🚦 Smart Traffic & Vehicle Density Analyzer (YOLO11s)

Aplikasi deteksi objek kendaraan dan analisis kepadatan lalu lintas berbasis **Computer Vision (YOLO11s)** dan **Streamlit**, dikembangkan sebagai Capstone Project Module 4.

## Fitur Utama Sistem
1. **Deteksi Multi-Kelas:** Mengenali 3 kategori kendaraan (`Car`, `Van`, `Bus`).
2. **Konversi Satuan Mobil Penumpang (SMP):** Menghitung beban jalan berdasarkan bobot dimensi kendaraan (`Car = 1.0`, `Van = 1.2`, `Bus = 2.5`).
3. **Analisis Okupansi Ruang Jalan:** Menghitung rasio luas *bounding box* kendaraan terhadap total area gambar.
4. **Klasifikasi Status Kepadatan Otomatis:** Mengklasifikasikan kondisi jalan (*Jalan Kosong*, *Lancar*, *Padat Merayap*, atau *Macet / Kepadatan Tinggi*) beserta rekomendasi penanganan lalu lintas.

## Pipeline & Arsitektur Model
* **Dataset:** Vehicle Detection Dataset (3 kelas: `bus`, `car`, `van`) dengan pembagian data *train*, *valid*, dan *test*.
* **Data Preprocessing & Non-Geometric Augmentation:** Menggunakan `Albumentations` (*RandomBrightnessContrast*, *GaussNoise*, *MotionBlur*) pada kelas minoritas (`van`) tanpa transformasi geometris (*flip*/*rotate*) untuk menjaga orientasi spasial objek.
* **Model Architecture:** **YOLO11 Small (`yolo11s.pt`)** dengan input resolusi `640x640`, optimizer `AdamW`, dan penonaktifan augmentasi geometris bawaan YOLO (`fliplr=0.0`, `mosaic=0.0`, `degrees=0.0`).

## Struktur Project
├── models/
│   └── best.pt              # Bobot model YOLO11s hasil training
├── samples/
│   ├── sample_1.jpg         # Gambar sampel pengujian 1
│   ├── sample_2.jpg         # Gambar sampel pengujian 2
│   └── sample_3.jpg         # Gambar sampel pengujian 3
├── analyzer.py              # Modul perhitungan SMP, okupansi jalan, dan status kepadatan
├── app.py                   # Aplikasi basis Streamlit
├── packages.txt             # Dependensi sistem Linux untuk Streamlit Cloud
├── requirements.txt         # Dependensi library Python
└── README.md                

## Link Streamlit & Video
Streamlit : https://smarttraffic.streamlit.app
Video     : https://drive.google.com/file/d/1EXpgPypXlfCZDILXtCKwXehy6mXh3X-X/view?usp=sharing