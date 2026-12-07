# Prediksi Gaji Tahunan Profesional Data, AI, dan Teknologi

Final Project Machine Learning (IT6043), Kelompok GodBless
Informatika, Fakultas Teknologi Informasi, UKDW Yogyakarta
Semester Gasal 2026/2027

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-Regression_Pipeline-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-EDA_%26_Preprocessing-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_Web_App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

## Anggota Kelompok

| NIM | Nama Lengkap | Bagian yang dikerjakan |
|:---:|:---|:---|
| 71231042 | Revaldo Fransisco Hohary | EDA, statistik deskriptif, laporan |
| 71231050 | Samuel Natanael | Alur pre-processing, pelatihan dan perbandingan model, aplikasi Streamlit, pengelolaan GitHub |
| 71241154 | Indira Mai Narwastu | Penyiapan dataset, feature engineering, evaluasi metrik, visualisasi data |

## 2. Deskripsi Proyek

Gaji di bidang data dan AI sangat bervariasi, tergantung pengalaman, lokasi perusahaan, ukuran perusahaan, dan pola kerja (on-site, hybrid, remote). Project ini membuat model regresi untuk memperkirakan gaji tahunan dalam USD (`salary_in_usd`) dari profil pekerjaan, lalu memasangnya di aplikasi web sederhana yang dibuat dengan **Streamlit**.

Aplikasinya bisa digunakan oleh pencari kerja sebagai gambaran kisaran gaji, dan oleh HR sebagai pembanding saat menyusun standar gaji. Hasilnya berupa perkiraan, bukan angka pasti.

## Alur Kerja

```
Dataset mentah (151.455 baris)
    - hapus duplikat dan kolom yang bocor ke target (71.913 baris)
    - tambah fitur baru: is_us_company, same_country
    - ubah target: log1p(salary_in_usd)
    - pre-processing (ordinal, one-hot, scaling)
    - latih dan bandingkan 3 model: Ridge, Random Forest, HistGradientBoosting
    - simpan model terbaik ke model.pkl
    - dipakai oleh aplikasi Streamlit (app.py)
```

## Dataset

- **Sumber:** aijobs.net (https://aijobs.net/salaries/), lisensi CC0. Salinannya juga ada di Kaggle (unggahan Debayan Bandyopadhyay).
- **Ukuran:** 151.445 baris mentah. Setelah 79.532 baris duplikat dihapus, tersisa 71.913 baris. File bersihnya ada di `Proposal/ai_jobs_salaries_clean.csv` (17 kolom).
- **Target:** `salary_in_usd`, rentang $15.000 sampai $800.000, rata-rata $151.161, median $138.750, skewness 1,48 (miring ke kanan).

## Fitur yang dipakai model

| Fitur | Tipe | Perlakuan | Keterangan |
|:---|:---:|:---|:---|
| `work_year` | Numerik | StandardScaler | Tahun gaji dicatat (2020 sampai 2025) |
| `experience_level` | Ordinal | OrdinalEncoder (EN < MI < SE < EX) | Entry, Mid, Senior, Executive |
| `company_size` | Ordinal | OrdinalEncoder (S < M < L) | Kecil, menengah, besar |
| `employment_type` | Kategori | OneHotEncoder | Full-time, part-time, contract, freelance |
| `job_title` | Kategori | OneHotEncoder (`min_frequency=20`) | Judul pekerjaan |
| `employee_residence` | Kategori | OneHotEncoder (`min_frequency=20`) | Negara tempat tinggal karyawan |
| `company_location` | Kategori | OneHotEncoder (`min_frequency=20`) | Negara lokasi perusahaan |
| `remote_ratio` | Numerik | StandardScaler | 0 = on-site, 50 = hybrid, 100 = remote |
| `is_us_company` | Biner (baru) | StandardScaler | 1 jika perusahaan ada di Amerika Serikat |
| `same_country` | Biner (baru) | StandardScaler | 1 jika negara perusahaan sama dengan negara karyawan |

Kolom `salary`, `salary_currency`, dan `salary_outlier_flag` dibuang sebelum training.
`salary_in_usd` didapat langsung dari konversi `salary`, jadi kalau kolom itu tidak ikut dipakai, model seolah-olah sudah tahu jawabannya (data leakage). 

## Hasil

Data dibagi 80:20 dengan `random_state=42`, yaitu 57.530 baris untuk latih dan 14.383 baris untuk uji. Target dilatih dalam bentuk `log1p`, lalu hasil prediksi dikembalikan ke USD (`expm1`) sebelum MAE dan RMSE dihitung.

| Model | R² (skala log) | MAE (USD) | RMSE (USD) |
|:---|:---:|:---:|:---:|
| Ridge Regression (`alpha=10`) | 0,4006 | 46.382 | 67.013 |
| Random Forest (`n_estimators=100`, `max_depth=16`) | 0,3855 | 47.073 | 67.651 |
| HistGradientBoosting | **0,4134** | **46.094** | **66.524** |

HistGradientBoosting paling baik dan disimpan sebagai `model.pkl`, namun selisihnya dengan Ridge kecil.

## Keterbatasan

- R² di atas dihitung pada skala log. Jika dihitung di skala USD, nilainya sekitar 0,27. Model menangkap sebagian pola, namun masih jauh dari akurat.
- Data tidak seimbang: 83,6% perusahaan ada di US, 91,7% baris berasal dari 2024 sampai 2025, 97,5% perusahaan berukuran M, dan 99% kontrak full-time. Perkiraan untuk profil di luar kelompok itu kurang bisa diandalkan. Misalnya Indonesia, yang hanya memiliki 5 baris.
- Pilihan "Other" di aplikasi tidak ada di data latih, sehingga hasilnya tidak memiliki makna.
- Tidak ada fitur seperti skill atau industri, padahal keduanya jelas memengaruhi gaji.

## Struktur Folder

```text
app.py                      aplikasi Streamlit
train_model.py              latih tiga model, tampilkan perbandingan, simpan model.pkl
model.pkl                   model terbaik (pre-processing + HistGradientBoosting)
requirements.txt            daftar library
Proposal/
  Proposal Final Project.pdf
  analisis_dataset.ipynb    notebook EDA
  ai_jobs_salaries_clean.csv  dataset bersih (71.913 baris)
DatasetDanCode/
  salaries.csv              dataset mentah dari aijobs.net
  README.md                 dokumentasi asli dataset
  LICENSE                   lisensi CC0 1.0
TemplateLaporan/
  TEMPLATE_LAPORAN_AKHIR_PROJECT_-_ML.docx
```

## Cara Menjalankan
 
Butuh Python 3.9 atau lebih baru.
 
```bash
git clone https://github.com/SamuelN1508/FinalProject-ML-GodBless.git
cd FinalProject-ML-GodBless
pip install -r requirements.txt
```
 
Jalankan aplikasi:
 
```bash
streamlit run app.py
```
 
Aplikasi terbuka di `http://localhost:8501`. `model.pkl` sudah ada di repo, jadi tidak perlu training ulang.
 
Kalau ingin melatih ulang dan melihat tabel perbandingan model di terminal (butuh `Proposal/ai_jobs_salaries_clean.csv`):
 
```bash
python train_model.py
```
 
Untuk membuka notebook EDA:
 
```bash
jupyter notebook Proposal/analisis_dataset.ipynb
```
 
---

Final Project IT6043 Machine Learning, Kelompok GodBless, FTI UKDW 2026