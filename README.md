# Prediksi Gaji Tahunan Profesional Data, AI, dan Teknologi

Final Project Machine Learning (IT6043) - Kelompok GodBless
Informatika - Fakultas Teknologi Informasi | UKDW Yogyakarta
Semester Gasal 2026/2027

## Anggota Kelompok

| NIM | Nama Lengkap | Bagian yang dikerjakan |
|:---:|:---|:---|
| 71231042 | Revaldo Fransisco Hohary | EDA, statistik deskriptif, perumusan kebutuhan sistem, dan penyusunan laporan akhir |
| 71231050 | Samuel Natanael | Alur pre-processing, pelatihan dan perbandingan 4 model regresi, aplikasi Streamlit (app.py), pengelolaan repositori GitHub |
| 71241154 | Indira Mai Narwastu | Pembersihan dan penyiapan dataset, feature engineering, evaluasi metrik performa model, pembuatan grafik visualisasi data |

## Deskripsi Proyek

Gaji di bidang data dan AI sangat bervariasi, tergantung pengalaman, lokasi perusahaan, ukuran perusahaan, dan pola kerja (on-site, hybrid, remote). Project ini membuat model regresi untuk memperkirakan gaji tahunan dalam USD (`salary_in_usd`) dari profil pekerjaan, lalu memasangnya di aplikasi web sederhana yang dibuat dengan **Streamlit**.

Aplikasinya bisa digunakan oleh pencari kerja sebagai gambaran kisaran gaji, dan oleh HR sebagai pembanding saat menyusun standar gaji. Hasilnya berupa perkiraan, bukan angka pasti.

## Alur Kerja

```
Dataset mentah (151.445 baris)
    - hapus duplikat (71.913 baris), lalu kolom bocoran target tidak dipakai sebagai fitur
    - salary, salary_currency, salary_outlier_flag tidak dipakai sebagai fitur (mencegah kebocoran target)
    - tambah fitur baru: is_us_company, same_country
    - ubah target: log1p(salary_in_usd)
    - pre-processing (ordinal, one-hot, scaling)
    - latih dan bandingkan 4 model: Ridge, Random Forest, HistGradientBoosting, Baseline Median dengan tuning RandomizedSearchCV
    - simpan model terbaik ke model.pkl
    - dipakai oleh aplikasi Streamlit (app.py)
```

## Dataset

- **Sumber:** aijobs.net (https://aijobs.net/salaries/), lisensi CC0. Salinannya juga ada di Kaggle (unggahan Debayan Bandyopadhyay).
- **Ukuran:** 151.445 baris mentah. Setelah 79.532 baris duplikat dihapus, tersisa 71.913 baris. File bersihnya ada di `ai_jobs_salaries_clean.csv` (17 kolom: 11 kolom asli ditambah 6 kolom bantu untuk analisis EDA, yaitu `experience_level_label`, `employment_type_label`, `work_mode`, `salary_outlier_flag`, `role_family`, `isco_group_hint`).
- **Target:** `salary_in_usd`, rentang $15.000 sampai $800.000, rata-rata $151.161, median $138.750, skewness 1,48 (miring ke kanan).

## Fitur yang dipakai model

| Fitur | Tipe | Perlakuan | Keterangan |
|:---|:---:|:---|:---|
| `work_year` | Numerik | StandardScaler | Tahun gaji dicatat (2020 sampai 2025) |
| `experience_level` | Ordinal | OrdinalEncoder (EN < MI < SE < EX) | Entry, Mid, Senior, Executive |
| `company_size` | Ordinal | OrdinalEncoder (S < M < L) | Kecil, menengah, besar |
| `employment_type` | Kategori | OneHotEncoder (`min_frequency=20`) | Full-time, part-time, contract, freelance |
| `job_title` | Kategori | OneHotEncoder (`min_frequency=20`) | Judul pekerjaan |
| `employee_residence` | Kategori | OneHotEncoder (`min_frequency=20`) | Negara tempat tinggal karyawan |
| `company_location` | Kategori | OneHotEncoder (`min_frequency=20`) | Negara lokasi perusahaan |
| `remote_ratio` | Numerik | StandardScaler | 0 = on-site, 50 = hybrid, 100 = remote |
| `is_us_company` | Biner (baru) | StandardScaler | 1 jika perusahaan ada di Amerika Serikat |
| `same_country` | Biner (baru) | StandardScaler | 1 jika negara perusahaan sama dengan negara karyawan |

Kolom `salary`, `salary_currency`, dan `salary_outlier_flag` dibuang sebelum training.
`salary_in_usd` didapat langsung dari konversi `salary`, jadi jika kolom tersebut ikut dipakai, model seolah-olah sudah tahu jawabannya (data leakage). 

## Hasil

Data dibagi 80:20 dengan `random_state=42`, yaitu 57.530 baris untuk latih dan 14.383 baris untuk uji. Target dilatih dalam bentuk `log1p`, lalu hasil prediksi dikembalikan ke USD (`expm1`) sebelum MAE dan RMSE dihitung.

| Model | CV R² (log) | Test R² (log) | Test R² (USD) | MAE (USD) | RMSE (USD) |
|:---|:---:|:---:|:---:|:---:|:---:|
| Dummy (median) | -0,0066 | -0,0064 | -0,0259 | 57.686 | 78.796 |
| Ridge (alpha=5) | 0,3978 | 0,4006 | 0,2583 | 46.384 | 67.001 |
| Random Forest (n_estimators=60, max_depth=16, min_samples_leaf=10) | 0,3753 | 0,3820 | 0,2407 | 47.149 | 67.790 |
| HistGradientBoosting (learning_rate=0,08, max_iter=300, max_depth=8, min_samples_leaf=20) | **0,4089** | **0,4118** | **0,2667** | **46.150** | **66.621** |

Model terbaik mengurangi MAE sekitar 20% dibanding baseline median.
HistGradientBoosting paling baik dan disimpan sebagai `model.pkl`, namun selisihnya dengan Ridge kecil.

## Keterbatasan

- R² di atas dihitung pada skala log. Jika dihitung di skala USD, nilainya sekitar 0,27. Model menangkap sebagian pola, namun masih jauh dari akurat.
- Data tidak seimbang: 83,6% perusahaan ada di US, 91,7% baris berasal dari 2024 sampai 2025, 97,5% perusahaan berukuran M, dan 99% kontrak full-time. Perkiraan untuk profil di luar kelompok itu kurang bisa diandalkan. Misalnya Indonesia, yang hanya memiliki 5 baris.
- Tidak ada fitur seperti skill atau industri, padahal keduanya jelas memengaruhi gaji.

## Struktur Folder

```text
app.py                          aplikasi Streamlit
train_model.py                  latih & tuning model, tampilkan perbandingan, simpan model.pkl
model.pkl                       model terbaik (pre-processing + HistGradientBoosting)
analisis_dataset.ipynb          notebook EDA
ai_jobs_salaries_clean.csv      dataset bersih (71.913 baris)
requirements.txt                daftar library
images/                          dibuat otomatis saat train_model.py dijalankan (grafik & metrics_summary.json)
DatasetDanCode/
  salaries.csv                  dataset mentah dari aijobs.net
  README.md                     dokumentasi asli dataset
  LICENSE                       lisensi CC0 1.0
```

## Cara Menjalankan
 
Butuh Python 3.10 atau lebih baru.
 
```bash
git clone https://github.com/SamuelN1508/FinalProject-ML-GodBless.git
cd FinalProject-ML-GodBless
pip install -r requirements.txt
```
 
Jalankan aplikasi:
 
```bash
streamlit run app.py
```
 
Aplikasi terbuka di `http://localhost:8501`. `model.pkl` sudah ada di repositori, jadi tidak perlu training ulang.

Training ulang memakan waktu lama (tuning, kira-kira belasan menit) dan menyimpan grafik ke folder images/
 
Jika ingin melatih ulang dan melihat tabel perbandingan model di terminal (model.pkl dibuat dengan scikit-learn 1.7.0, sesuai requirements.txt):
 
```bash
python train_model.py
```
 
Untuk membuka notebook EDA:
 
```bash
jupyter notebook analisis_dataset.ipynb
```
 
---

Final Project Machine Learning | Kelompok GodBless, FTI UKDW 2026