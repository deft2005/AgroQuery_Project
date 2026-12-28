# AgroQuery

AgroQuery merupakan aplikasi klasifikasi pertanyaan petani
berbasis web menggunakan model Long Short-Term Memory (LSTM)
dan Gated Recurrent Unit (GRU).

Aplikasi ini dikembangkan untuk memenuhi Final Exam Praktikum
Machine Learning dengan tema Agriculture.

## Tujuan

- Mengklasifikasikan pertanyaan berdasarkan permasalahan pertanian.
- Membandingkan performa model LSTM dan GRU.
- Mengetahui pengaruh hyperparameter terhadap performa model.
- Mengimplementasikan model ke dalam aplikasi berbasis web.

## Dataset

Dataset yang digunakan adalah Kisan Call Centre Transcripts
yang diperoleh dari Hugging Face.

Sumber dataset:
https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts

| Informasi | Jumlah |
|---|---:|
| Data awal | 1.000.000 |
| Data unik dan valid | 224.668 |
| Data yang digunakan | 60.000 |
| Training | 48.000 |
| Validation | 6.000 |
| Testing | 6.000 |
| Kelas target | 8 |

Kolom QueryText digunakan sebagai input, sedangkan QueryType
digunakan sebagai target klasifikasi. Kolom KccAns digunakan
secara terpisah untuk fitur pencarian jawaban historis.

## Distribusi Kelas

| Kategori | Jumlah |
|---|---:|
| Plant Protection | 25.777 |
| Weather | 10.760 |
| Government Schemes | 5.857 |
| Cultural Practices | 5.247 |
| Fertilizer Use And Availability | 3.922 |
| Nutrient Management | 3.900 |
| Market Information | 3.086 |
| Varieties | 1.451 |
| Total | 60.000 |

![Distribusi Dataset](results/distribusi_kelas.png)

## Preprocessing

Tahapan pengolahan data meliputi:

1. Pemeriksaan data kosong dan label yang tidak valid.
2. Normalisasi teks dan perubahan huruf menjadi lowercase.
3. Penghapusan karakter yang tidak diperlukan.
4. Penghapusan data duplikat dan label yang bertentangan.
5. Pemilihan delapan kategori dengan jumlah data terbanyak.
6. Stratified sampling sebanyak 60.000 data.
7. Pembagian dataset dengan rasio 80:10:10.
8. Tokenisasi, encoding, dan padding.

Penelitian ini tidak menggunakan data augmentation karena
jumlah dataset sudah memenuhi ketentuan minimum.

## Model

### LSTM

LSTM digunakan untuk mempelajari informasi berdasarkan urutan
kata dalam pertanyaan. Model memiliki input gate, forget gate,
dan output gate untuk mengatur informasi.

### GRU

GRU memiliki struktur yang lebih sederhana dibandingkan LSTM.
Model menggunakan update gate dan reset gate untuk memproses
informasi dalam urutan teks.

## Konfigurasi Training

| Parameter | LSTM | GRU |
|---|---:|---:|
| Embedding dimension | 48 | 48 |
| Hidden size | 48 | 48 |
| Epoch | 3 | 3 |
| Batch size | 256 | 256 |
| Learning rate | 0.003 | 0.003 |
| Dropout | 0.2 | 0.2 |
| Optimizer | Adam | Adam |

## Hyperparameter Tuning

Percobaan tuning dilakukan dengan mengubah learning rate
menjadi 0.002 dan dropout menjadi 0.35 pada model GRU.

| Percobaan | Validation Macro-F1 |
|---|---:|
| LSTM Baseline | 70.94% |
| GRU Baseline | 71.56% |
| GRU Tuning | 69.99% |

Hasil tuning belum meningkatkan performa GRU.
Oleh karena itu, konfigurasi baseline tetap dipertahankan.

![Learning Curves](results/learning_curves.png)

## Hasil Evaluasi

Evaluasi dilakukan menggunakan 6.000 data testing.

| Model | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| LSTM | 77.88% | 72.57% | 79.03% |
| GRU | 77.77% | 71.85% | 78.90% |

![Model Comparison](results/comparison.png)

LSTM memperoleh hasil sedikit lebih tinggi pada data testing.
Namun, GRU direkomendasikan berdasarkan nilai Macro-F1
tertinggi pada data validation.

Macro-F1 digunakan karena distribusi kelas tidak seimbang.

### Confusion Matrix LSTM

![Confusion Matrix LSTM](results/confusion_lstm.png)

### Confusion Matrix GRU

![Confusion Matrix GRU](results/confusion_gru.png)

## Fitur Aplikasi

- Klasifikasi pertanyaan pertanian.
- Perbandingan prediksi LSTM dan GRU.
- Deteksi bahasa otomatis.
- Penerjemahan menggunakan M2M100.
- Confidence score setiap prediksi.
- Distribusi skor delapan kelas.
- Analisis pengaruh kata.
- Pencarian jawaban berdasarkan kemiripan dataset.
- Informasi dataset.
- Visualisasi evaluasi model.

Model M2M100 digunakan sebagai penerjemah tambahan,
bukan sebagai model klasifikasi utama.

Fitur analisis pengaruh kata dilakukan dengan mengukur
perubahan skor prediksi ketika sebuah kata dihilangkan.

## Alur Sistem

1. Pengguna memasukkan pertanyaan.
2. Sistem mendeteksi bahasa pertanyaan.
3. Pertanyaan non-Inggris diterjemahkan ke bahasa Inggris.
4. Teks melalui preprocessing dan encoding.
5. Model LSTM dan GRU melakukan klasifikasi.
6. Sistem menampilkan kategori dan confidence score.
7. Sistem mencari jawaban historis jika indeks jawaban tersedia.

## Struktur Project

```text
AgroQuery/
├── dataset/
├── models/
│   ├── lstm.pt
│   ├── gru.pt
│   └── metadata.json
├── notebooks/
├── results/
├── static/
├── templates/
├── tests/
├── docs/
├── app.py
├── model.py
├── prepare.py
├── train.py
├── requirements.txt
├── pyproject.toml
├── Dockerfile
├── render.yaml
└── README.md
```

## Instalasi

Pastikan Python sudah terinstal.

Install dependency:

```bash
python -m pip install -r requirements.txt
```

Unduh model penerjemah:

```bash
python app.py --download-translator
```

Model penerjemah membutuhkan koneksi internet pada
pengunduhan pertama. Setelah tersimpan dalam cache,
model dapat digunakan secara lokal.

Jalankan aplikasi:

```bash
python app.py
```

Buka aplikasi melalui:

http://127.0.0.1:8000

## Training Ulang

Jika ingin mengulang penelitian dari awal:

```bash
python prepare.py
python train.py --epochs 3 --threads 4
```

Training ulang tidak diperlukan apabila model terlatih
sudah tersedia di folder models.

Untuk menyiapkan fitur pencarian jawaban historis,
pastikan raw.parquet dan train.csv sudah tersedia,
kemudian jalankan:

```bash
python app.py --build-answers
```

## Keterbatasan

- Distribusi data antar kelas tidak seimbang.
- Beberapa kategori memiliki kemiripan kosakata.
- Kualitas penerjemahan dapat memengaruhi hasil prediksi.
- Performa multibahasa belum dievaluasi secara terpisah.
- Penerjemahan pada CPU membutuhkan waktu pemrosesan tambahan.
- Jawaban historis tidak menggantikan konsultasi dengan ahli pertanian.

## Link Live Demo

https://forecasts-song-acknowledge-ones.trycloudflare.com

## Developer

Nama: Ananda Deftfaio Budi Pratama

NIM: 202310370311450

Program Studi Informatika
Universitas Muhammadiyah Malang

Final Exam Praktikum Machine Learning 2026
