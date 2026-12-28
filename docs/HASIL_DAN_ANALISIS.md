# Hasil dan analisis AgroQuery

## 1. Data penelitian

Data mentah memiliki **1,000,000** baris. Setelah menyaring label invalid, teks kosong, teks dengan label bertentangan, dan duplikat, tersisa 224,668 data unik yang valid. Dari delapan kelas terbanyak terdapat 189,589 data. Eksperimen menggunakan sampel stratified 60,000 data tanpa augmentasi.

| Bagian | Jumlah | Proporsi |
|---|---:|---:|
| train | 48,000 | 80% |
| valid | 6,000 | 10% |
| test | 6,000 | 10% |

![Distribusi kelas](../results/distribusi_kelas.png)

| Kategori | Jumlah |
|---|---:|
| Plant Protection | 25,777 |
| Weather | 10,760 |
| Government Schemes | 5,857 |
| Cultural Practices | 5,247 |
| Fertilizer Use And Availability | 3,922 |
| Nutrient Management | 3,900 |
| Market Information | 3,086 |
| Varieties | 1,451 |

## 2. Percobaan dan tuning

| Percobaan | Learning rate | Dropout | Macro-F1 validasi terbaik | Durasi (detik) |
|---|---:|---:|---:|---:|
| LSTM baseline | 0.003 | 0.2 | 0.7094 | 19.20 |
| GRU baseline | 0.003 | 0.2 | 0.7156 | 20.56 |
| GRU tuning | 0.002 | 0.35 | 0.6999 | 23.52 |

![Kurva belajar](../results/learning_curves.png)

Pemilihan checkpoint dilakukan berdasarkan macro-F1 validation, bukan test. Konfigurasi tuning tidak otomatis dipilih apabila hasil validasinya lebih rendah.

## 3. Hasil pengujian

Data uji berjumlah 6,000 pertanyaan. Berikut hasil aktual training yang dijalankan pada perangkat cpu.

| Model | Akurasi | Macro-F1 | Weighted-F1 | Parameter | Checkpoint |
|---|---:|---:|---:|---:|---|
| LSTM | 77.88% | 72.57% | 79.03% | 595,208 | LSTM baseline |
| GRU | 77.77% | 71.85% | 78.90% | 590,504 | GRU baseline |

![Perbandingan metrik](../results/comparison.png)

Pada data uji, LSTM memperoleh macro-F1 tertinggi, yaitu 72.57%, selisih 0.72 poin persentase dibanding GRU. Pilihan aplikasi berdasarkan macro-F1 validasi adalah GRU. Perbedaan ini merupakan hasil satu pembagian data dan tidak berarti satu arsitektur selalu lebih unggul.
GRU menggunakan 590,504 parameter, sedangkan LSTM menggunakan 595,208. Macro-F1 penting karena jumlah kelas tidak seimbang; misalnya Plant Protection jauh lebih banyak daripada Varieties. Nilai akurasi sendiri dapat menyembunyikan kesalahan pada kelas minoritas.

## 4. Analisis per kelas

| Kategori | F1 LSTM | F1 GRU |
|---|---:|---:|
| Cultural Practices | 0.5383 | 0.5179 |
| Fertilizer Use And Availability | 0.6036 | 0.6145 |
| Government Schemes | 0.8225 | 0.8244 |
| Market Information | 0.8347 | 0.8175 |
| Nutrient Management | 0.5307 | 0.5184 |
| Plant Protection | 0.8385 | 0.8441 |
| Varieties | 0.6949 | 0.6721 |
| Weather | 0.9424 | 0.9391 |

Pada LSTM, F1 paling rendah ditemukan pada kategori Nutrient Management (0.5307). Kesalahan non-diagonal terbesar adalah Plant Protection yang diprediksi sebagai Nutrient Management (216 kasus). Kemiripan istilah antarkategori dan ketidakseimbangan data merupakan kemungkinan penyebab, tetapi perlu pemeriksaan sampel kesalahan untuk memastikannya.
![Confusion matrix LSTM](../results/confusion_lstm.png)

Pada GRU, F1 paling rendah ditemukan pada kategori Cultural Practices (0.5179). Kesalahan non-diagonal terbesar adalah Plant Protection yang diprediksi sebagai Cultural Practices (220 kasus). Kemiripan istilah antarkategori dan ketidakseimbangan data merupakan kemungkinan penyebab, tetapi perlu pemeriksaan sampel kesalahan untuk memastikannya.
![Confusion matrix GRU](../results/confusion_gru.png)

## 5. Kesimpulan

Kedua model dapat menjalankan klasifikasi pertanyaan pertanian menjadi delapan kategori. Untuk eksperimen ini, GRU dipilih berdasarkan hasil validasi. Aplikasi tetap menyediakan pilihan kedua model agar pengguna dapat langsung membandingkan hasil prediksi.
Pengembangan berikutnya dapat mencoba vocabulary lebih besar, model multilingual, jumlah epoch lebih banyak dengan early stopping, dan evaluasi berdasar bahasa/kelompok pertanyaan. Hasil tidak dimaksudkan sebagai jaminan ketepatan saran pertanian.

## 6. Persiapan demo

- Jalankan aplikasi, masukkan pertanyaan contoh, dan pilih kedua model.
- Jelaskan arti skor confidence dan perubahan skor setelah penghapusan kata.
- Buka grafik confusion matrix dan bandingkan macro-F1.
- Tunjukkan bahwa test set tidak dipakai memilih checkpoint.
- Jelaskan keterbatasan bahasa dan data tidak seimbang.
