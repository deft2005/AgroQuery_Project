# Catatan untuk demo ke aslab

## Pembuka singkat

Project ini dibuat untuk klasifikasi pertanyaan dari petani. Inputnya berupa teks pertanyaan dan outputnya adalah kategori yang paling sesuai. Data diambil dari Kisan Call Centre India. Setelah preprocessing dan filtering, digunakan 60.000 pertanyaan unik dengan delapan kelas. Saya membandingkan LSTM dan GRU, lalu menggunakan Flask supaya model bisa dicoba melalui web.

## Yang ditunjukkan saat demo

1. Buka aplikasi, pilih kedua model.
2. Masukkan pertanyaan "Weather forecast for tomorrow". Perhatikan hasil kedua model dan ranking kategori.
3. Jelaskan pengaruh kata: aplikasi menghilangkan satu kata dari input dan melihat perubahan skor kategori awal. Angka positif berarti kata tersebut mendukung skor, angka negatif berarti mengurangi skor.
4. Buka bagian Evaluasi model. LSTM mendapat accuracy 77,88% dan macro-F1 72,57% di data test. GRU mendapat accuracy 77,77% dan macro-F1 71,85%. GRU dipilih dari validasi, bukan dari hasil test.
5. Buka confusion matrix untuk melihat kelas yang masih sering tertukar.

## Pertanyaan yang mungkin muncul

**Kenapa memilih LSTM dan GRU?**  
Kedua model termasuk recurrent neural network dan bisa membaca urutan kata. GRU memiliki gate dan parameter yang lebih sedikit daripada LSTM sehingga cocok dibandingkan dengan LSTM.

**Kenapa bukan seluruh satu juta data?**  
Data asli mengandung duplikasi, beberapa label invalid dan kelas langka. Setelah dibersihkan saya mengambil 60.000 data secara stratified, lebih dari minimum 50.000 data di modul. Eksperimen menjadi lebih ringan tanpa membuat data palsu.

**Apa arti split 80:10:10?**  
48.000 data untuk belajar bobot model, 6.000 untuk validasi dan tuning, 6.000 untuk pengujian akhir. Kosakata juga dibuat dari data training saja.

**Mengapa ada macro-F1?**  
Jumlah data setiap kategori berbeda. Macro-F1 merata-ratakan F1 setiap kelas, sehingga kelas minoritas ikut diperhatikan. Accuracy menunjukkan proporsi prediksi yang benar secara keseluruhan.

**Apakah tuning berhasil?**  
Pada percobaan ini konfigurasi GRU dengan dropout 0,35 dan learning rate 0,002 justru menurunkan macro-F1 validasi dari 0,7156 menjadi 0,6999. Karena itu model baseline dipertahankan.

**Apa kelemahannya?**  
Data berasal dari pertanyaan petani India dan tidak seimbang. Penelitian belum mengevaluasi bahasa Indonesia secara khusus. Model bisa salah mengklasifikasikan pertanyaan dengan kosakata baru, dan tidak bertugas memberikan saran pertanian.
