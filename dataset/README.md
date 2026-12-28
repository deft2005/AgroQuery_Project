# Dataset

- Sumber: https://huggingface.co/datasets/Omegaindebt/Kisan_Call_Centre_Transcripts
- Dataset asli: 1.000.000 baris. File parquet sekitar 122 MB diunduh otomatis melalui notebook 01 atau prepare.py.
- Atribut input: QueryText; atribut target: QueryType.
- Ringkasan eksperimen aktual tersedia dalam summary.json: 60.000 pertanyaan unik, 8 kategori, split 80:10:10.

Jalankan notebook 01 dan 02 untuk membuat raw.parquet, train.csv, valid.csv, test.csv. File data pertanyaan tidak disertakan dalam ZIP atau repositori; sumber dipertahankan pada URL dan commit yang digunakan agar tidak menyebarkan ulang data mentah. Web menggunakan model yang tersedia dan hanya membutuhkan summary.json.
