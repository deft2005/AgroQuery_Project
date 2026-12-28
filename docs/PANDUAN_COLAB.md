# Menjalankan notebook di Colab

1. Ekstrak ZIP project di komputer.
2. Upload folder `AgroQuery` ke root Google Drive (My Drive). Pastikan `model.py` langsung berada di `MyDrive/AgroQuery/model.py`.
3. Buka notebook `01_EDA.ipynb` dengan Google Colab melalui Drive.
4. Jalankan cell dari atas. Pilih GPU melalui menu runtime jika tersedia; CPU juga bisa digunakan. Notebook 01 memasang dependency.
5. Buka notebook berikutnya berurutan. Jika membuka runtime baru dan paket belum tersedia, jalankan `%pip install -r /content/drive/MyDrive/AgroQuery/requirements.txt` terlebih dahulu di cell baru.
6. Semuanya memakai folder Drive yang sama. Jangan menghapus split CSV atau mengganti dataset di tengah eksperimen.
7. Setelah notebook 05 selesai, unduh `hasil_training.zip` jika ingin memakai model baru di aplikasi lokal. Ekstrak isinya ke folder AgroQuery; folder models/ dan results/ akan diperbarui.

Untuk menjalankan web tanpa mengulang training, cukup pakai model yang sudah ada di project. Data mentah maupun split CSV tidak diperlukan untuk prediksi.
