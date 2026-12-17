# Eksperimen SML — Muhammad Habib Rafi

Dataset primer: ulasan Steam Cities: Skylines II (appid 949230), dikumpulkan dengan `scraping.py` melalui API resmi Steam. Tidak menyimpan SteamID atau nama pengguna; teks telah disamarkan oleh scraper. Target biner `voted_up` adalah rekomendasi pengguna asli, bukan label otomatis atau rating buatan. Model tidak menerima target, hash, bahasa atau timestamp sebagai fitur.

Notebook mengikuti bagian template yang diberikan: Perkenalan Dataset, Import Library, Memuat Dataset, EDA, Data Preprocessing. Markdown template dipertahankan. Salinan sumber template: https://colab.research.google.com/drive/1vSTQWWgGqPGBGHvv8lbeGdoa5N92D_UC

Notebook berada di `preprocessing/Eksperimen_Muhammad-Habib-Rafi.ipynb`. Lima cell preprocessing memperlihatkan normalisasi, filter target/teks pendek, deduplikasi, split stratified, dan ekspor secara manual. Setelah seluruh hasil manual selesai, cell terakhir menjalankan jalur otomatis secara independen dan membuktikan kesamaan DataFrame serta SHA256 keempat file hasil. Bukti: `preprocessing/manual_automatic_parity.json`.

Python 3.12.7:
```sh
pip install -r requirements.txt
python -m ipykernel install --user --name sml312
python preprocessing/automate_Muhammad_Habib_Rafi.py
python execute_notebook.py
```

Normalisasi Unicode dan whitespace, penghapusan teks kosong/kurang dari tiga kata, target invalid, serta deduplikasi teks kanonik dilakukan sebelum split stratified 70/10/20 (seed 42). TF-IDF dipelajari hanya dari train di tahap modelling. Teks panjang tidak dibuang sebagai outlier karena dapat memuat opini bermakna; kosakata dibatasi saat training. Tidak ada standardisasi numerik karena input berupa teks. Statistik, checksum sumber, distribusi kelas dan jumlah overlap tersimpan di `preprocessing/dataset_preprocessing/validation.json`.

Workflow menjalankan preprocessing dan seluruh cell notebook, lalu menyimpan artefak hasilnya. Skor rekomendasi dari sampel bahasa Inggris dan periode tertentu tidak mewakili seluruh pemain atau sentimen tiga kelas.
