# Pengenalan Objek dengan Metode Klasik dan Deep Learning: Pengenalan Gestur Batu, Gunting, Kertas dan Pengenalan Kartu Remi


## Deskripsi Umum Program dan Panduan Penggunaan
Pada tugas ini, penulis telah mengembangkan aplikasi GUI untuk melakukan deteksi objek pada dua task/permasalahan, yaitu deteksi gestur gunting-batu-kertas, dan deteksi kartu remi (playing cards). Permasalahan deteksi objek dapat diselesaikan dengan deep learning, yaitu salah satu metode yang digunakan aplikasi, khususnya model dari rumpun YOLO. Metode yang lebih elementer, yang tidak menggunakan deep learning, juga dieksplorasi dalam implementasi aplikasi ini. Pengguna dapat memberikan citra, salah satu permasalahan yang ingin dideteksi, dan pilihan antara model YOLO dan metode klasik, dan aplikasi akan menunjukkan hasil deteksi. 


Struktur repositori implementasi tugas besar ini adalah seperti tampak pada diagram di atas. Program GUI utama terdapat pada main.py. Folder model digunakan untuk menyimpan model dan eksperimen terkait (termasuk beberapa eksperimen yang akhirnya tidak digunakan dan tidak didokumentasikan). Lalu, folder scripts digunakan untuk beberapa kode pembantu. Di sisi lain, folder src berisi kode-kode utama hasil implementasi, seperti pipeline, ekstraksi fitur, dsb. Terakhir, folder tests berisi pengujian untuk memvalidasi beberapa komponen dalam implementasi. Program dapat dijalankan menggunakan perintah uv run main.py.
	Alur penggunaan GUI adalah sebagai berikut:
- Kasus Mengunggah gambar
1. Pilih model yang diinginkan (pengenalan gestur batu, gunting, dan kertas atau pengenalan kartu remi) dan apakah menggunakan model klasik atau deep learning
2. Sesuaikan checkbox mengenai apakah gambar perlu di-mirror atau tidak
3. Tekan tombol load image
4. Pilih citra yang akan digunakan
5. Tunggu beberapa saat hingga hasil prediksi muncul
- Kasus real-time
1. Pilih model yang diinginkan (pengenalan gestur batu, gunting, dan kertas atau pengenalan kartu remi) dan nyalakan toggle YOLO Detection
2. Tentukan apakah kamera di-mirror atau tidak
3. Tekan tombol Start Camera untuk memulai inferensi real-time
4. Inferensi siap dilakukan
5. Untuk menghentikan inferensi, tekan tombol stop


## Dependensi
### Kebutuhan sistem

- Python **3.13** sesuai `.python-version` dan `requires-python = ">=3.13"` pada `pyproject.toml`.
- [uv](https://docs.astral.sh/uv/) sebagai *package manager* dan pengelola lingkungan virtual.
- Kamera/webcam bersifat opsional dan hanya diperlukan untuk fitur inferensi real-time.

Dependensi langsung dan versi yang terkunci saat ini adalah:

| Library | Versi pada `uv.lock` | Kegunaan utama |
|---|---:|---|
| Flet | 1.1.3 | GUI desktop |
| Joblib | 1.6.0 | Memuat dan menyimpan artefak model klasik RPS |
| Matplotlib | 3.11.2 | Visualisasi hasil evaluasi dan confusion matrix |
| NumPy | 2.5.5 | Operasi array dan komputasi numerik |
| OpenCV Headless | 5.1.0.95 | Decoding citra, segmentasi, transformasi perspektif, dan pemrosesan video |
| Pillow | 13.0.0 | Pembacaan dan encoding citra |
| PyYAML | 6.0.4 | Membaca konfigurasi dataset/model YOLO |
| scikit-image | 0.26.0 | Ekstraksi dan visualisasi fitur HOG |
| scikit-learn | 1.10.0 | Model SVM, preprocessing, dan metrik evaluasi |
| Ultralytics | 8.4.220 | Pelatihan dan inferensi YOLO |
| pytest | 9.2.0 | Menjalankan pengujian otomatis |

`pyproject.toml` menyimpan batas versi dependensi langsung, sedangkan `uv.lock` menyimpan versi tepat dependensi langsung dan transitif. Kedua berkas tersebut harus dipertahankan agar lingkungan program dapat direproduksi.

## Instalasi

### 1. Memasang uv

Jika uv belum tersedia, ikuti petunjuk instalasi pada dokumentasi resmi uv. Contoh instalasi pada Windows PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Pastikan instalasi berhasil:

```powershell
uv --version
```

### 2. Masuk ke folder proyek

```powershell
cd "path\ke\Tugas4_PemrosesanCitra"
```

### 3. Memasang dependensi

Jalankan perintah berikut dari root repositori:

```powershell
uv sync
```

Perintah tersebut akan membaca `pyproject.toml` dan `uv.lock`, menyiapkan lingkungan virtual `.venv`, serta memasang versi dependensi yang telah dikunci. Untuk memastikan instalasi hanya menggunakan versi yang sudah tercatat tanpa memperbarui lockfile, dapat digunakan:

```powershell
uv sync --frozen
```

Model tidak perlu diunduh atau dilatih ulang karena artefak inferensi sudah disertakan dalam repositori.

## Menjalankan Program

Jalankan GUI dari root repositori dengan:

```powershell
uv run python main.py
```
