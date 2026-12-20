# Adaptasi Pengguna Baru pada Klasifikasi Cognitive Overload Programmer

Penelitian ini menguji apakah data awal pengguna baru dapat meningkatkan kinerja model dalam mengenali *cognitive overload* saat pemrograman. [Eksperimen Batch 10](exp03_personal_adaptation/) membandingkan lima skema adaptasi dengan model dasar A-ens dan B3 dari Batch 08. [Ringkasan hasil](exp03_personal_adaptation/SUMMARY.md) dan [Evaluasi Batch 10](exp03_personal_adaptation/Evaluasi%20Batch%2010/) memuat perbandingan, grafik, serta berkas CSV pada episode uji yang sama.

## Menjalankan simulasi

[Aplikasi Streamlit](app_simulasi_adaptasi/) memutar ulang prediksi untuk 126 episode dari 17 peserta berkode P01–P17. Data simulasi sudah disertakan sehingga aplikasi dapat dijalankan tanpa melatih ulang model.

Gunakan Python 3.14. Buka terminal di folder utama repositori dan jalankan perintah berikut.

```sh
python -m pip install -r requirements.txt
cd app_simulasi_adaptasi
python -m streamlit run app.py
```

Buka alamat lokal yang ditampilkan Streamlit. Pilih **Per peserta** untuk melihat hasil setiap soal atau **Ringkasan semua** untuk membandingkan kelima skema. [Panduan aplikasi](app_simulasi_adaptasi/README.md) menjelaskan cara membaca grafik dan menjalankan pengujian.

## Menjalankan ulang eksperimen

Notebook dan skrip persiapan data menggunakan struktur asli `models/batch-10/` di proyek Adaptive-IDE. Dataset V2 dan V4, referensi Batch 08, serta keluaran mentah eksperimen tidak disertakan di repositori ini.
