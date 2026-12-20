# Simulasi adaptasi

Ikuti [petunjuk instalasi](../README.md) untuk membuka aplikasi. Pilihan **Track model** di bagian atas berlaku untuk kedua tab.

## Per peserta

Untuk mencoba kalibrasi, pilih **P01**, skema **(b) Kalibrasi intersep** dan **2** soal awal berlabel. Dua soal pertama dipakai untuk adaptasi. Tabel **Hasil per soal** menandai delapan soal sisanya sebagai **Dinilai**. Angka kiri pada kartu metrik menunjukkan hasil model umum dan angka kanan menunjukkan hasil setelah adaptasi pada delapan soal yang sama.

Pada skema normalisasi, *k* menentukan jumlah menit awal untuk adaptasi. Pada skema berlabel, *n* menentukan jumlah soal awal. Untuk skema kombinasi, soal baru dinilai jika dimulai setelah periode normalisasi dan berada di luar *n* soal awal.

Garis skor berjalan dan garis ambang selalu memakai A-ens. Jika B3 dipilih, titik akhir soal dan tabel memakai B3 karena prediksi B3 hanya tersedia per soal.

## Ringkasan semua

Pilih AUC gabungan, BalAcc (*balanced accuracy*) atau AUC dalam-peserta untuk membandingkan lima skema pada 34 titik pengaturan. Setiap titik menunjukkan selisih nilai model adaptasi dikurangi nilai model umum pada soal uji yang sama. Nilai positif berarti metrik meningkat. Grafik selisih ini tidak menunjukkan signifikansi statistik.

Pada **Detail per skema**, pilih satu skema untuk melihat nilai masing-masing model. Tabel menyertakan selang kepercayaan 95% untuk AUC gabungan dan BalAcc.

## Pengujian

Jalankan perintah berikut dari folder `app_simulasi_adaptasi`.

```sh
python -m unittest discover -s tests -v
```

Delapan uji dapat berjalan dengan data yang disertakan. Dua uji privasi dilewati jika daftar nama peserta asli tidak tersedia. Saat aplikasi dibuka, aplikasi memeriksa laporan verifikasi dan kecocokan SHA-256 berkas di `app_data/`.
