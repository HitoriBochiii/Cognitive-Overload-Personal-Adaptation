# Batch 10

Notebook `exp00` mereproduksi model dasar Batch 08. Notebook `exp01` sampai `exp04` menguji normalisasi personal, kalibrasi, fine-tuning, dan kombinasi metode. Kode adaptasi ada di `src/` dan skrip notebook ada di `tools/`.

[Ringkasan hasil](SUMMARY.md) dan [catatan eksperimen](ROUNDS.md)

## Evaluasi Batch 10

[PDF dua halaman](Evaluasi%20Batch%2010/Ringkasan%20Evaluasi%20Batch%2010.pdf) merangkum temuan dan perubahan AUC pada 34 pengaturan untuk setiap model. [Grafik Exp00–Exp04](Evaluasi%20Batch%2010/Grafik/) mengikuti urutan eksperimen. Grafik Exp04 berfokus pada A-ens. Untuk melihat kedua model, buka Gambar V-3 di halaman V-12 naskah.

- [Perbandingan berpasangan](Evaluasi%20Batch%2010/paired_all_schemes.csv) memuat 68 baris dengan `reference = baseline` dan 96 perbandingan tambahan. Nilai positif menunjukkan kenaikan terhadap pembanding.
- [Hasil per peserta](Evaluasi%20Batch%2010/per_participant_all_schemes.csv) memakai kode P01–P17 sesuai aplikasi. Kolom AUC kosong jika peserta hanya memiliki satu kelas pada episode uji.
- [Jumlah peserta](Evaluasi%20Batch%2010/per_participant_counts.csv) merinci perubahan AUC dalam-peserta. Hanya peserta dengan kedua kelas yang masuk hitungan.
- [Himpunan uji](Evaluasi%20Batch%2010/test_sets.csv) merangkum jumlah episode, episode overload, dan peserta. Untuk menelusuri ID episode, gunakan [prediksi aplikasi](../app_simulasi_adaptasi/app_data/predictions.csv) dan cocokkan kolom `episode_id` pada model yang sama.
- [Urutan soal](Evaluasi%20Batch%2010/order_overload_by_position.csv) menggunakan `rank = 0` untuk soal evaluasi pertama.
