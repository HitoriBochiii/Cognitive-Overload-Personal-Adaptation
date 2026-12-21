# Tahap 2 · Adaptasi Pengguna Baru

Notebook `exp00` mereproduksi model dasar dari Tahap 1. Notebook `exp01` sampai `exp04` menguji normalisasi personal, kalibrasi, fine-tuning, dan kombinasi metode. Kode model dasar (`model_dasar_*.py`) dan kode adaptasi ada di `src/`, sedangkan skrip pembuat notebook ada di `tools/`.

[Ringkasan hasil](SUMMARY.md) dan [catatan eksperimen](ROUNDS.md)

## Evaluasi Tahap 2

[PDF dua halaman](Evaluasi%20Tahap%202/Ringkasan%20Evaluasi%20Tahap%202.pdf) merangkum temuan dan perubahan AUC pada 34 pengaturan untuk setiap model. [Grafik Exp00–Exp04](Evaluasi%20Tahap%202/Grafik/) mengikuti urutan eksperimen. Grafik Exp04 berfokus pada A-ens. Untuk melihat kedua model, buka Gambar V-3 di halaman V-12 naskah.

- [Perbandingan berpasangan](Evaluasi%20Tahap%202/paired_all_schemes.csv) memuat 68 baris dengan `reference = baseline` dan 96 perbandingan tambahan. Nilai positif menunjukkan kenaikan terhadap pembanding.
- [Hasil per peserta](Evaluasi%20Tahap%202/per_participant_all_schemes.csv) memakai kode P01–P17 sesuai aplikasi. Kolom AUC kosong jika peserta hanya memiliki satu kelas pada episode uji.
- [Jumlah peserta](Evaluasi%20Tahap%202/per_participant_counts.csv) merinci perubahan AUC dalam-peserta. Hanya peserta dengan kedua kelas yang masuk hitungan.
- [Himpunan uji](Evaluasi%20Tahap%202/test_sets.csv) merangkum jumlah episode, episode overload, dan peserta. Untuk menelusuri ID episode, gunakan [prediksi aplikasi](../app_simulasi_adaptasi/app_data/predictions.csv) dan cocokkan kolom `episode_id` pada model yang sama.
- [Urutan soal](Evaluasi%20Tahap%202/order_overload_by_position.csv) menggunakan `rank = 0` untuk soal evaluasi pertama.
