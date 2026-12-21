# SUMMARY · Tahap 2 — Adaptasi Pengguna Baru (Alif)

> 2 Desember 2026 · nested LOPO 17 peserta V4 (126 episode, 23 overload) · desain `skripsi/Alif/DESAIN_SIMULASI.md` v1 · detail per ronde di [`ROUNDS.md`](ROUNDS.md)

## Pertanyaan

Apakah model beban kognitif umum (model dasar A-ens, sensor saja; B3, sensor + waktu) dapat disesuaikan untuk **pengguna baru** memakai data awal orang itu: *k* menit pertama tanpa label, atau *n* soal pertama berlabel?

## Hasil per skema (A-ens, episode uji yang sama dengan baseline)

| Skema | Titik | AUC baseline → adaptasi | ΔAUC (CI 95%) | AUC dalam-peserta | Verdict |
|---|---|---|---|---|---|
| (a) Normalisasi personal *k* menit | k = 3 | 0,827 → 0,618 | −0,210 (−0,357 s.d. −0,061) | 0,653 → 0,596 | negatif, signifikan di k = 3, 5 |
| (b) Kalibrasi intercept *n* soal | n = 1 | 0,815 → 0,810 | −0,006 (−0,021 s.d. 0,004) | tidak berubah (teori) | netral; B3 BalAcc turun |
| (c) *Fine-tune* warm-start *n* soal | n = 3 | 0,779 → 0,777 | −0,002 (−0,061 s.d. 0,022) | 0,720 → 0,674 | netral/negatif |
| (d) Kombinasi (a)+(b), (a)+(c) | 24 titik | terbaik 0,779 → 0,788 (k = 2, n = 3) | +0,009 (−0,166 s.d. 0,260) | tidak ada pola naik | negatif; 10/24 turun signifikan |

Grafik semua titik: `figures/fig_forest_all_schemes.png`.

## Jawaban rumusan masalah (sementara)

- **RM1 (besar peningkatan):** tidak ada skema yang meningkatkan AUC atau *balanced accuracy* secara berarti. Normalisasi personal (a) dan semua kombinasinya justru menurunkan AUC. Kalibrasi (b) dan *fine-tune* (c) netral.
- **RM2 (berapa menit/soal cukup):** tidak ada titik *k* ∈ {1, 2, 3, 5} menit atau *n* ∈ {1, 2, 3} soal yang memberi manfaat. Untuk (a), penurunan makin jelas pada *k* ≥ 3.
- **RM3 (pembedaan di dalam peserta):** tidak membaik. (b) secara teori tidak bisa mengubahnya (terverifikasi: 0 peserta berubah). (c) tidak menaikkan satu peserta pun. (a) dan kombinasi menaikkan 1–4 peserta dan menurunkan 2–5 peserta, tanpa pola konsisten.

## Mengapa (didukung data)

1. **Model umum memanfaatkan perbedaan antarorang.** Rata-rata skor per peserta saja sudah memberi AUC 0,778 dari 0,826 (Spearman proporsi overload vs rata-rata skor = 0,64). Normalisasi personal menghapus informasi ini tanpa menambah pembedaan di dalam orang. Probabilitas episode non-overload naik lebih banyak daripada episode overload.
2. **Data adaptasi awal tidak berisi overload.** Soal pertama *easy* pada 15/17 peserta. Hanya 2 peserta yang overload di soal pertama, dan 4 peserta di tiga soal pertama. Tingkat overload naik dari 0,12 (soal 1–2) ke 0,30–0,50 (soal 8–9). Kalibrasi dan *fine-tune* berlabel hanya bisa menggeser model ke arah "tidak overload". Pemilihan otomatis di inner-LOPO pun memilih penyesuaian terkecil (τ = 0,25; γ = 10–100).
3. **Data per orang sedikit:** 2–13 soal per peserta, dan AUC dalam-peserta hanya terdefinisi untuk 8–10 peserta.

## Integritas

- Baseline exp00 identik dengan model dasar Tahap 1 (selisih 0,0). Setiap ronde mengecek ulang identitas model dasar dan titik tanpa adaptasi.
- Rincian yang belum ada di desain (kriteria τ/γ, aturan ambang, grid kombinasi) ditetapkan di `ROUNDS.md` **sebelum** setiap run. Tidak ada pemilihan titik terbaik dari hasil outer.
- Diagnostik antar/dalam-peserta (ronde 1) dirancang setelah hasil dan ditandai pasca-hasil.
- Logika kode model dasar tidak diubah. Notebook exp01–03 sempat dirakit ulang (kode identik, sel output hilang); hasil resmi di `outputs/` tidak tersentuh (lihat ROUNDS ronde 4).

## Keterbatasan

- 17 peserta, 23 episode overload; CI lebar, terutama kombinasi.
- Urutan soal selalu *easy* → *hard*, sehingga "data awal" sekaligus "data mudah". Hasil negatif ini berlaku untuk protokol tersebut, belum tentu untuk pengguna nyata yang menghadapi soal beragam sejak awal.
- Label overload = rating subjektif ≥ 7.

## Run resmi

| Ronde | Folder |
|---|---|
| 0 baseline | `exp00_baseline_repro/outputs/nested_round3_20261201T141423Z_05fe301a` |
| 1 skema (a) | `exp01_norm_k/outputs/normk_round1_20261201T143254Z_ac8b3f23` |
| 2 skema (b) | `exp02_calib_n/outputs/calibn_round2_20261202T090223Z_dfe9baf9` |
| 3 skema (c) | `exp03_finetune_n/outputs/finetunen_round3_20261202T091603Z_1e2b80af` |
| 4 skema (d) + per peserta + urutan | `exp04_combined/outputs/combined_round4_20261202T101143Z_271dad0f` |
