# Tahap 2 · Adaptasi Pengguna Baru · Catatan Ronde

Desain dikunci di `skripsi/Alif/DESAIN_SIMULASI.md` v1 (1 Des 2026) sebelum hasil metode baru dilihat.

## Ronde 0 · Reproduksi model dasar (exp00) — 1 Des 2026

- Notebook: `exp00_baseline_repro/EyeHeartCognitiveLoad.ipynb` (salinan notebook model dasar Tahap 1 ronde 3; hanya lokasi output & rujukan run exp01 resmi yang diubah).
- Run: `exp00_baseline_repro/outputs/nested_round3_20261201T141423Z_05fe301a` (745 s).
- Environment: Python 3.14.10, numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, scikit-learn 1.7.2.
- Dibandingkan dengan run resmi model dasar Tahap 1 `nested_round3_20261127T031955Z_8703732e`: **prediksi outer A-ens, A, dan B3 identik** (selisih probabilitas maksimum 0,0; prediksi kelas sama 100%).

| Model | AUC | Balanced acc. | Akurasi | AUC dalam-peserta (10 peserta) |
|---|---:|---:|---:|---:|
| A-ens (sensor) | 0,8257 | 0,7676 | 78,6% | 0,7116 |
| B3 (sensor + waktu) | 0,8902 | 0,8402 | 84,9% | 0,8845 |
| Konteks saja | 0,8185 | 0,8111 | 80,2% | 0,9087 |

**Verdict:** gerbang G2 lolos. Prediksi outer run ini menjadi baseline resmi Tahap 2.
Catatan: traceback `KeyError` dari `joblib ... resource_tracker` di log hanya peringatan pembersihan folder sementara di Windows, tidak memengaruhi hasil.

## Ronde 1 · Skema (a) normalisasi personal k menit (exp01) — 1 Des 2026

- Run: `exp01_norm_k/outputs/normk_round1_20261201T143254Z_ac8b3f23`. Desain sesuai DESAIN_SIMULASI v1 §4(a), ditetapkan sebelum run.
- Cek k = 0 vs exp00: identik (run akan berhenti bila tidak).
- Episode uji (mulai ≥ k menit dari awal sesi pertama): 126 / 110 / 97 / 90 / 71 untuk k = 0/1/2/3/5.

| k | A-ens baseline AUC | A-ens (a) center | A-ens (a) center_scale | B3 baseline | B3 (a) center |
|---|---:|---:|---:|---:|---:|
| 1 | 0,833 | 0,676 (Δ −0,157) | 0,788 (Δ −0,045) | 0,885 | 0,820 (Δ −0,064) |
| 2 | 0,835 | 0,773 (Δ −0,062) | 0,677 (Δ −0,158) | 0,874 | 0,831 (Δ −0,043) |
| 3 | 0,827 | 0,618 (Δ −0,210, CI −0,36 s.d. −0,06) | 0,710 (Δ −0,117) | 0,867 | 0,769 (Δ −0,098, CI −0,18 s.d. −0,02) |
| 5 | 0,816 | 0,646 (Δ −0,170, CI −0,32 s.d. −0,05) | 0,742 (Δ −0,074) | 0,872 | 0,741 (Δ −0,130, CI −0,23 s.d. −0,05) |

**Verdict:** skema (a) **tidak** meningkatkan kinerja; pada k = 3 dan 5 penurunannya signifikan (CI ΔAUC di bawah 0). AUC dalam-peserta varian center_scale naik di k = 1–2 (0,82 / 0,81 vs 0,66 / 0,63), tetapi hanya 9 peserta, tidak stabil, dan turun di k = 5 (0,48).

### Diagnostik pasca-hasil (bukan metode baru, tidak mengubah hasil resmi)

Dirancang **setelah** melihat hasil di atas. Skor setiap episode dipecah menjadi rata-rata skor peserta (komponen antarpeserta) dan simpangan dari rata-rata itu (komponen dalam-peserta):

| Prediksi | AUC total | Hanya rata-rata peserta | Hanya simpangan |
|---|---:|---:|---:|
| A-ens baseline (126 episode) | 0,826 | **0,778** | 0,744 |
| (a) center, k = 3 | 0,618 | 0,610 | 0,556 |
| (a) center_scale, k = 1 | 0,788 | 0,702 | 0,693 |

- Korelasi Spearman antara proporsi overload peserta dan rata-rata skor baseline peserta: **0,64**.
- Tafsiran sementara: sebagian besar AUC baseline berasal dari **membedakan orang** (peserta yang sering menilai soal sulit punya tingkat sinyal berbeda). Normalisasi personal menghapus informasi antarpeserta itu, tetapi tidak menambah pembedaan di dalam peserta. Ini langsung relevan untuk RM1 dan RM3.
- Kemungkinan penyebab tambahan yang perlu dibahas: data *k* menit hampir seluruhnya dari soal easy pertama (bukan istirahat), dan statistik dari 6–58 window berisik.

**Ronde lanjutan untuk skema (a)** tidak dijalankan sebelum dibahas dengan pembimbing. Bila dijalankan, wajib dicatat sebagai ronde 2 pasca-hasil.

## Ronde 2 · Skema (b) kalibrasi intercept n soal (exp02) — 2 Des 2026

**Rincian ditetapkan sebelum run** (melengkapi DESAIN_SIMULASI v1 §4(b), yang belum menyebut kriteria pemilihan τ dan aturan ambang):
- n ∈ {0, 1, 2, 3}; data kalibrasi = n episode pertama peserta (urut `start_ms`), data uji = sisanya.
- δ = argmin log-loss episode kalibrasi + δ²/(2τ²). τ ∈ {0,25; 0,5; 1; 2} dipilih per outer fold dan per n dengan simulasi yang sama pada peserta inner (skor inner-OOF ensemble + Platt fold); kriteria = log-loss berbobot kelas seimbang pada episode uji inner; seri → τ lebih kecil.
- Varian utama `recal`: ambang Youden dihitung ulang dari probabilitas inner yang sudah dikalibrasi. Varian `fixed_thr`: ambang baseline fold. Varian "ambang personal" setara `fixed_thr` untuk prediksi biner (AUC = baseline), jadi tidak dihitung terpisah.
- Prediksi: AUC dalam-peserta tidak berubah (cek otomatis); manfaat, bila ada, hanya pada AUC gabungan, balanced accuracy, dan Brier.
- Run: `exp02_calib_n/outputs/calibn_round2_20261202T090223Z_dfe9baf9` · gambar `fig_calibn_curves.png` · ±6 menit.
- Cek otomatis: model dasar identik dengan exp00 (selisih 0,0); n = 0 identik dengan baseline; perubahan AUC dalam-peserta = 0,0 (sesuai teori).
- Episode uji: 126 / 109 / 92 / 77 untuk n = 0/1/2/3. Peserta yang melihat overload di soal kalibrasi: 0 / 2 / 2 / 4 dari 17.

| n | A-ens baseline AUC / BalAcc | A-ens (b) recal | B3 baseline | B3 (b) recal | Brier A-ens base → (b) |
|---|---|---|---|---|---|
| 1 | 0,815 / 0,755 | 0,810 / 0,755 (ΔAUC −0,006, CI −0,021 s.d. 0,004) | 0,875 / 0,825 | 0,872 / 0,795 (ΔBalAcc −0,031) | 0,161 → 0,153 |
| 2 | 0,805 / 0,746 | 0,805 / 0,746 (ΔAUC 0,000) | 0,862 / 0,819 | 0,862 / 0,760 (ΔBalAcc −0,059, CI −0,149 s.d. 0,000) | 0,156 → 0,152 |
| 3 | 0,779 / 0,706 | 0,778 / 0,706 (ΔAUC −0,001) | 0,838 / 0,816 | 0,838 / 0,754 (ΔBalAcc −0,062, CI −0,179 s.d. 0,000) | 0,167 → 0,161 |

- τ terpilih di inner hampir selalu kecil (A-ens: 0,25 pada 16/17 fold untuk n = 2–3) → simulasi inner sendiri menilai kalibrasi dari soal awal nyaris tak berguna, sehingga δ ditarik kuat ke 0. Rata-rata δ negatif (A-ens −0,04 s.d. −0,08; B3 −0,09 s.d. −0,16 logit): soal awal hampir selalu non-overload, jadi probabilitas digeser turun.
- Varian `fixed_thr` A-ens: ΔBalAcc −0,018 / +0,007 / −0,015 (CI melewati 0). Varian `recal` A-ens menghasilkan prediksi biner yang sama persis dengan baseline (geseran δ kecil diimbangi ambang 0,475).

**Verdict:** skema (b) **netral** untuk A-ens (AUC dan BalAcc praktis tidak berubah; Brier sedikit membaik, log-loss seimbang sedikit memburuk) dan **cenderung merugikan** B3 (recall turun karena probabilitas digeser ke bawah; CI ΔBalAcc menyentuh 0). Sesuai prediksi DESAIN §9 butir 4: kalibrasi berlabel dari soal awal tidak efektif karena urutan soal easy → hard. Tidak ada ronde lanjutan skema (b) yang direncanakan.

## Ronde 3 · Skema (c) fine-tune warm-start n soal (exp03) — 2 Des 2026

**Rincian ditetapkan sebelum run** (melengkapi DESAIN_SIMULASI v1 §4(c)):
- n ∈ {1, 2, 3}; data kalibrasi = n episode pertama peserta, uji = sisanya (sama dengan ronde 2).
- Hanya 8 anggota LogReg (target bin) yang disesuaikan; 8 anggota Ridge tetap. Objektif: Σ a_i·logloss + γ‖Δ‖² (Δ termasuk intercept), a_i = 1/jumlah window episode. L-BFGS dari Δ = 0.
- γ ∈ {1, 10, 100} dipilih per outer fold, per n, per track lewat simulasi yang sama pada peserta inner; kriteria log-loss berbobot kelas seimbang pada episode uji inner; seri → γ lebih besar.
- Standardisasi ensemble, Platt, dan stacker B3 tetap dari skor inner-OOF tanpa adaptasi. Ambang utama `recal` (dari probabilitas inner teradaptasi), varian `fixed_thr`.
- Ukuran kunci RM3: AUC dalam-peserta (satu-satunya skema yang bisa mengubahnya selain (a)).
- Run: `exp03_finetune_n/outputs/finetunen_round3_20261202T091603Z_1e2b80af` · gambar `fig_finetunen_curves.png` · ±6,5 menit. (Run pertama 09:15Z gagal sebelum menghasilkan apa pun karena `expit` tidak terbaca di worker joblib; diperbaiki dengan impor lokal, tanpa mengubah desain. Folder kosongnya dihapus.)
- Cek otomatis: salinan alur LogReg identik dengan model dasar (selisih 0,0); rekonstruksi n = 0 identik dengan exp00 (A-ens & B3).

| n | A-ens baseline AUC / BalAcc / dalam-peserta | A-ens (c) recal | B3 baseline | B3 (c) recal |
|---|---|---|---|---|
| 1 | 0,815 / 0,755 / 0,701 | 0,812 / 0,802 / 0,692 (ΔAUC −0,004, CI −0,017 s.d. 0,004; ΔBalAcc +0,048, CI −0,070 s.d. 0,205) | 0,875 / 0,825 / 0,873 | 0,874 / 0,825 / 0,873 |
| 2 | 0,805 / 0,746 / 0,660 | 0,803 / 0,726 / 0,660 (ΔBalAcc −0,021) | 0,862 / 0,819 / 0,922 | 0,862 / 0,819 / 0,922 |
| 3 | 0,779 / 0,706 / 0,720 | 0,777 / 0,650 / 0,674 (ΔBalAcc −0,056, CI −0,143 s.d. 0,000) | 0,838 / 0,816 / 0,908 | 0,826 / 0,762 / 0,892 (ΔAUC −0,012, CI −0,047 s.d. 0,000) |

- γ terpilih sebagian besar 10–100 (penyesuaian kecil); median ‖Δ‖ outer: 0,24–0,38 (γ = 1), 0,05–0,10 (γ = 10), ≈0,01 (γ = 100).
- **AUC dalam-peserta per peserta:** dari 8–10 peserta yang terdefinisi, tidak ada yang naik. Hanya P03 yang berubah, dan turun (n = 1: 0,833 → 0,750; n = 3: 0,750 → 0,375). Peserta lain sama persis.
- Varian `fixed_thr` A-ens: ΔBalAcc −0,007 / 0,000 / +0,010.

**Verdict:** skema (c) **tidak** meningkatkan pembedaan di dalam peserta (RM3 terjawab negatif) dan tidak meningkatkan AUC gabungan. Kenaikan BalAcc A-ens di n = 1 (+0,048) hanya efek pergeseran ambang (`fixed_thr` tidak naik), CI-nya lebar, dan berbalik negatif di n = 2–3, jadi tidak dianggap manfaat. Penyebab utama sama dengan skema (b): soal kalibrasi hampir selalu non-overload (hanya 2–4 dari 17 peserta melihat overload), sehingga fine-tune hanya bisa "menggeser" model, bukan mempelajari arah pembeda overload milik orang itu.

## Ronde 4 · Skema (d) kombinasi + analisis per peserta + urutan soal (exp04) — 2 Des 2026

**Rincian ditetapkan sebelum run** (melengkapi DESAIN_SIMULASI v1 §4(d) dan §8 butir 5):
- (a)+(b) dan (a)+(c) pada grid penuh k ∈ {1, 2, 3, 5} × n ∈ {1, 2, 3} (24 titik per track). (a) = `center`; (b)/(c) memakai kode exp02/exp03 tanpa perubahan, dengan τ/γ dipilih di inner pada fitur yang sudah dinormalisasi. Semua titik dilaporkan, tanpa memilih kombinasi terbaik.
- Episode uji = mulai ≥ k menit DAN urutan ≥ n. Pembanding pada episode yang sama: baseline exp00, (a) saja (exp01), (b) saja (exp02), (c) saja (exp03). Cek: (a) dihitung ulang harus identik dengan exp01.
- Analisis per peserta dan urutan soal bersifat deskriptif (bukan metode baru). Analisis urutan soal hanya memakai label/urutan, dirancang sebelum melihat hasil kombinasi tetapi setelah melihat hasil (a)–(c).
- Catatan perakitan: saat menyiapkan ronde ini, `tools/build_notebooks.py` sempat dijalankan tanpa argumen sehingga notebook exp01–exp03 dirakit ulang (kode identik) dan sel output eksekusinya hilang. Hasil resmi (CSV, manifest, gambar, run.log) di `outputs/` tidak tersentuh. Perakit kini menolak menimpa notebook yang sudah dieksekusi kecuali `--force`.
- Percobaan run pertama (09:40Z) dihentikan oleh batas waktu 30 menit di tahap ringkasan bootstrap (serial, ±1 juta iterasi); pemodelan sudah selesai tanpa error. Folder parsialnya dihapus. Tahap ringkasan kini paralel (joblib, fungsi model dasar sama → angka identik); desain tidak berubah.
- Run: `exp04_combined/outputs/combined_round4_20261202T101143Z_271dad0f` · gambar `fig_forest_all_schemes.png` (salinan di `figures/`) · ±11 menit (pemodelan 4 × ±41 s, bootstrap paralel 453 s).
- Cek otomatis: (a) dihitung ulang identik dengan exp01 untuk semua k, A-ens & B3 (selisih 0,0).

**Kombinasi vs baseline (A-ens, 24 titik):**
- Tidak ada titik dengan ΔAUC positif yang berarti. Nilai terbaik: (a)+(b) k = 2, n = 3: +0,009 (CI −0,166 s.d. 0,260).
- 10 dari 24 titik turun signifikan (CI atas < 0): semua titik k = 5 (ΔAUC −0,105 s.d. −0,176) dan k = 3 dengan n = 1–2 (ΔAUC −0,195 s.d. −0,218).
- B3: tidak ada titik yang naik berarti (ΔAUC −0,016 s.d. −0,120); 6 dari 24 turun signifikan (k = 3 dan k = 5, sebagian besar (a)+(c)).

**Kombinasi vs komponennya (A-ens):** dibanding (a) saja pada episode yang sama, menambahkan (b) atau (c) mengubah AUC sebesar −0,038 s.d. +0,042 (hampir semua CI melewati 0). Satu titik, (a)+(b) k = 1, n = 3 vs (a) k = 1 (+0,042, CI 0,002 s.d. 0,086), ada di batas signifikan; dengan 24 perbandingan, ini diperlakukan sebagai kebetulan, bukan temuan. Kombinasi selalu jauh di bawah (b)/(c) saja → kerugian berasal dari komponen (a).

**Per peserta (AUC dalam-peserta, 8–10 peserta terdefinisi):**
- (b): 0 naik / 0 turun di semua n (sesuai teori). (c): 0 naik, 1 turun.
- (a) dan kombinasi: 1–4 naik, 2–5 turun, sisanya sama. Tidak ada pola konsisten.
- Normalisasi (a) menaikkan probabilitas episode non-overload (rata-rata +0,02 s.d. +0,14) lebih banyak daripada overload (−0,11 s.d. +0,11) → pemisahan memburuk.

**Urutan soal (deskriptif):**
- Soal pertama easy pada 15/17 peserta; dua sisanya (P10, P13: M-H) hanya punya 2 soal.
- Overload di soal pertama hanya 2 peserta (P13, P17); di 3 soal pertama hanya 4 peserta (P02, P09, P13, P17).
- 5 peserta tidak pernah overload. Posisi overload pertama (12 peserta) median soal ke-6 (rentang 1–13).
- Tingkat overload per posisi: 0,12 (soal 1–2) → 0,15–0,20 (soal 3–5) → 0,30–0,50 (soal 8–9).

**Verdict:** kombinasi (d) **tidak** memperbaiki model umum; pada k ≥ 3 justru menurunkan AUC secara signifikan. Ini menutup rangkaian ronde 1–4: tidak ada skema adaptasi pengguna baru yang mengalahkan model dasar pada data V4. Penyebab yang didukung data: (1) AUC model umum sebagian besar berasal dari perbedaan antarpeserta, yang dihapus normalisasi personal; (2) data adaptasi awal hampir selalu soal easy/non-overload, sehingga kalibrasi dan fine-tune berlabel tidak punya contoh overload milik orang itu.
