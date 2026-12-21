"""Tahap 2 (adaptasi pengguna baru) · komponen bersama untuk semua skema adaptasi.

Memakai kode model dasar Tahap 1 (`model_dasar_common` + `model_dasar_engine`) tanpa mengubah logikanya.
Di notebook, isi file ini disalin otomatis oleh `tools/build_notebooks.py`.
"""

if "model_dasar_engine_loaded" not in globals():
    from model_dasar_common import *  # noqa: F401,F403
    from model_dasar_engine import *  # noqa: F401,F403

adaptasi_common_loaded = True

# Model dasar A-ens = rata-rata 16 konfigurasi di bawah ini (sama persis dengan Tahap 1).
POOL_MODEL_DASAR = dict(features=("core9", "core9_head4_base"), norms=("hybrid",), targets=("bin", "rating"),
                        aux=(False, True), C=(0.1, 0.5), agg=("top50",))
EXP00_PREFIX = "nested_round3"
MIN_ADAPT_WINDOWS = 3  # minimal jumlah window agar statistik personal boleh dipakai
SHIFT_FEATURES = HISTORY_FEATURES  # core9 + head4: fitur yang punya padanan median riwayat


def participant_codes(meta):
    """Kode anonim P01..P17 (urut participant_id). Dipakai di tabel/gambar laporan."""
    return {p: f"P{i + 1:02d}" for i, p in enumerate(sorted(meta.participant_id.unique()))}


def load_v2_bank(dataset_root):
    """Window v2 15 s berkualitas good/acceptable + awal sesi pertama tiap peserta (semua kualitas)."""
    v2_all = Path(dataset_root) / "v2_session_phase/window_15s_step_5s/all_data.csv"
    cols = ["participant_id", "session_id", "window_start", "window_end", "quality_tier"] + SHIFT_FEATURES
    raw = pd.read_csv(v2_all, usecols=cols)
    for f in ("window_start", "window_end"):
        raw[f] = pd.to_datetime(raw[f], utc=True, format="mixed")
    first_start = raw.groupby("participant_id").window_start.min()
    bank = raw[raw.quality_tier.isin(["good", "acceptable"])
               & np.isfinite(raw[SHIFT_FEATURES]).all(axis=1)].reset_index(drop=True)
    return bank, first_start


def episode_start_minutes(meta, first_start):
    """Menit sejak awal sesi pertama peserta sampai episode dimulai."""
    start = pd.to_datetime(meta.start_ms.astype(float), unit="ms", utc=True)
    return (start - meta.participant_id.map(first_start)).dt.total_seconds() / 60.0


def personal_k_stats(bank, first_start, k_minutes, people):
    """Median & IQR personal dari window yang BERAKHIR ≤ k menit sejak awal sesi pertama (tanpa label).

    Peserta dengan < MIN_ADAPT_WINDOWS window memakai fallback: median statistik peserta lain
    (hanya data adaptasi mereka, tanpa label). Mengembalikan (med, iqr, info).
    """
    # 1) Ambil window yang sudah selesai dalam k menit pertama tiap peserta.
    limit = bank.participant_id.map(first_start) + pd.Timedelta(minutes=k_minutes)
    early = bank[bank.window_end <= limit]
    med, iqr, n = {}, {}, {}
    # 2) Peserta dengan window cukup: hitung median & IQR miliknya sendiri.
    for p in people:
        vals = early.loc[early.participant_id.eq(p), SHIFT_FEATURES].to_numpy(float)
        n[p] = len(vals)
        if len(vals) >= MIN_ADAPT_WINDOWS:
            m, q = robust_stats(vals)
            med[p], iqr[p] = m, q
    ok = sorted(med)
    # 3) Window kurang: pakai median statistik peserta lain (fallback).
    for p in people:
        if p not in med:
            others = [q for q in ok if q != p]
            med[p] = np.median([med[q] for q in others], axis=0)
            iqr[p] = np.median([iqr[q] for q in others], axis=0)
    med = pd.DataFrame(med, index=SHIFT_FEATURES).T
    iqr = pd.DataFrame(iqr, index=SHIFT_FEATURES).T
    info = pd.DataFrame({"adapt_windows": pd.Series(n), "fallback": pd.Series({p: p not in ok for p in people})})
    return med, iqr, info


def apply_personal(df, refs, aux, meta, med, iqr, scale=False):
    """Geser (dan opsional skala) fitur setiap peserta dengan statistik personal k menit.

    - df (window V4) dan aux (window v2 aktif untuk prior) digeser per participant_id.
    - refs (median riwayat per episode) digeser dengan statistik peserta pemilik episode,
      sehingga blok hybrid model dasar (x − riwayat) tidak berubah bila scale=False.
    Statistik global (median/IQR) tetap dihitung oleh `global_robust` model dasar dari peserta fitting.
    """
    def _shift(frame, pid):
        out = frame.copy()
        m = med.loc[pid, SHIFT_FEATURES].to_numpy(float)
        out[SHIFT_FEATURES] = out[SHIFT_FEATURES].to_numpy(float) - m  # x − median personal
        if scale:
            out[SHIFT_FEATURES] = out[SHIFT_FEATURES].to_numpy(float) / iqr.loc[pid, SHIFT_FEATURES].to_numpy(float)
        return out

    df2 = _shift(df, df.participant_id)
    aux2 = _shift(aux, aux.participant_id)
    ref_pid = meta.loc[refs.index, "participant_id"]
    refs2 = _shift(refs, ref_pid)
    return df2, refs2, aux2


def youden(pred):
    """Ambil baris prediksi dengan ambang utama (Youden)."""
    return pred[pred.policy.eq(PRIMARY_POLICY)].copy()


def summarize_subset(pred, ids, label, n_boot=2000, **extra):
    """Metrik (AUC, balanced accuracy, CI bootstrap) pada episode uji `ids` saja."""
    g = pred[pred.episode_id.isin(ids)]
    s = summarize_predictions(g, None, n_boot=n_boot).iloc[0].to_dict()
    s.update(model=label, **extra)
    return s


def paired_subset(new, ref, ids, label, n_boot=2000, **extra):
    """Selisih berpasangan (adaptasi − model dasar) pada episode uji yang sama."""
    d = paired_delta(new[new.episode_id.isin(ids)], ref[ref.episode_id.isin(ids)], n_boot=n_boot)
    d.update(comparison=label, **extra)
    return d


def per_participant(base, new, ids, codes, **extra):
    """Perubahan per peserta pada episode uji: rata-rata probabilitas per kelas dan AUC (bila terdefinisi)."""
    m = base[base.episode_id.isin(ids)][["episode_id", "participant_id", "y", "prob", "predicted"]].merge(
        new[["episode_id", "prob", "predicted"]], on="episode_id", suffixes=("_base", "_new"), validate="1:1")
    rows = []
    for p, h in m.groupby("participant_id"):
        rows.append(dict(participant_id=p, code=codes[p], test_episodes=len(h), test_overload=int(h.y.sum()),
                         auc_base=safe_auc(h.y, h.prob_base), auc_new=safe_auc(h.y, h.prob_new),
                         prob_nonoverload_base=h.prob_base[h.y == 0].mean(),
                         prob_nonoverload_new=h.prob_new[h.y == 0].mean(),
                         prob_overload_base=h.prob_base[h.y == 1].mean(),
                         prob_overload_new=h.prob_new[h.y == 1].mean(),
                         correct_base=int((h.predicted_base == h.y).sum()),
                         correct_new=int((h.predicted_new == h.y).sum()), **extra))
    return pd.DataFrame(rows)
