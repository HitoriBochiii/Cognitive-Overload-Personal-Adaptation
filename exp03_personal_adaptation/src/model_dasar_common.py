"""Tahap 1 (model dasar) · komponen bersama: data V4/V2, label, transformasi, model, CV, metrik.

Sebagian fungsi berasal dari model referensi tahap awal agar hasilnya dapat direproduksi persis.
Di notebook, isi file ini disalin otomatis oleh `tools/build_notebooks.py`; dapat juga diimpor sebagai modul.
"""

import hashlib
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.special import expit, logit
from scipy.stats import chi2, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

model_dasar_common_loaded = True
SEED = 42

# --- Fitur sensor ---
HRV2 = ["rmssd_ms", "sdnn_ms"]
EYE7 = ["blink_rate_per_minute", "ear_left_mean", "ear_left_std", "ear_right_mean", "ear_right_std",
        "iris_size_estimate_mean", "iris_size_estimate_std"]
CORE9 = HRV2 + EYE7
HEAD4 = ["head_pitch_mean", "head_pitch_std", "head_yaw_mean", "head_yaw_std"]
BASE1 = ["rmssd_baseline_ratio"]
FEATURE_SETS = {
    "core9": CORE9,
    "core9_head4": CORE9 + HEAD4,
    "core9_head4_base": CORE9 + HEAD4 + BASE1,
}
HISTORY_FEATURES = CORE9 + HEAD4  # fitur yang punya median riwayat kausal
ELAPSED = "log_elapsed_active_s"

# Sidik (hash) data V2 untuk memastikan data yang dipakai tidak berubah.
V2_ALL_LF_HASH = "acbef9a60f4114de460ee3c57ca94ff5cae0d48b67229d8b14283d173fef1355"

THRESHOLD_GRID = tuple(np.round(np.linspace(0.20, 0.80, 25), 3))
POLICIES = ("fixed_050", "youden", "recall75_min_fa", "fa_cap25_max_rec")
PRIMARY_POLICY = "youden"

# Kebijakan label model dasar: overload = rating kesulitan ≥ 7
V4_LABEL_POLICY = "v4_overload_rating_ge7_v1"
V3_LABEL_POLICY = "v3_high_vs_rest_foldwise_v1"


# --- Utilitas ---
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lf_hash(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=str),
                          encoding="utf-8")


def new_run_dir(output_root, prefix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(output_root) / f"{prefix}_{stamp}_{uuid4().hex[:8]}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def environment_info():
    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__}


def zip_run(out):
    return Path(shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name))


def find_project_root(start=None):
    cwd = Path(start or Path.cwd()).resolve()
    for p in [cwd, *cwd.parents]:
        if (p / "analysis_sessions/dataset_fusion/output").exists():
            return p
    raise FileNotFoundError("Root proyek tidak ditemukan.")


def latest_run(directory, prefix):
    runs = sorted(p for p in Path(directory).glob(prefix + "_*") if p.is_dir())
    if not runs:
        raise FileNotFoundError(f"Belum ada run {prefix} di {directory}")
    return runs[-1]


# --- Data V4 ---
def elapsed_at(intervals, t_ms):
    """Waktu aktif episode (detik) yang sudah berjalan sampai t_ms."""
    total = 0.0
    for start, end in intervals:
        if t_ms <= start:
            break
        total += min(end, t_ms) - start
    return total / 1000.0


def load_v4(dataset_root, rating_threshold=7):
    """Window V4 good_acceptable 15 s + metadata episode. Urutan baris mengikuti referensi tahap awal."""
    root = Path(dataset_root)
    v4 = root / "v4_self_reported_rating"
    hashes = {}
    for rel in ("window_15s_step_5s/good_acceptable.csv", "window_15s_step_5s/window_assignments.csv",
                "episode_ratings.csv"):
        hashes[f"v4/{rel}"] = sha256(v4 / rel)
    v2_all = root / "v2_session_phase/window_15s_step_5s/all_data.csv"
    if lf_hash(v2_all) != V2_ALL_LF_HASH:
        raise ValueError("Snapshot v2 all_data 15 s berbeda dari data referensi.")
    hashes["v2/window_15s_step_5s/all_data.csv"] = sha256(v2_all)

    df = pd.read_csv(v4 / "window_15s_step_5s/good_acceptable.csv")
    wa = pd.read_csv(v4 / "window_15s_step_5s/window_assignments.csv")
    ep = pd.read_csv(v4 / "episode_ratings.csv")
    df = df.merge(wa[["window_id", "episode_id", "difficulty_rating"]].rename(columns={"difficulty_rating": "wa"}),
                  on="window_id", how="left", validate="1:1")
    if not (df.difficulty_rating == df.wa).all():
        raise ValueError("difficulty_rating berbeda antara CSV dan window_assignments.")
    df = df.drop(columns="wa")
    df["window_start_dt"] = pd.to_datetime(df.window_start, utc=True, format="mixed")
    df["window_end_dt"] = pd.to_datetime(df.window_end, utc=True, format="mixed")
    df = df.sort_values(["session_id", "window_start_dt", "window_id"]).reset_index(drop=True)
    df["y"] = (df.difficulty_rating >= rating_threshold).astype(int)

    ep = ep.set_index("episode_id")
    intervals = ep.intervals.map(json.loads)
    end_ms = (df.window_end_dt - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(milliseconds=1)
    df["elapsed_active_s"] = [elapsed_at(intervals[e], t) for e, t in zip(df.episode_id, end_ms)]
    if (df.elapsed_active_s <= 0).any():
        raise ValueError("Window tanpa waktu aktif.")
    df[ELAPSED] = np.log(df.elapsed_active_s)

    session_start = ep.groupby("session_id").start_ms.min()
    meta = df.groupby("episode_id").agg(participant_id=("participant_id", "first"),
                                        session_id=("session_id", "first"),
                                        difficulty_rating=("difficulty_rating", "first"), y=("y", "first"),
                                        n_windows=("window_id", "count"))
    meta = meta.join(ep[["start_ms", "active_seconds", "puzzle_set", "timeout_submissions", "manual_errors"]])
    meta["minutes_into_session"] = (meta.start_ms - meta.session_id.map(session_start)) / 60000.0
    meta["difficulty_code"] = meta.puzzle_set.str.extract(r"^(easy|demo|medium|hard)")[0].map(
        {"easy": 0, "demo": 0, "medium": 1, "hard": 2})
    meta["label_policy"] = V4_LABEL_POLICY if rating_threshold == 7 else f"v4_overload_rating_ge{rating_threshold}_v1"
    return df, meta, hashes


def history_reference(dataset_root, df, meta):
    """Median riwayat kausal per episode (dipakai normalisasi hybrid).

    Maksimal 12 window disjoint all_data v2 (kualitas good/acceptable) yang berakhir sebelum episode dimulai,
    minimal 3. Hanya memakai waktu sebelum episode, sehingga tersedia real-time.
    """
    v2_all = Path(dataset_root) / "v2_session_phase/window_15s_step_5s/all_data.csv"
    keys, times = ["participant_id", "session_id"], ["window_start", "window_end"]
    bank = pd.read_csv(v2_all, usecols=keys + times + ["quality_tier"] + HISTORY_FEATURES)
    bank = bank[bank.quality_tier.isin(["good", "acceptable"]) & np.isfinite(bank[HISTORY_FEATURES]).all(axis=1)].copy()
    for f in times:
        bank[f] = pd.to_datetime(bank[f], utc=True, format="mixed")
    streams = dict(tuple(bank.sort_values("window_end", ascending=False).groupby(keys)))
    refs, counts = {}, {}
    for eid, row in meta.iterrows():
        stream = streams.get((row.participant_id, row.session_id))
        start = pd.to_datetime(float(row.start_ms), unit="ms", utc=True)
        chosen, limit = [], start
        if stream is not None:
            for idx, left, right in stream[["window_start", "window_end"]].itertuples():
                if right <= limit:
                    chosen.append(idx)
                    limit = left
                    if len(chosen) == 12:
                        break
        counts[eid] = len(chosen)
        refs[eid] = (stream.loc[chosen, HISTORY_FEATURES].median() if len(chosen) >= 3
                     else pd.Series(np.nan, index=HISTORY_FEATURES))
    ref = pd.DataFrame(refs).T.reindex(meta.index)
    return ref, pd.Series(counts).reindex(meta.index)


def load_v2_aux_pool(dataset_root):
    """Window v2 active_task (good/acceptable) dengan kode kesulitan protokol 0/1/2 untuk prior auxiliary."""
    v2_all = Path(dataset_root) / "v2_session_phase/window_15s_step_5s/all_data.csv"
    cols = ["window_id", "participant_id", "study_phase", "cognitive_load_label", "quality_tier"] + \
        CORE9 + HEAD4 + BASE1
    v2 = pd.read_csv(v2_all, usecols=cols)
    v2 = v2[v2.study_phase.eq("active_task") & v2.quality_tier.isin(["good", "acceptable"])
            & np.isfinite(v2[CORE9]).all(axis=1)].copy()
    v2["difficulty_code"] = v2.cognitive_load_label.map({"Low": 0, "Medium": 1, "High": 2})
    return v2.reset_index(drop=True)


# --- Transformasi & bobot ---
def robust_stats(values):
    med = np.nanmedian(values, axis=0)
    filled = np.where(np.isfinite(values), values, med)
    q75, q25 = np.percentile(filled, [75, 25], axis=0)
    iqr = np.where((q75 - q25) > 1e-9, q75 - q25, 1.0)
    return med, iqr


def robust_apply(values, med, iqr):
    values = np.where(np.isfinite(values), values, med)
    return np.clip((values - med) / iqr, -10.0, 10.0)


def global_robust(fit_vals, eval_vals):
    """Normalisasi robust global: (x − median) / IQR, statistik dari data fitting saja."""
    med, iqr = robust_stats(fit_vals)
    return robust_apply(fit_vals, med, iqr), robust_apply(eval_vals, med, iqr)


def episode_balanced_window_weights(sub_df, y_bin, clip_max=5.0):
    """Bobot window: setiap episode setara di dalam kelas, dan kedua kelas setara total."""
    n = len(y_bin)
    w = np.ones(n, dtype=float)
    for cls in (0, 1):
        mask = y_bin == cls
        if not mask.any():
            continue
        g = sub_df.loc[mask]
        n_ep = g["episode_id"].nunique()
        ep_sz = g.groupby("episode_id")["window_id"].transform("count").to_numpy(dtype=float)
        wc = (n / (2.0 * n_ep)) / ep_sz
        if clip_max is not None:
            wc = np.minimum(wc, clip_max)
        wc = wc * ((n / 2.0) / wc.sum())
        w[mask] = wc
    return w


# --- Metrik ---
def safe_auc(y, s):
    y = np.asarray(y)
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def confusion(y, pred):
    y, pred = np.asarray(y, int), np.asarray(pred, int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def balanced_accuracy(y, pred):
    tp, fp, fn, tn = confusion(y, pred)
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return 0.5 * (rec + spec)


def within_person(y, score, pid):
    frame = pd.DataFrame({"y": np.asarray(y), "s": np.asarray(score), "p": np.asarray(pid)})
    aucs, conc, pairs = [], 0.0, 0
    for _, h in frame.groupby("p"):
        if h.y.nunique() == 2:
            aucs.append(roc_auc_score(h.y, h.s))
            pos, neg = h.s[h.y == 1].to_numpy(), h.s[h.y == 0].to_numpy()
            conc += (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
            pairs += len(pos) * len(neg)
    return (float(np.mean(aucs)) if aucs else np.nan, len(aucs),
            float(conc / pairs) if pairs else np.nan, int(pairs))


def recall_at_fa(y, score, fa_cap=0.25):
    """Recall tertinggi dengan alarm palsu ≤ fa_cap (operating point pada kurva ROC)."""
    y, score = np.asarray(y, int), np.asarray(score, float)
    best = 0.0
    for thr in np.unique(score):
        pred = (score >= thr).astype(int)
        tp, fp, fn, tn = confusion(y, pred)
        if fp / max(fp + tn, 1) <= fa_cap:
            best = max(best, tp / max(tp + fn, 1))
    return best


def episode_metrics(y, score, pred, pid):
    y, score, pred = np.asarray(y, int), np.asarray(score, float), np.asarray(pred, int)
    tp, fp, fn, tn = confusion(y, pred)
    w_auc, w_n, w_pair, n_pairs = within_person(y, score, pid)
    return dict(episodes=len(y), participants=int(pd.Series(pid).nunique()), positives=int(y.sum()),
                majority_accuracy=float(1 - y.mean()), auc=safe_auc(y, score),
                pr_auc=float(average_precision_score(y, score)), balanced_accuracy=balanced_accuracy(y, pred),
                accuracy=float((y == pred).mean()), recall=tp / max(tp + fn, 1),
                false_alarm_rate=fp / max(fp + tn, 1), precision=tp / max(tp + fp, 1),
                recall_at_fa25=recall_at_fa(y, score, 0.25), within_person_auc=w_auc,
                within_person_people=w_n, within_person_pair_concordance=w_pair, within_person_pairs=n_pairs,
                tp=tp, fp=fp, fn=fn, tn=tn)


def cluster_bootstrap(frame, stat_fn, n_boot=2000, seed=SEED):
    """Bootstrap per peserta. `frame` minimal punya kolom participant_id."""
    rng = np.random.default_rng(seed)
    groups = {p: g for p, g in frame.groupby("participant_id")}
    ids = np.array(sorted(groups))
    vals = []
    for _ in range(n_boot):
        sample = pd.concat([groups[i] for i in rng.choice(ids, len(ids))], ignore_index=True)
        v = stat_fn(sample)
        if v is not None and np.isfinite(v):
            vals.append(v)
    vals = np.asarray(vals)
    return dict(lo=float(np.percentile(vals, 2.5)), hi=float(np.percentile(vals, 97.5)),
                p_le_0=float((vals <= 0).mean()), n=len(vals))


def logit_loglik(X, y):
    """Log-likelihood logistik tanpa regularisasi (untuk uji likelihood-ratio)."""
    model = LogisticRegression(C=1e6, max_iter=10000).fit(X, y)
    p = np.clip(model.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), p


def lr_test(base, extra, y):
    y = np.asarray(y, int)
    ll0, p0 = logit_loglik(base, y)
    ll1, p1 = logit_loglik(np.column_stack([base, extra]), y)
    stat = max(0.0, 2 * (ll1 - ll0))
    return dict(chi2=stat, p=float(chi2.sf(stat, 1)), auc_base=safe_auc(y, p0), auc_with_sensor=safe_auc(y, p1))


# --- Ambang keputusan ---
def choose_thresholds(y_true, probs):
    """Pilih ambang dari data inner; kebijakan utama = Youden (balanced accuracy tertinggi)."""
    y_b, p_a = np.asarray(y_true, int), np.asarray(probs, float)
    chosen = {"fixed_050": 0.50}
    best_y, rec75, fa25 = None, [], []
    for thr in THRESHOLD_GRID:
        tp, fp, fn, tn = confusion(y_b, (p_a >= thr).astype(int))
        rec = tp / (tp + fn) if tp + fn else 0.0
        far = fp / (tn + fp) if tn + fp else 0.0
        bal = 0.5 * (rec + 1 - far)
        cand = (-bal, fp, abs(thr - 0.50), thr)
        if best_y is None or cand < best_y:
            best_y = cand
        if rec >= 0.75:
            rec75.append((fp, -tp, -thr, thr))
        if far <= 0.25:
            fa25.append((-tp, -bal, abs(thr - 0.50), thr))
    chosen["youden"] = float(best_y[3])
    chosen["recall75_min_fa"] = float(min(rec75)[3]) if rec75 else chosen["youden"]
    chosen["fa_cap25_max_rec"] = float(min(fa25)[3]) if fa25 else 0.65
    return chosen


class PlattBalanced:
    """Kalibrasi skor → probabilitas dengan bobot kelas seimbang (0,5 = batas seimbang)."""

    def fit(self, score, y):
        self.model = LogisticRegression(C=1e4, class_weight="balanced", max_iter=10000).fit(
            np.asarray(score, float).reshape(-1, 1), np.asarray(y, int))
        return self

    def transform(self, score):
        return self.model.predict_proba(np.asarray(score, float).reshape(-1, 1))[:, 1]


def aggregate(window_scores, episode_ids, how):
    s = pd.Series(np.asarray(window_scores, float), index=pd.Index(episode_ids, name="episode_id"))
    if how == "mean":
        return s.groupby(level=0).mean()
    if how == "median":
        return s.groupby(level=0).median()
    if how == "top50":
        return s.groupby(level=0).apply(lambda v: np.sort(v.to_numpy())[len(v) // 2:].mean())
    raise ValueError(how)
