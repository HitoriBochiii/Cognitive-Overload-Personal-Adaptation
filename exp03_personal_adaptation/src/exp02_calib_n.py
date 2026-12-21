"""Tahap 2 · Exp02 · Skema (b): kalibrasi intercept personal dari n soal awal (berlabel).

Desain: skripsi/Alif/DESAIN_SIMULASI.md v1 §3–§4(b). Rincian berikut ditetapkan SEBELUM run (ronde 2):
- n ∈ {0, 1, 2, 3}: n episode V4 pertama peserta (urut start_ms) = data kalibrasi berlabel; data uji = episode
  ke-(n+1) dst. Data kalibrasi tidak pernah dinilai; baseline exp00 dinilai pada episode uji yang sama.
- Pergeseran: logit p' = logit p + δ. δ_orang = argmin Σ_kalibrasi logloss(y, σ(logit p + δ)) + δ²/(2τ²)
  (tanpa bobot kelas; satu kelas saja tetap terdefinisi karena penalti).
- τ ∈ {0,25; 0,5; 1; 2} dipilih per outer fold dan per n dengan simulasi yang sama pada peserta inner:
  skor inner-OOF ensemble (model tanpa peserta inner tsb.), kalibrasi Platt fold, n soal pertama tiap peserta inner
  → δ, lalu kriteria = log-loss berbobot kelas seimbang pada episode uji inner gabungan. Seri → τ lebih kecil.
- Ambang (varian utama `recal`): `choose_thresholds` pada probabilitas inner yang sudah dikalibrasi (episode uji
  inner, τ terpilih). Varian `fixed_thr`: ambang baseline fold dipertahankan.
- Varian "ambang personal" (geser ambang Youden sebesar −δ di ruang logit) setara dengan `fixed_thr` untuk
  prediksi biner dan tidak mengubah probabilitas, sehingga AUC-nya = baseline. Tidak dihitung terpisah.
- Pergeseran intercept per orang monoton di dalam orang → AUC dalam-peserta TIDAK berubah (cek otomatis).
- Diterapkan pada A-ens (utama) dan B3 (pelengkap; probabilitas inner B3 = stacker fold pada skor inner).
- Model dasar dijalankan ulang (nested LOPO Tahap 1 tanpa perubahan); prediksi outer wajib identik dengan exp00.
"""

if "adaptasi_common_loaded" not in globals():
    from adaptasi_common import *  # noqa: F401,F403

from scipy.optimize import minimize_scalar

ROUND = "round2"
N_GRID = (0, 1, 2, 3)              # jumlah soal awal berlabel; n = 0 berarti tanpa adaptasi
TAU_GRID = (0.25, 0.5, 1.0, 2.0)   # τ kecil = geseran δ ditahan lebih kuat
VARIANTS = ("recal", "fixed_thr")
PRIMARY_VARIANT = "recal"
EPS = 1e-6


def _logit(p):
    return logit(np.clip(np.asarray(p, float), EPS, 1 - EPS))


def fit_delta(z, y, tau):
    """δ MAP: log-loss pada episode kalibrasi + penalti δ²/(2τ²). z = logit probabilitas model umum."""
    z, y = np.asarray(z, float), np.asarray(y, float)
    if len(z) == 0:
        return 0.0

    def obj(d):
        q = np.clip(expit(z + d), EPS, 1 - EPS)
        return -(y * np.log(q) + (1 - y) * np.log(1 - q)).sum() + d * d / (2 * tau * tau)

    return float(minimize_scalar(obj, bounds=(-10 * tau, 10 * tau), method="bounded",
                                 options=dict(xatol=1e-8)).x)


def balanced_logloss(y, p):
    """Log-loss dengan bobot kelas seimbang (kriteria pemilihan τ)."""
    y, p = np.asarray(y, int), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    parts = [ll[y == c].mean() for c in (0, 1) if (y == c).any()]
    return float(np.mean(parts))


def order_rank(meta):
    """Urutan episode per peserta (0-based, urut start_ms)."""
    return meta.groupby("participant_id").start_ms.rank(method="first").astype(int) - 1


def simulate(z, y, pid, rank, n, tau):
    """Kalibrasi tiap peserta dari n episode pertamanya. Mengembalikan (z' episode uji, mask uji, δ per peserta)."""
    z = pd.Series(np.asarray(z, float), index=y.index)
    calib = rank < n
    deltas = {}
    for p in pd.unique(pid):
        m = (pid == p) & calib
        deltas[p] = fit_delta(z[m], y[m], tau) if n > 0 else 0.0
    shifted = z + pid.map(deltas).astype(float)
    return shifted, ~calib, deltas


def adapt_fold(z_in, y_in, pid_in, rank_in, z_out, y_out, pid_out, rank_out, n):
    """Pilih τ di inner (simulasi sama), lalu kalibrasi peserta outer. Mengembalikan dict hasil fold."""
    if n == 0:
        return dict(tau=np.nan, delta=0.0, z_out=z_out, test_out=np.ones(len(z_out), bool), inner_loss={},
                    thr_y=y_in, thr_p=expit(z_in))
    # 1) Coba setiap τ pada peserta inner, pilih yang log-loss-nya terkecil.
    losses, cache = {}, {}
    for tau in TAU_GRID:
        zs, test, _ = simulate(z_in, y_in, pid_in, rank_in, n, tau)
        losses[tau] = balanced_logloss(y_in[test], expit(zs[test]))
        cache[tau] = (zs, test)
    tau = min(TAU_GRID, key=lambda t: (losses[t], t))
    zs, test = cache[tau]
    # 2) Pakai τ terpilih untuk mengkalibrasi peserta uji (outer).
    zo, test_out, d = simulate(z_out, y_out, pid_out, rank_out, n, tau)
    return dict(tau=tau, delta=float(next(iter(d.values()))), z_out=zo.to_numpy(), test_out=test_out.to_numpy(),
                inner_loss=losses, thr_y=y_in[test], thr_p=expit(zs[test]))


def b3_fold_probs(info_e, c_info):
    """Ulang stack_nested model dasar untuk satu fold, sekaligus mengembalikan probabilitas inner (in-sample stacker)."""
    idx = info_e["inner"].index.intersection(c_info["inner"].index)
    y_in = info_e["inner_y"].reindex(idx).astype(int)
    X_in = np.column_stack([info_e["inner"].reindex(idx), c_info["inner"].reindex(idx)])
    mu, sd = X_in.mean(axis=0), X_in.std(axis=0) + 1e-12
    model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit((X_in - mu) / sd, y_in)
    p_in = pd.Series(model.predict_proba((X_in - mu) / sd)[:, 1], index=idx)
    out_idx = info_e["outer"].index
    X_out = np.column_stack([info_e["outer"].reindex(out_idx), c_info["outer"].reindex(out_idx)])
    p_out = pd.Series(model.predict_proba((X_out - mu) / sd)[:, 1], index=out_idx)
    return y_in, p_in, p_out


def fold_inputs(res, ctx_res):
    """Probabilitas inner & outer per fold untuk A-ens (Platt fold) dan B3 (stacker fold)."""
    folds = {}
    for p, info in res["ensemble_inner"].items():
        cal = PlattBalanced().fit(info["inner"], info["inner_y"])
        a = dict(y_in=info["inner_y"].astype(int), p_in=pd.Series(cal.transform(info["inner"]), info["inner"].index),
                 p_out=pd.Series(cal.transform(info["outer"]), info["outer"].index))
        y3, p3_in, p3_out = b3_fold_probs(info, ctx_res["selected_inner"][p])
        folds[p] = {"A_ens": a, "B3": dict(y_in=y3, p_in=p3_in, p_out=p3_out)}
    return folds


def frame(meta, ids, prob, thresholds, label):
    held = meta.loc[ids]
    return pd.concat([pd.DataFrame({"episode_id": ids, "participant_id": held.participant_id.values,
                                    "y": held.y.values.astype(int), "config": label, "prob": prob, "policy": pol,
                                    "threshold": thr, "predicted": (np.asarray(prob) >= thr).astype(int)})
                      for pol, thr in thresholds.items()], ignore_index=True)


def plot_n_curves(summary, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    styles = {"A-ens baseline": ("#7f7f7f", "--", "o"), "A-ens (b) recal": ("#1f77b4", "-", "o"),
              "A-ens (b) fixed_thr": ("#9ecae1", ":", "s"), "B3 baseline": ("#ff7f0e", "--", "^"),
              "B3 (b) recal": ("#d62728", "-", "^")}
    for name, (c, ls, mk) in styles.items():
        g = summary[summary.model.eq(name)].sort_values("n")
        if g.empty:
            continue
        axes[0].errorbar(g.n, g.auc, yerr=[g.auc - g.auc_ci_lo, g.auc_ci_hi - g.auc], color=c, ls=ls, marker=mk,
                         capsize=3, lw=1.6, label=name)
        axes[1].plot(g.n, g.balanced_accuracy, color=c, ls=ls, marker=mk, lw=1.6, label=name)
        axes[2].plot(g.n, g.brier, color=c, ls=ls, marker=mk, lw=1.6, label=name)
    for ax, t in zip(axes, ("AUC episode (CI 95% bootstrap per peserta)", "Balanced accuracy (ambang Youden)",
                            "Brier score (lebih kecil lebih baik)")):
        ax.set(xlabel="n soal kalibrasi berlabel", title=t, xticks=list(N_GRID))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def run(dataset_root, output_root, exp00_dir, reference_dir, n_jobs=-1, n_boot=2000):
    df, meta, hashes = load_v4(dataset_root)
    refs, n_hist = history_reference(dataset_root, df, meta)
    aux = load_v2_aux_pool(dataset_root)
    extra = sorted(set(aux.participant_id) - set(meta.participant_id))
    configs = all_configs(POOL_MODEL_DASAR)
    codes = participant_codes(meta)
    rank = order_rank(meta)
    pid_all = meta.participant_id
    out = new_run_dir(output_root, f"calibn_{ROUND}")
    print(f"{len(configs)} konfigurasi · {meta.participant_id.nunique()} peserta · {len(meta)} episode · output {out.name}")

    # Latih ulang model dasar, lalu pastikan hasilnya identik dengan exp00.
    base = {"A_ens": youden(pd.read_csv(Path(exp00_dir) / "trackA_ens_outer_predictions.csv")),
            "B3": youden(pd.read_csv(Path(exp00_dir) / "trackB3_outer_predictions.csv"))}
    base_thr = {t: b.set_index("fold").threshold.groupby(level=0).first() for t, b in base.items()}
    t0 = datetime.now()
    ctx_res = context_nested(df, meta, n_jobs=n_jobs)
    res = nested_lopo(df, meta, refs, aux, extra, configs, track="A", n_jobs=n_jobs)
    ensemble_nested(res, meta, label="A_ens")
    print(f"nested LOPO: {(datetime.now() - t0).total_seconds():.0f} s")
    folds = fold_inputs(res, ctx_res)

    checks = {}
    for t in ("A_ens", "B3"):
        p_out = pd.concat([f[t]["p_out"] for f in folds.values()])
        checks[f"n0_max_abs_diff_{t}"] = float((p_out - base[t].set_index("episode_id").prob).abs().max())
    print("Cek model dasar vs exp00:", checks)
    if max(checks.values()) > 1e-9:
        raise RuntimeError("Model dasar tidak identik dengan baseline exp00.")

    # Untuk setiap n dan setiap fold: geser intercept peserta uji dengan δ dari n soal awalnya.
    preds, deltas, taus = [], [], []
    for n in N_GRID:
        for t in ("A_ens", "B3"):
            rows = {v: [] for v in VARIANTS}
            for p, f in folds.items():
                d = f[t]
                y_in, p_in, p_out = d["y_in"], d["p_in"], d["p_out"]
                ids_in, ids_out = y_in.index, p_out.index
                r = adapt_fold(_logit(p_in.reindex(ids_in)), y_in, pid_all.loc[ids_in], rank.loc[ids_in],
                               _logit(p_out), meta.loc[ids_out, "y"].astype(int), pid_all.loc[ids_out],
                               rank.loc[ids_out], n)
                test_ids = ids_out[r["test_out"]]
                prob = expit(np.asarray(r["z_out"])[r["test_out"]])
                thr_recal = choose_thresholds(r["thr_y"], r["thr_p"])
                thr_fixed = {pol: thr for pol, thr in thr_recal.items()}
                thr_fixed[PRIMARY_POLICY] = float(base_thr[t].loc[p])
                if len(test_ids):
                    rows["recal"].append(frame(meta, test_ids, prob, thr_recal, f"{t}_calib_n{n}").assign(fold=p))
                    rows["fixed_thr"].append(frame(meta, test_ids, prob, thr_fixed, f"{t}_calib_n{n}").assign(fold=p))
                deltas.append(dict(n=n, track=t, participant_id=p, code=codes[p], tau=r["tau"], delta=r["delta"],
                                   calib_overload=int(meta.loc[ids_out[~r["test_out"]], "y"].sum()),
                                   threshold_recal=thr_recal[PRIMARY_POLICY],
                                   threshold_base=float(base_thr[t].loc[p]),
                                   **{f"inner_loss_tau_{k}": v for k, v in r["inner_loss"].items()}))
            for v in VARIANTS:
                if n == 0 and v != PRIMARY_VARIANT:
                    continue
                preds.append(pd.concat(rows[v], ignore_index=True).assign(track=t, variant=v, n=n))
    preds = pd.concat(preds, ignore_index=True)
    deltas = pd.DataFrame(deltas)
    preds.to_csv(out / "outer_predictions_all_n.csv.gz", index=False)
    deltas.to_csv(out / "delta_tau_by_fold.csv", index=False)

    # n = 0 harus identik dengan baseline (termasuk ambang).
    for t in ("A_ens", "B3"):
        g = youden(preds[(preds.n == 0) & (preds.track == t)]).set_index("episode_id")
        b = base[t].set_index("episode_id")
        checks[f"n0_pred_mismatch_{t}"] = int((g.predicted != b.predicted.reindex(g.index)).sum())
    if any(checks[f"n0_pred_mismatch_{t}"] for t in ("A_ens", "B3")):
        raise RuntimeError(f"n = 0 tidak identik dengan baseline: {checks}")

    # Evaluasi: episode uji = soal ke-(n+1) dst., sama untuk adaptasi dan model dasar.
    summary, paired, per_p, test_sets = [], [], [], []
    for n in N_GRID:
        ids = meta.index[rank >= n]
        test_sets.append(dict(n=n, episodes=len(ids), overload=int(meta.loc[ids, "y"].sum()),
                              participants=int(meta.loc[ids, "participant_id"].nunique()),
                              participants_overload_in_calib=int(meta[(rank < n) & (meta.y == 1)].participant_id.nunique())))
        for t, label in (("A_ens", "A-ens"), ("B3", "B3")):
            b = base[t]
            bs = b[b.episode_id.isin(ids)]
            summary.append(summarize_subset(b, ids, f"{label} baseline", n_boot, n=n,
                                            brier=float(((bs.prob - bs.y) ** 2).mean()),
                                            log_loss=balanced_logloss(bs.y, bs.prob)))
            if n == 0:
                continue
            for v in VARIANTS:
                if t == "B3" and v != PRIMARY_VARIANT:
                    continue
                new = youden(preds[(preds.track == t) & (preds.variant == v) & (preds.n == n)])
                ns = new[new.episode_id.isin(ids)]
                summary.append(summarize_subset(new, ids, f"{label} (b) {v}", n_boot, n=n,
                                                brier=float(((ns.prob - ns.y) ** 2).mean()),
                                                log_loss=balanced_logloss(ns.y, ns.prob)))
                paired.append(paired_subset(new, b, ids, f"{label} (b) {v} vs {label} baseline", n_boot,
                                            n=n, variant=v, track=t))
                per_p.append(per_participant(b, new, ids, codes, n=n, variant=v, track=t))
    summary = pd.DataFrame(summary)
    paired = pd.DataFrame(paired)
    per_p = pd.concat(per_p, ignore_index=True)

    # Cek teori: AUC dalam-peserta tidak berubah oleh pergeseran intercept per orang.
    wp = summary.set_index(["n", "model"]).within_person_auc
    diffs = [abs(wp.loc[(n, f"{lab} (b) recal")] - wp.loc[(n, f"{lab} baseline")])
             for n in N_GRID[1:] for lab in ("A-ens", "B3")]
    checks["max_within_person_auc_change"] = float(np.nanmax(diffs))
    print("Cek AUC dalam-peserta tak berubah:", checks["max_within_person_auc_change"])

    summary.to_csv(out / "summary_by_n.csv", index=False)
    paired.to_csv(out / "paired_vs_baseline_by_n.csv", index=False)
    per_p.to_csv(out / "per_participant_by_n.csv", index=False)
    pd.DataFrame(test_sets).to_csv(out / "test_sets_by_n.csv", index=False)
    plot_n_curves(summary, out / "fig_calibn_curves.png",
                  "Skema (b) kalibrasi intercept n soal · nested LOPO 17 peserta (episode uji = soal ke-(n+1) dst.)")

    meta.reset_index()[["episode_id", "participant_id", "difficulty_rating", "y", "label_policy"]].assign(
        order_rank=rank.values).to_csv(out / "labels_used.csv", index=False)
    save_json(out / "manifest.json", {"experiment": "tahap2/exp02_calib_n", "round": ROUND,
                                      "design": "skripsi/Alif/DESAIN_SIMULASI.md v1 §4(b)", "inputs": hashes,
                                      "label_policy": V4_LABEL_POLICY, "pool": POOL_MODEL_DASAR, "n_grid": N_GRID,
                                      "tau_grid": TAU_GRID, "variants": VARIANTS, "primary_variant": PRIMARY_VARIANT,
                                      "tau_criterion": "balanced log-loss on inner test episodes, tie -> smaller tau",
                                      "exp00_run": str(exp00_dir), "aux_extra_people": extra, "checks": checks,
                                      "environment": environment_info()})
    cols = ["n", "model", "episodes", "positives", "auc", "auc_ci_lo", "auc_ci_hi", "balanced_accuracy", "recall",
            "false_alarm_rate", "within_person_auc", "brier"]
    print(summary[cols].round(3).to_string(index=False))
    print(paired[["n", "comparison", "delta_auc", "delta_auc_lo", "delta_auc_hi", "p_delta_auc_le_0",
                  "delta_balacc", "delta_balacc_lo", "delta_balacc_hi"]].round(3).to_string(index=False))
    print(deltas.groupby(["n", "track"]).agg(tau_median=("tau", "median"), delta_mean=("delta", "mean"),
                                             delta_min=("delta", "min"), delta_max=("delta", "max")).round(3))
    return out
