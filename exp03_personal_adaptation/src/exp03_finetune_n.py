"""Tahap 2 · Exp03 · Skema (c): fine-tune ringan warm-start dari n soal awal (berlabel).

Desain: skripsi/Alif/DESAIN_SIMULASI.md v1 §3–§4(c). Rincian berikut ditetapkan SEBELUM run (ronde 3):
- n ∈ {1, 2, 3} (n = 0 = baseline): n episode V4 pertama peserta (urut start_ms) = data kalibrasi; uji = sisanya.
- Hanya anggota ensemble bertarget biner (LogReg, 8 dari 16 konfigurasi) yang disesuaikan; anggota Ridge (rating)
  tetap. Desain fitur (statistik global, blok hybrid, aux) persis model dasar dari peserta fitting.
- Fine-tune: θ = (w_umum + Δw, b_umum + Δb); minimalkan Σ_window a_i·logloss(y_i, σ(x_i·w + b)) + γ‖Δ‖²,
  a_i = 1 / jumlah window episode-nya (setiap episode kalibrasi berbobot total 1). L-BFGS dari Δ = 0.
- γ ∈ {1, 10, 100} dipilih per outer fold, per n, per track dengan simulasi yang sama pada peserta inner
  (model inner tanpa peserta tsb., fine-tune pada n soal pertamanya, dinilai pada sisa soalnya): kriteria =
  log-loss berbobot kelas seimbang pada episode uji inner gabungan; seri → γ lebih besar (lebih dekat model umum).
- Ensemble: standardisasi z-score, kalibrasi Platt, dan stacker B3 tetap dari skor inner-OOF TANPA adaptasi
  (sama seperti baseline fold); hanya skor anggota LogReg yang diganti versi fine-tune.
- Ambang: varian utama `recal` = choose_thresholds pada probabilitas inner teradaptasi (γ terpilih);
  varian `fixed_thr` = ambang baseline fold.
- Diterapkan pada A-ens (utama) dan B3 (pelengkap). Ukuran kunci RM3: AUC dalam-peserta.
"""

if "adaptasi_common_loaded" not in globals():
    from adaptasi_common import *  # noqa: F401,F403

from scipy.optimize import minimize

ROUND = "round3"
N_GRID = (1, 2, 3)               # jumlah soal awal berlabel untuk fine-tune
GAMMA_GRID = (1.0, 10.0, 100.0)  # γ besar = bobot baru tetap dekat model dasar
VARIANTS = ("recal", "fixed_thr")
PRIMARY_VARIANT = "recal"
EPS = 1e-6


def balanced_logloss(y, p):
    y, p = np.asarray(y, int), np.clip(np.asarray(p, float), EPS, 1 - EPS)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.mean([ll[y == c].mean() for c in (0, 1) if (y == c).any()]))


def order_rank(meta):
    return meta.groupby("participant_id").start_ms.rank(method="first").astype(int) - 1


def finetune(X, y, a, w0, b0, gamma):
    """Δ MAP untuk logistik warm-start dengan penalti γ‖Δ‖² (termasuk intercept)."""
    from scipy.optimize import minimize
    from scipy.special import expit  # impor lokal: aman dijalankan di worker joblib
    # t = perubahan bobot dan intercept (Δw, Δb); mulai dari 0 = model dasar.
    def f(t):
        z = X @ (w0 + t[:-1]) + b0 + t[-1]
        loss = float((a * (np.logaddexp(0.0, z) - y * z)).sum() + gamma * (t @ t))
        gz = a * (expit(z) - y)
        return loss, np.append(X.T @ gz, gz.sum()) + 2 * gamma * t
    t = minimize(f, np.zeros(len(w0) + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
    return w0 + t[:-1], b0 + t[-1], float(np.sqrt(t @ t))


def ft_fitset(df, refs, aux_pool, aux_extra_people, fit_people, held_people, configs, rank, clip_max=5.0):
    """Salinan alur score_fitset model dasar untuk konfigurasi bin, plus fine-tune pada n soal awal peserta held.

    Mengembalikan skor episode tanpa adaptasi (untuk cek identik) dan skor episode uji teradaptasi per (n, γ, key).
    """
    from scipy.special import expit  # impor lokal: aman dijalankan di worker joblib
    fit_people, held_people = frozenset(fit_people), frozenset(held_people)
    fit_df = df[df.participant_id.isin(fit_people)].reset_index(drop=True)
    held_df = df[df.participant_id.isin(held_people)].reset_index(drop=True)
    if held_df.empty or fit_df.y.nunique() < 2:
        return None
    y_fit = fit_df.y.to_numpy(int)
    w_fit = episode_balanced_window_weights(fit_df, y_fit, clip_max=clip_max)
    aux_people = (fit_people | frozenset(aux_extra_people)) - held_people
    held_rank = held_df.episode_id.map(rank).to_numpy()
    y_held = held_df.y.to_numpy(float)
    ep_size = held_df.groupby("episode_id").window_id.transform("count").to_numpy(float)
    designs, aux_cache, base, adapted, norms = {}, {}, {}, {}, []
    for cfg in configs:
        if cfg["target"] != "bin":
            continue
        dkey = (cfg["features"], cfg["norm"], cfg["aux"])
        if dkey not in designs:
            aux_block = None
            if cfg["aux"]:
                if cfg["features"] not in aux_cache:
                    aux_cache[cfg["features"]] = _aux_scores(aux_pool, aux_people, fit_df, held_df, cfg["features"])
                aux_block = aux_cache[cfg["features"]]
            designs[dkey] = _design(fit_df, held_df, cfg["features"], cfg["norm"], refs, aux_block, "A")
        X_fit, X_held = designs[dkey]
        # Latih model dasar (LogReg) tanpa peserta held, lalu fine-tune bobotnya pada n soal awal peserta held.
        model = LogisticRegression(C=cfg["C"], max_iter=5000, random_state=SEED).fit(X_fit, y_fit, sample_weight=w_fit)
        key = config_key(cfg)
        base[key] = aggregate(model.predict_proba(X_held)[:, 1], held_df.episode_id, cfg["agg"])
        w0, b0 = model.coef_[0].copy(), float(model.intercept_[0])
        for n in N_GRID:
            cal, test = held_rank < n, held_rank >= n
            if not test.any():
                continue
            for g in GAMMA_GRID:
                w, b, dn = finetune(X_held[cal], y_held[cal], 1.0 / ep_size[cal], w0, b0, g)
                adapted[(n, g, key)] = aggregate(expit(X_held[test] @ w + b), held_df.episode_id[test], cfg["agg"])
                norms.append(dict(n=n, gamma=g, config=key, delta_norm=dn))
    return dict(base=base, adapted=adapted, norms=pd.DataFrame(norms))


def ensemble_scores(info, scores_by_key, ids):
    """Skor ensemble z-score (statistik inner-OOF fold tanpa adaptasi) untuk episode ids."""
    keys = info["keys"]
    stats = {k: (info["inner_all"][k].mean(), info["inner_all"][k].std() + 1e-12) for k in keys}
    return sum((scores_by_key[k].reindex(ids) - stats[k][0]) / stats[k][1] for k in keys) / len(keys)


def frame(meta, ids, prob, thresholds, label):
    held = meta.loc[ids]
    return pd.concat([pd.DataFrame({"episode_id": ids, "participant_id": held.participant_id.values,
                                    "y": held.y.values.astype(int), "config": label, "prob": np.asarray(prob),
                                    "policy": pol, "threshold": thr,
                                    "predicted": (np.asarray(prob) >= thr).astype(int)})
                      for pol, thr in thresholds.items()], ignore_index=True)


def plot_curves(summary, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    styles = {"A-ens baseline": ("#7f7f7f", "--", "o"), "A-ens (c) recal": ("#1f77b4", "-", "o"),
              "B3 baseline": ("#ff7f0e", "--", "^"), "B3 (c) recal": ("#d62728", "-", "^")}
    for name, (c, ls, mk) in styles.items():
        g = summary[summary.model.eq(name)].sort_values("n")
        if g.empty:
            continue
        axes[0].errorbar(g.n, g.auc, yerr=[g.auc - g.auc_ci_lo, g.auc_ci_hi - g.auc], color=c, ls=ls, marker=mk,
                         capsize=3, lw=1.6, label=name)
        axes[1].plot(g.n, g.balanced_accuracy, color=c, ls=ls, marker=mk, lw=1.6, label=name)
        axes[2].plot(g.n, g.within_person_auc, color=c, ls=ls, marker=mk, lw=1.6, label=name)
    for ax, t in zip(axes, ("AUC episode (CI 95% bootstrap per peserta)", "Balanced accuracy (ambang Youden)",
                            "AUC dalam-peserta")):
        ax.set(xlabel="n soal kalibrasi berlabel", title=t, xticks=[0, *N_GRID])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def run(dataset_root, output_root, exp00_dir, reference_dir, n_jobs=-1, n_boot=2000):
    from joblib import Parallel, delayed
    df, meta, hashes = load_v4(dataset_root)
    refs, n_hist = history_reference(dataset_root, df, meta)
    aux = load_v2_aux_pool(dataset_root)
    extra = sorted(set(aux.participant_id) - set(meta.participant_id))
    configs = all_configs(POOL_MODEL_DASAR)
    codes = participant_codes(meta)
    rank = order_rank(meta)
    people = sorted(meta.participant_id.unique())
    out = new_run_dir(output_root, f"finetunen_{ROUND}")
    print(f"{len(configs)} konfigurasi · {len(people)} peserta · {len(meta)} episode · output {out.name}")

    base = {"A_ens": youden(pd.read_csv(Path(exp00_dir) / "trackA_ens_outer_predictions.csv")),
            "B3": youden(pd.read_csv(Path(exp00_dir) / "trackB3_outer_predictions.csv"))}
    base_thr = {t: b.set_index("fold").threshold.groupby(level=0).first() for t, b in base.items()}
    t0 = datetime.now()
    ctx_res = context_nested(df, meta, n_jobs=n_jobs)
    res = nested_lopo(df, meta, refs, aux, extra, configs, track="A", n_jobs=n_jobs)
    ensemble_nested(res, meta, label="A_ens")
    print(f"nested LOPO baseline: {(datetime.now() - t0).total_seconds():.0f} s")

    # Jalankan fine-tune untuk setiap pasangan (fold outer, peserta held) secara paralel.
    common = dict(df=df, refs=refs, aux_pool=aux, aux_extra_people=tuple(extra), configs=configs, rank=rank)
    jobs, index = [], []
    for p in people:
        rest = [q for q in people if q != p]
        jobs.append(dict(common, fit_people=rest, held_people=[p]))
        index.append((p, p))
        for q in rest:
            jobs.append(dict(common, fit_people=[r for r in rest if r != q], held_people=[q]))
            index.append((p, q))
    t0 = datetime.now()
    ft = dict(zip(index, Parallel(n_jobs=n_jobs)(delayed(ft_fitset)(**j) for j in jobs)))
    print(f"fine-tune fitsets: {(datetime.now() - t0).total_seconds():.0f} s")

    # Cek: skor LogReg tanpa adaptasi dari salinan alur = skor model dasar (outer & inner).
    diffs = []
    for p, info in res["selected_inner"].items():
        for (pp, q), r in ft.items():
            if pp != p or r is None:
                continue
            src = info["outer_all"] if q == p else info["inner_all"]
            for k, s in r["base"].items():
                diffs.append(float((s - src[k].reindex(s.index)).abs().max()))
    checks = dict(base_logreg_max_abs_diff=float(np.nanmax(diffs)))
    print("Cek salinan alur LogReg vs model dasar:", checks)
    if checks["base_logreg_max_abs_diff"] > 1e-9:
        raise RuntimeError("Salinan alur fine-tune tidak identik dengan model dasar.")

    # Per fold: pilih γ di peserta inner, lalu terapkan ke peserta uji (outer).
    preds, choices = [], []
    for p, info in res["selected_inner"].items():
        keys, y_in = info["keys"], info["inner_y"].astype(int)
        s_in0 = ensemble_scores(info, info["inner_all"], y_in.index)
        cal = PlattBalanced().fit(s_in0, y_in)
        c_info = ctx_res["selected_inner"][p]
        idx = s_in0.index.intersection(c_info["inner"].index)
        X3 = np.column_stack([s_in0.reindex(idx), c_info["inner"].reindex(idx)])
        mu3, sd3 = X3.mean(axis=0), X3.std(axis=0) + 1e-12
        stk = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit((X3 - mu3) / sd3, y_in.reindex(idx))
        ctx_all = pd.concat([c_info["inner"], c_info["outer"]])

        def probs(track, s):
            if track == "A_ens":
                return pd.Series(cal.transform(s), s.index)
            X = np.column_stack([s, ctx_all.reindex(s.index)])
            return pd.Series(stk.predict_proba((X - mu3) / sd3)[:, 1], s.index)

        # n = 0: harus identik dengan baseline exp00.
        s_out0 = ensemble_scores(info, info["outer_all"], info["outer"].index)
        for t in ("A_ens", "B3"):
            d0 = float((probs(t, s_out0) - base[t].set_index("episode_id").prob.reindex(s_out0.index)).abs().max())
            checks[f"n0_max_abs_diff_{t}"] = max(checks.get(f"n0_max_abs_diff_{t}", 0.0), d0)

        for n in N_GRID:
            inner_ids = y_in.index[rank.loc[y_in.index] >= n]
            out_r = ft[(p, p)]
            out_ids = info["outer"].index[rank.loc[info["outer"].index] >= n]
            for t in ("A_ens", "B3"):
                losses, cache = {}, {}
                for g in GAMMA_GRID:
                    sc_in = {k: info["inner_all"][k] for k in keys}
                    for k in keys:
                        parts = [ft[(p, q)]["adapted"][(n, g, k)] for q in people
                                 if q != p and ft[(p, q)] is not None and (n, g, k) in ft[(p, q)]["adapted"]]
                        if parts:
                            sc_in[k] = pd.concat(parts)
                    pr = probs(t, ensemble_scores(info, sc_in, inner_ids))
                    losses[g] = balanced_logloss(y_in.loc[inner_ids], pr)
                    cache[g] = pr
                g_star = min(GAMMA_GRID, key=lambda g: (losses[g], -g))
                thr_recal = choose_thresholds(y_in.loc[inner_ids], cache[g_star])
                thr_fixed = dict(thr_recal, **{PRIMARY_POLICY: float(base_thr[t].loc[p])})
                choices.append(dict(n=n, track=t, participant_id=p, code=codes[p], gamma=g_star,
                                    threshold_recal=thr_recal[PRIMARY_POLICY],
                                    threshold_base=float(base_thr[t].loc[p]),
                                    **{f"inner_loss_gamma_{g:g}": v for g, v in losses.items()}))
                if not len(out_ids):
                    continue
                sc_out = {k: out_r["adapted"].get((n, g_star, k), info["outer_all"][k]) for k in keys}
                pr_out = probs(t, ensemble_scores(info, sc_out, out_ids))
                for v, thr in (("recal", thr_recal), ("fixed_thr", thr_fixed)):
                    preds.append(frame(meta, out_ids, pr_out.values, thr, f"{t}_finetune_n{n}")
                                 .assign(fold=p, track=t, variant=v, n=n))
    print("Cek n = 0 vs exp00:", {k: v for k, v in checks.items() if k.startswith("n0")})
    if max(checks["n0_max_abs_diff_A_ens"], checks["n0_max_abs_diff_B3"]) > 1e-9:
        raise RuntimeError("Rekonstruksi baseline tidak identik dengan exp00.")
    preds = pd.concat(preds, ignore_index=True)
    choices = pd.DataFrame(choices)
    norms = pd.concat([r["norms"].assign(fold=p) for (p, q), r in ft.items() if r is not None and p == q],
                      ignore_index=True)
    preds.to_csv(out / "outer_predictions_all_n.csv.gz", index=False)
    choices.to_csv(out / "gamma_by_fold.csv", index=False)
    norms.to_csv(out / "outer_delta_norms.csv", index=False)

    summary, paired, per_p, test_sets = [], [], [], []
    for n in (0, *N_GRID):
        ids = meta.index[rank >= n]
        test_sets.append(dict(n=n, episodes=len(ids), overload=int(meta.loc[ids, "y"].sum()),
                              participants=int(meta.loc[ids, "participant_id"].nunique())))
        for t, label in (("A_ens", "A-ens"), ("B3", "B3")):
            b = base[t]
            summary.append(summarize_subset(b, ids, f"{label} baseline", n_boot, n=n))
            if n == 0:
                continue
            for v in VARIANTS:
                if t == "B3" and v != PRIMARY_VARIANT:
                    continue
                new = youden(preds[(preds.track == t) & (preds.variant == v) & (preds.n == n)])
                summary.append(summarize_subset(new, ids, f"{label} (c) {v}", n_boot, n=n))
                paired.append(paired_subset(new, b, ids, f"{label} (c) {v} vs {label} baseline", n_boot,
                                            n=n, variant=v, track=t))
                per_p.append(per_participant(b, new, ids, codes, n=n, variant=v, track=t))
    summary = pd.DataFrame(summary)
    paired = pd.DataFrame(paired)
    per_p = pd.concat(per_p, ignore_index=True)
    summary.to_csv(out / "summary_by_n.csv", index=False)
    paired.to_csv(out / "paired_vs_baseline_by_n.csv", index=False)
    per_p.to_csv(out / "per_participant_by_n.csv", index=False)
    pd.DataFrame(test_sets).to_csv(out / "test_sets_by_n.csv", index=False)
    plot_curves(summary, out / "fig_finetunen_curves.png",
                "Skema (c) fine-tune warm-start n soal · nested LOPO 17 peserta (episode uji = soal ke-(n+1) dst.)")

    meta.reset_index()[["episode_id", "participant_id", "difficulty_rating", "y", "label_policy"]].assign(
        order_rank=rank.values).to_csv(out / "labels_used.csv", index=False)
    save_json(out / "manifest.json", {"experiment": "tahap2/exp03_finetune_n", "round": ROUND,
                                      "design": "skripsi/Alif/DESAIN_SIMULASI.md v1 §4(c)", "inputs": hashes,
                                      "label_policy": V4_LABEL_POLICY, "pool": POOL_MODEL_DASAR, "n_grid": N_GRID,
                                      "gamma_grid": GAMMA_GRID, "variants": VARIANTS,
                                      "primary_variant": PRIMARY_VARIANT,
                                      "gamma_criterion": "balanced log-loss on inner test episodes, tie -> larger gamma",
                                      "exp00_run": str(exp00_dir), "aux_extra_people": extra, "checks": checks,
                                      "environment": environment_info()})
    cols = ["n", "model", "episodes", "positives", "auc", "auc_ci_lo", "auc_ci_hi", "balanced_accuracy", "recall",
            "false_alarm_rate", "within_person_auc", "within_person_people"]
    print(summary[cols].round(3).to_string(index=False))
    print(paired[["n", "comparison", "delta_auc", "delta_auc_lo", "delta_auc_hi", "p_delta_auc_le_0",
                  "delta_balacc", "delta_balacc_lo", "delta_balacc_hi"]].round(3).to_string(index=False))
    print(choices.groupby(["n", "track"]).gamma.value_counts().to_string())
    return out
