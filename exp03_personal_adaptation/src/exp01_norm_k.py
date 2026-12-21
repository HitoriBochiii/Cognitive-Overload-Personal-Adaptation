"""Tahap 2 · Exp01 · Skema (a): normalisasi personal k menit (tanpa label).

Desain: skripsi/Alif/DESAIN_SIMULASI.md v1 §3–§4(a). Ditetapkan sebelum run:
- k ∈ {0, 1, 2, 3, 5} menit sejak awal sesi pertama peserta.
- Varian utama `center`: median personal k menit menggantikan pusat global (skala tetap global model dasar).
- Varian diagnostik `center_scale`: median dan IQR personal.
- Data uji tiap k = episode yang dimulai ≥ k menit; baseline (exp00) dinilai pada episode yang sama.
- Skema (a) tidak punya hiperparameter, jadi tidak ada seleksi tambahan di inner-LOPO.
"""

if "adaptasi_common_loaded" not in globals():
    from adaptasi_common import *  # noqa: F401,F403

ROUND = "round1"
K_GRID = (0, 1, 2, 3, 5)  # menit data awal tanpa label; k = 0 berarti tanpa adaptasi
VARIANTS = ("center", "center_scale")
PRIMARY_VARIANT = "center"


def plot_k_curves(summary, out_path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    styles = {"A-ens baseline": ("#7f7f7f", "--", "o"), "A-ens (a) center": ("#1f77b4", "-", "o"),
              "A-ens (a) center_scale": ("#9ecae1", ":", "s"), "B3 baseline": ("#ff7f0e", "--", "^"),
              "B3 (a) center": ("#d62728", "-", "^"), "Referensi global (tanpa riwayat)": ("#2ca02c", "-.", "x")}
    for name, (c, ls, mk) in styles.items():
        g = summary[summary.model.eq(name)].sort_values("k")
        if g.empty:
            continue
        axes[0].errorbar(g.k, g.auc, yerr=[g.auc - g.auc_ci_lo, g.auc_ci_hi - g.auc], color=c, ls=ls, marker=mk,
                         capsize=3, lw=1.6, label=name)
        axes[1].plot(g.k, g.balanced_accuracy, color=c, ls=ls, marker=mk, lw=1.6, label=name)
        axes[2].plot(g.k, g.within_person_auc, color=c, ls=ls, marker=mk, lw=1.6, label=name)
    for ax, t in zip(axes, ("AUC episode (CI 95% bootstrap per peserta)", "Balanced accuracy (ambang Youden)",
                            "AUC dalam-peserta")):
        ax.set(xlabel="k menit data adaptasi (tanpa label)", title=t, xticks=list(K_GRID))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def run(dataset_root, output_root, exp00_dir, reference_dir, n_jobs=-1, n_boot=2000):
    # Muat data V4 (berlabel), median riwayat, dan data V2 untuk statistik k menit.
    df, meta, hashes = load_v4(dataset_root)
    refs, n_hist = history_reference(dataset_root, df, meta)
    aux = load_v2_aux_pool(dataset_root)
    extra = sorted(set(aux.participant_id) - set(meta.participant_id))
    configs = all_configs(POOL_MODEL_DASAR)
    bank, first_start = load_v2_bank(dataset_root)
    codes = participant_codes(meta)
    people_all = sorted(set(meta.participant_id) | set(aux.participant_id))
    start_min = episode_start_minutes(meta, first_start)
    out = new_run_dir(output_root, f"normk_{ROUND}")
    print(f"{len(configs)} konfigurasi · {meta.participant_id.nunique()} peserta · {len(meta)} episode · output {out.name}")

    # Prediksi model dasar (exp00) sebagai pembanding.
    base_A = youden(pd.read_csv(Path(exp00_dir) / "trackA_ens_outer_predictions.csv"))
    base_B3 = youden(pd.read_csv(Path(exp00_dir) / "trackB3_outer_predictions.csv"))
    ref_global = pd.read_csv(Path(reference_dir) / "reference_predictions.csv").assign(policy="fixed_050")
    ctx_res = context_nested(df, meta, n_jobs=n_jobs)

    # Untuk setiap k: geser fitur dengan median personal, lalu latih ulang model dasar (nested LOPO).
    preds, stats_rows, checks = [], [], {}
    for variant in VARIANTS:
        for k in K_GRID:
            if k == 0 and variant != PRIMARY_VARIANT:
                continue
            t0 = datetime.now()
            if k == 0:
                df2, refs2, aux2 = df, refs, aux  # tanpa adaptasi: harus identik dengan exp00
            else:
                med, iqr, info = personal_k_stats(bank, first_start, k, people_all)
                df2, refs2, aux2 = apply_personal(df, refs, aux, meta, med, iqr, scale=(variant == "center_scale"))
                stats_rows.append(info.rename_axis("participant_id").reset_index().assign(k=k, variant=variant))
            res = nested_lopo(df2, meta, refs2, aux2, extra, configs, track="A", n_jobs=n_jobs)
            e_pred, _ = ensemble_nested(res, meta, label=f"A_ens_normk_{variant}_k{k}")
            b3_pred, _ = stack_from_ensemble(res, ctx_res, meta)
            for name, p in (("A_ens", e_pred), ("B3", b3_pred)):
                preds.append(p.assign(track=name, variant=variant, k=k))
            print(f"variant={variant} k={k}: {(datetime.now() - t0).total_seconds():.0f} s")
            if k == 0:
                a = youden(e_pred).set_index("episode_id").prob
                b = youden(b3_pred).set_index("episode_id").prob
                checks = dict(k0_max_abs_diff_A_ens=float((a - base_A.set_index("episode_id").prob).abs().max()),
                              k0_max_abs_diff_B3=float((b - base_B3.set_index("episode_id").prob).abs().max()))
                print("Cek k=0 vs exp00:", checks)
                if max(checks.values()) > 1e-9:
                    raise RuntimeError("k=0 tidak identik dengan baseline exp00.")
    preds = pd.concat(preds, ignore_index=True)
    preds.to_csv(out / "outer_predictions_all_k.csv.gz", index=False)
    pd.concat(stats_rows, ignore_index=True).to_csv(out / "adaptation_window_counts.csv", index=False)

    # Evaluasi: episode uji = episode yang dimulai setelah k menit (sama untuk adaptasi dan model dasar).
    summary, paired, per_p, test_sets = [], [], [], []
    for k in K_GRID:
        ids = meta.index[(start_min >= k) if k > 0 else np.ones(len(meta), bool)]
        test_sets.append(dict(k=k, episodes=len(ids), overload=int(meta.loc[ids, "y"].sum()),
                              participants=int(meta.loc[ids, "participant_id"].nunique())))
        summary.append(summarize_subset(base_A, ids, "A-ens baseline", n_boot, k=k))
        summary.append(summarize_subset(base_B3, ids, "B3 baseline", n_boot, k=k))
        summary.append(summarize_subset(ref_global, ids, "Referensi global (tanpa riwayat)", n_boot, k=k))
        if k == 0:
            continue
        for variant in VARIANTS:
            for track, base, label in (("A_ens", base_A, "A-ens"), ("B3", base_B3, "B3")):
                if track == "B3" and variant != PRIMARY_VARIANT:
                    continue
                new = youden(preds[(preds.track == track) & (preds.variant == variant) & (preds.k == k)])
                summary.append(summarize_subset(new, ids, f"{label} (a) {variant}", n_boot, k=k))
                paired.append(paired_subset(new, base, ids, f"{label} (a) {variant} vs {label} baseline", n_boot,
                                            k=k, variant=variant, track=track))
                per_p.append(per_participant(base, new, ids, codes, k=k, variant=variant, track=track))
    summary = pd.DataFrame(summary)
    paired = pd.DataFrame(paired)
    per_p = pd.concat(per_p, ignore_index=True)
    summary.to_csv(out / "summary_by_k.csv", index=False)
    paired.to_csv(out / "paired_vs_baseline_by_k.csv", index=False)
    per_p.to_csv(out / "per_participant_by_k.csv", index=False)
    pd.DataFrame(test_sets).to_csv(out / "test_sets_by_k.csv", index=False)
    plot_k_curves(summary, out / "fig_normk_curves.png",
                  "Skema (a) normalisasi personal k menit · nested LOPO 17 peserta (episode uji = mulai ≥ k menit)")

    meta.reset_index()[["episode_id", "participant_id", "difficulty_rating", "y", "label_policy"]].assign(
        start_minutes=start_min.values).to_csv(out / "labels_used.csv", index=False)
    save_json(out / "manifest.json", {"experiment": "tahap2/exp01_norm_k", "round": ROUND,
                                      "design": "skripsi/Alif/DESAIN_SIMULASI.md v1 §4(a)", "inputs": hashes,
                                      "label_policy": V4_LABEL_POLICY, "pool": POOL_MODEL_DASAR, "k_grid": K_GRID,
                                      "variants": VARIANTS, "primary_variant": PRIMARY_VARIANT,
                                      "min_adapt_windows": MIN_ADAPT_WINDOWS, "exp00_run": str(exp00_dir),
                                      "reference_run": str(reference_dir), "aux_extra_people": extra,
                                      "checks": checks, "environment": environment_info()})
    cols = ["k", "model", "episodes", "positives", "auc", "auc_ci_lo", "auc_ci_hi", "balanced_accuracy",
            "within_person_auc", "within_person_people"]
    print(summary[cols].round(3).to_string(index=False))
    print(paired[["k", "comparison", "delta_auc", "delta_auc_lo", "delta_auc_hi", "p_delta_auc_le_0",
                  "delta_balacc"]].round(3).to_string(index=False))
    return out
