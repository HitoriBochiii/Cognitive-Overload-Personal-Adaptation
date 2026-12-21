"""Tahap 2 · Exp04 · Skema (d) kombinasi + analisis per peserta lintas skema + urutan soal.

Desain: skripsi/Alif/DESAIN_SIMULASI.md v1 §4(d), §8 butir 5. Rincian berikut ditetapkan SEBELUM run (ronde 4):
- Kombinasi (a)+(b) dan (a)+(c) pada grid penuh k ∈ {1, 2, 3, 5} menit × n ∈ {1, 2, 3} soal. (a) = varian utama
  `center` (exp01); (b) dan (c) persis seperti exp02/exp03 (τ/γ dipilih di inner pada fitur yang sudah dinormalisasi,
  ambang `recal`). Tidak ada pemilihan kombinasi terbaik; semua titik dilaporkan.
- Data adaptasi = k menit pertama ∪ n soal pertama. Episode uji = episode yang dimulai ≥ k menit DAN urutan ≥ n.
  Semua pembanding (baseline exp00, (a) saja, (b) saja, (c) saja) dinilai pada episode uji yang sama.
- Cek: prediksi (a) saja yang dihitung ulang harus identik dengan exp01 (varian center).
- Analisis per peserta (deskriptif): untuk setiap skema dan titik, jumlah peserta yang AUC dalam-pesertanya naik /
  sama / turun, dan perubahan rata-rata probabilitas episode overload vs non-overload.
- Analisis urutan soal (deskriptif, dari label saja): tingkat overload per posisi soal, posisi overload pertama
  per peserta, kode kesulitan soal awal.
Notebook ini juga menginline src/exp02_calib_n.py dan src/exp03_finetune_n.py (fungsi dipakai ulang tanpa perubahan).
"""

if "adaptasi_common_loaded" not in globals():
    from adaptasi_common import *  # noqa: F401,F403
    from exp02_calib_n import adapt_fold, fold_inputs, _logit  # noqa: F401
    from exp03_finetune_n import ft_fitset, ensemble_scores, balanced_logloss, order_rank, frame  # noqa: F401

ROUND = "round4"
K_GRID = (1, 2, 3, 5)
N_GRID = (1, 2, 3)                 # dipakai juga oleh ft_fitset (exp03)
GAMMA_GRID = (1.0, 10.0, 100.0)
TRACKS = ("A_ens", "B3")
# Hasil resmi skema tunggal (a), (b), (c) sebagai pembanding kombinasi.
EXP01_RUN = "exp01_norm_k/outputs/normk_round1_20261201T143254Z_ac8b3f23"
EXP02_RUN = "exp02_calib_n/outputs/calibn_round2_20261202T090223Z_dfe9baf9"
EXP03_RUN = "exp03_finetune_n/outputs/finetunen_round3_20261202T091603Z_1e2b80af"


def calib_predictions(folds, meta, rank, n):
    """Skema (b) untuk satu n pada fold yang diberikan (logika exp02, ambang recal)."""
    rows, info = [], []
    pid_all = meta.participant_id
    for p, f in folds.items():
        for t in TRACKS:
            d = f[t]
            ids_in, ids_out = d["y_in"].index, d["p_out"].index
            r = adapt_fold(_logit(d["p_in"].reindex(ids_in)), d["y_in"], pid_all.loc[ids_in], rank.loc[ids_in],
                           _logit(d["p_out"]), meta.loc[ids_out, "y"].astype(int), pid_all.loc[ids_out],
                           rank.loc[ids_out], n)
            info.append(dict(fold=p, track=t, n=n, tau=r["tau"], delta=r["delta"]))
            test_ids = ids_out[r["test_out"]]
            if len(test_ids):
                prob = expit(np.asarray(r["z_out"])[r["test_out"]])
                rows.append(frame(meta, test_ids, prob, choose_thresholds(r["thr_y"], r["thr_p"]), f"{t}_ab")
                            .assign(fold=p, track=t))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(info)


def finetune_predictions(res, ctx_res, ft, meta, rank, people, n):
    """Skema (c) untuk satu n (logika exp03, ambang recal)."""
    rows, info = [], []
    for p, inf in res["selected_inner"].items():
        keys, y_in = inf["keys"], inf["inner_y"].astype(int)
        s_in0 = ensemble_scores(inf, inf["inner_all"], y_in.index)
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

        inner_ids = y_in.index[rank.loc[y_in.index] >= n]
        out_ids = inf["outer"].index[rank.loc[inf["outer"].index] >= n]
        for t in TRACKS:
            losses, cache = {}, {}
            for g in GAMMA_GRID:
                sc_in = {k: inf["inner_all"][k] for k in keys}
                for k in keys:
                    parts = [ft[(p, q)]["adapted"][(n, g, k)] for q in people
                             if q != p and ft[(p, q)] is not None and (n, g, k) in ft[(p, q)]["adapted"]]
                    if parts:
                        sc_in[k] = pd.concat(parts)
                pr = probs(t, ensemble_scores(inf, sc_in, inner_ids))
                losses[g] = balanced_logloss(y_in.loc[inner_ids], pr)
                cache[g] = pr
            g_star = min(GAMMA_GRID, key=lambda g: (losses[g], -g))
            info.append(dict(fold=p, track=t, n=n, gamma=g_star))
            if not len(out_ids):
                continue
            sc_out = {k: ft[(p, p)]["adapted"].get((n, g_star, k), inf["outer_all"][k]) for k in keys}
            pr_out = probs(t, ensemble_scores(inf, sc_out, out_ids))
            rows.append(frame(meta, out_ids, pr_out.values, choose_thresholds(y_in.loc[inner_ids], cache[g_star]),
                              f"{t}_ac").assign(fold=p, track=t))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(info)


def order_analysis(meta, rank, codes):
    """Deskriptif urutan soal: overload per posisi, posisi overload pertama, kesulitan soal awal."""
    m = meta.assign(rank=rank.values)
    by_pos = m.groupby("rank").agg(episodes=("y", "size"), overload=("y", "sum"),
                                   easy=("difficulty_code", lambda s: int((s == 0).sum())),
                                   medium=("difficulty_code", lambda s: int((s == 1).sum())),
                                   hard=("difficulty_code", lambda s: int((s == 2).sum())))
    by_pos["overload_rate"] = by_pos.overload / by_pos.episodes
    rows = []
    for p, g in m.sort_values("rank").groupby("participant_id"):
        ov = g[g.y == 1]["rank"]
        rows.append(dict(code=codes[p], episodes=len(g), overload=int(g.y.sum()),
                         first_overload_position=int(ov.min()) + 1 if len(ov) else np.nan,
                         first3_difficulty="-".join(g.difficulty_code.head(3).map({0: "E", 1: "M", 2: "H"})
                                                    .fillna("?")),
                         overload_in_first1=int(g.y.head(1).sum()), overload_in_first3=int(g.y.head(3).sum())))
    return by_pos.reset_index(), pd.DataFrame(rows).sort_values("code")


def plot_forest(paired, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = paired[paired.track.eq("A_ens") & paired.reference.eq("baseline")].reset_index(drop=True)
    colors = {"(a)": "#1f77b4", "(b)": "#2ca02c", "(c)": "#9467bd", "(a)+(b)": "#ff7f0e", "(a)+(c)": "#d62728"}
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(g) + 1.5))
    y = np.arange(len(g))[::-1]
    for yi, (_, r) in zip(y, g.iterrows()):
        ax.errorbar(r.delta_auc, yi, xerr=[[r.delta_auc - r.delta_auc_lo], [r.delta_auc_hi - r.delta_auc]],
                    fmt="o", color=colors[r.scheme], capsize=2, ms=4)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.scheme} {r.point}" for _, r in g.iterrows()], fontsize=7)
    ax.set_xlabel("ΔAUC A-ens vs baseline pada episode uji yang sama (CI 95% bootstrap per peserta)")
    ax.set_title("Semua skema adaptasi vs model dasar (A-ens)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor="white")
    plt.close(fig)


def run(dataset_root, output_root, exp00_dir, reference_dir, n_jobs=-1, n_boot=2000):
    from joblib import Parallel, delayed
    exp_root = Path(exp00_dir).parents[2]
    df, meta, hashes = load_v4(dataset_root)
    refs, n_hist = history_reference(dataset_root, df, meta)
    aux = load_v2_aux_pool(dataset_root)
    extra = sorted(set(aux.participant_id) - set(meta.participant_id))
    configs = all_configs(POOL_MODEL_DASAR)
    bank, first_start = load_v2_bank(dataset_root)
    codes = participant_codes(meta)
    rank = order_rank(meta)
    start_min = episode_start_minutes(meta, first_start)
    people = sorted(meta.participant_id.unique())
    people_all = sorted(set(meta.participant_id) | set(aux.participant_id))
    out = new_run_dir(output_root, f"combined_{ROUND}")
    print(f"{len(configs)} konfigurasi · {len(people)} peserta · {len(meta)} episode · output {out.name}")

    base = {"A_ens": youden(pd.read_csv(Path(exp00_dir) / "trackA_ens_outer_predictions.csv")),
            "B3": youden(pd.read_csv(Path(exp00_dir) / "trackB3_outer_predictions.csv"))}
    p01 = youden(pd.read_csv(exp_root / EXP01_RUN / "outer_predictions_all_k.csv.gz"))
    p02 = youden(pd.read_csv(exp_root / EXP02_RUN / "outer_predictions_all_n.csv.gz"))
    p03 = youden(pd.read_csv(exp_root / EXP03_RUN / "outer_predictions_all_n.csv.gz"))
    single = {}
    for t in TRACKS:
        for k in K_GRID:
            single[("(a)", f"k={k}", t)] = p01[(p01.track == t) & (p01.variant == "center") & (p01.k == k)]
        for n in N_GRID:
            single[("(b)", f"n={n}", t)] = p02[(p02.track == t) & (p02.variant == "recal") & (p02.n == n)]
            single[("(c)", f"n={n}", t)] = p03[(p03.track == t) & (p03.variant == "recal") & (p03.n == n)]

    ctx_res = context_nested(df, meta, n_jobs=n_jobs)
    combos, choices, checks = {}, [], {}
    for k in K_GRID:
        t0 = datetime.now()
        # Langkah 1: normalisasi personal k menit (skema a), lalu latih ulang model dasar.
        med, iqr, info = personal_k_stats(bank, first_start, k, people_all)
        df2, refs2, aux2 = apply_personal(df, refs, aux, meta, med, iqr, scale=False)
        res = nested_lopo(df2, meta, refs2, aux2, extra, configs, track="A", n_jobs=n_jobs)
        e_pred, _ = ensemble_nested(res, meta, label=f"A_ens_k{k}")
        b3_pred, _ = stack_from_ensemble(res, ctx_res, meta)
        for t, pr in (("A_ens", e_pred), ("B3", b3_pred)):
            ref = single[("(a)", f"k={k}", t)].set_index("episode_id").prob
            d = float((youden(pr).set_index("episode_id").prob - ref.reindex(youden(pr).episode_id).values).abs().max())
            checks[f"a_k{k}_{t}_vs_exp01"] = d
        if max(v for kk, v in checks.items() if kk.startswith(f"a_k{k}_")) > 1e-9:
            raise RuntimeError(f"(a) k={k} tidak identik dengan exp01: {checks}")
        folds = fold_inputs(res, ctx_res)
        common = dict(df=df2, refs=refs2, aux_pool=aux2, aux_extra_people=tuple(extra), configs=configs, rank=rank)
        jobs, index = [], []
        for p in people:
            rest = [q for q in people if q != p]
            jobs.append(dict(common, fit_people=rest, held_people=[p]))
            index.append((p, p))
            for q in rest:
                jobs.append(dict(common, fit_people=[r for r in rest if r != q], held_people=[q]))
                index.append((p, q))
        ft = dict(zip(index, Parallel(n_jobs=n_jobs)(delayed(ft_fitset)(**j) for j in jobs)))
        # Langkah 2: di atas hasil (a), terapkan kalibrasi (b) atau fine-tune (c) dengan n soal awal.
        for n in N_GRID:
            ab, ab_info = calib_predictions(folds, meta, rank, n)
            ac, ac_info = finetune_predictions(res, ctx_res, ft, meta, rank, people, n)
            for t in TRACKS:
                combos[("(a)+(b)", f"k={k},n={n}", t)] = youden(ab[ab.track == t])
                combos[("(a)+(c)", f"k={k},n={n}", t)] = youden(ac[ac.track == t])
            choices.append(ab_info.assign(k=k, scheme="(a)+(b)"))
            choices.append(ac_info.assign(k=k, scheme="(a)+(c)"))
        print(f"k={k}: {(datetime.now() - t0).total_seconds():.0f} s")
    print("Cek (a) vs exp01:", checks)
    pd.concat([v.assign(scheme=s, point=pt, track=t) for (s, pt, t), v in combos.items()],
              ignore_index=True).to_csv(out / "outer_predictions_combined.csv.gz", index=False)
    pd.concat(choices, ignore_index=True).to_csv(out / "tau_gamma_by_fold.csv", index=False)

    def test_ids(point):
        kv = dict(x.split("=") for x in point.split(","))
        mask = np.ones(len(meta), bool)
        if "k" in kv:
            mask &= (start_min >= float(kv["k"])).to_numpy()
        if "n" in kv:
            mask &= (rank >= int(kv["n"])).to_numpy()
        return meta.index[mask]

    # Ringkasan bootstrap (fungsi model dasar & adaptasi tanpa perubahan) dijalankan paralel: angka identik dengan versi serial.
    def sub(pred, ids):
        return pred[pred.episode_id.isin(ids)].reset_index(drop=True)

    s_tasks, p_tasks, per_p, test_sets, base_done = [], [], [], [], set()
    all_sets = {**single, **combos}
    for (scheme, point, t), new in all_sets.items():
        ids = test_ids(point)
        label = "A-ens" if t == "A_ens" else "B3"
        tags = dict(scheme=scheme, point=point, track=t)
        if t == "A_ens":
            test_sets.append(dict(scheme=scheme, point=point, episodes=len(ids), overload=int(meta.loc[ids, "y"].sum()),
                                  participants=int(meta.loc[ids, "participant_id"].nunique())))
        if (t, point) not in base_done:  # baseline cukup dihitung sekali per (track, titik)
            base_done.add((t, point))
            s_tasks.append((sub(base[t], ids), ids, f"{label} baseline", tags))
        s_tasks.append((sub(new, ids), ids, f"{label} {scheme}", tags))
        p_tasks.append((sub(new, ids), sub(base[t], ids), ids, f"{label} {scheme} {point} vs baseline",
                        dict(tags, reference="baseline")))
        if scheme.startswith("(a)+"):
            kk, nn = point.split(",")
            for cs, cp in (("(a)", kk), (scheme[-3:], nn)):
                p_tasks.append((sub(new, ids), sub(all_sets[(cs, cp, t)], ids), ids,
                                f"{label} {scheme} {point} vs {cs} {cp}", dict(tags, reference=f"{cs} {cp}")))
        per_p.append(per_participant(base[t], new, ids, codes, **tags))
    t0 = datetime.now()
    summary = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(summarize_subset)(pr, ids, lab, n_boot, **tg)
                                                   for pr, ids, lab, tg in s_tasks))
    paired = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(paired_subset)(nw, rf, ids, lab, n_boot, **tg)
                                                  for nw, rf, ids, lab, tg in p_tasks))
    print(f"bootstrap ({len(s_tasks)} ringkasan, {len(p_tasks)} perbandingan): "
          f"{(datetime.now() - t0).total_seconds():.0f} s")
    per_p = pd.concat(per_p, ignore_index=True)
    wp = per_p.dropna(subset=["auc_base", "auc_new"]).assign(
        change=lambda d: np.sign((d.auc_new - d.auc_base).round(9)))
    wp_counts = wp.groupby(["track", "scheme", "point"]).change.value_counts().unstack(fill_value=0).rename(
        columns={-1.0: "turun", 0.0: "sama", 1.0: "naik"}).reset_index()
    shifts = per_p.groupby(["track", "scheme", "point"]).apply(lambda d: pd.Series(dict(
        d_prob_overload=(d.prob_overload_new - d.prob_overload_base).mean(),
        d_prob_nonoverload=(d.prob_nonoverload_new - d.prob_nonoverload_base).mean()))).reset_index()
    by_pos, by_person = order_analysis(meta, rank, codes)

    summary.to_csv(out / "summary_all_schemes.csv", index=False)
    paired.to_csv(out / "paired_all_schemes.csv", index=False)
    per_p.to_csv(out / "per_participant_all_schemes.csv", index=False)
    wp_counts.merge(shifts, on=["track", "scheme", "point"]).to_csv(out / "per_participant_counts.csv", index=False)
    by_pos.to_csv(out / "order_overload_by_position.csv", index=False)
    by_person.to_csv(out / "order_by_participant.csv", index=False)
    pd.DataFrame(test_sets).to_csv(out / "test_sets.csv", index=False)
    plot_forest(paired, out / "fig_forest_all_schemes.png")

    meta.reset_index()[["episode_id", "participant_id", "difficulty_rating", "y", "label_policy"]].assign(
        order_rank=rank.values, start_minutes=start_min.values).to_csv(out / "labels_used.csv", index=False)
    save_json(out / "manifest.json", {"experiment": "tahap2/exp04_combined", "round": ROUND,
                                      "design": "skripsi/Alif/DESAIN_SIMULASI.md v1 §4(d), §8.5", "inputs": hashes,
                                      "label_policy": V4_LABEL_POLICY, "pool": POOL_MODEL_DASAR, "k_grid": K_GRID,
                                      "n_grid": N_GRID, "gamma_grid": GAMMA_GRID, "tau_grid": TAU_GRID,
                                      "component_runs": [EXP01_RUN, EXP02_RUN, EXP03_RUN],
                                      "exp00_run": str(exp00_dir), "aux_extra_people": extra, "checks": checks,
                                      "environment": environment_info()})
    g = paired[paired.track.eq("A_ens")]
    print(g[["scheme", "point", "reference", "episodes", "delta_auc", "delta_auc_lo", "delta_auc_hi",
             "delta_balacc"]].round(3).to_string(index=False))
    print(wp_counts.to_string(index=False))
    print(by_pos.round(3).to_string(index=False))
    return out
