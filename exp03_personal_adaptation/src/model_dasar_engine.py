"""Tahap 1 (model dasar) · mesin pemodelan per-window → episode dan nested LOPO.

Bergantung pada `model_dasar_common.py`. Di notebook disalin tepat setelah model_dasar_common.
"""

if "model_dasar_common_loaded" not in globals():
    from model_dasar_common import *  # noqa: F401,F403

model_dasar_engine_loaded = True

C_GRID = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
AGGREGATIONS = ("mean", "median", "top50")
TARGETS = ("bin", "rating", "zrating")
NORMS = ("global", "hybrid")
AUX_OPTIONS = (False, True)
REFERENCE_CONFIG = dict(features="core9", norm="global", target="bin", aux=False, C=0.5, agg="mean")
CONFIG_FIELDS = ("features", "norm", "target", "aux", "C", "agg")


def config_key(cfg):
    return "|".join(f"{k}={cfg[k]}" for k in CONFIG_FIELDS)


def parse_key(key):
    cfg = dict(part.split("=", 1) for part in key.split("|"))
    cfg["aux"] = cfg["aux"] == "True"
    cfg["C"] = float(cfg["C"])
    return cfg


def complexity(cfg):
    """Tie-break: fitur lebih sedikit, tanpa tambahan, regularisasi lebih kuat lebih dulu."""
    return (len(FEATURE_SETS[cfg["features"]]), NORMS.index(cfg["norm"]), int(cfg["aux"]),
            TARGETS.index(cfg["target"]), cfg["C"], AGGREGATIONS.index(cfg["agg"]))


def all_configs(pool=None):
    pool = pool or {}
    return [dict(features=f, norm=n, target=t, aux=a, C=c, agg=g)
            for f in pool.get("features", tuple(FEATURE_SETS))
            for n in pool.get("norms", NORMS)
            for t in pool.get("targets", TARGETS)
            for a in pool.get("aux", AUX_OPTIONS)
            for c in pool.get("C", C_GRID)
            for g in pool.get("agg", AGGREGATIONS)]


def _design(fit_df, held_df, features, norm, refs, aux_block, track):
    # Blok fitur: (1) normalisasi global, (2) hybrid = selisih dari median riwayat, (3) prior aux, (4) waktu (Track B).
    cols = FEATURE_SETS[features]
    X_fit, X_held = global_robust(fit_df[cols].to_numpy(float), held_df[cols].to_numpy(float))
    blocks_fit, blocks_held = [X_fit], [X_held]
    if norm == "hybrid":
        hcols = [c for c in cols if c in HISTORY_FEATURES]
        ref_fit = refs.loc[fit_df.episode_id, hcols].to_numpy(float)
        ref_held = refs.loc[held_df.episode_id, hcols].to_numpy(float)
        fallback = np.nanmedian(fit_df[hcols].to_numpy(float), axis=0)
        ref_fit = np.where(np.isfinite(ref_fit), ref_fit, fallback)
        ref_held = np.where(np.isfinite(ref_held), ref_held, fallback)
        d_fit, d_held = global_robust(fit_df[hcols].to_numpy(float) - ref_fit,
                                      held_df[hcols].to_numpy(float) - ref_held)
        blocks_fit.append(d_fit)
        blocks_held.append(d_held)
    if aux_block is not None:
        blocks_fit.append(aux_block[0])
        blocks_held.append(aux_block[1])
    if track == "B":
        e_fit, e_held = global_robust(fit_df[[ELAPSED]].to_numpy(float), held_df[[ELAPSED]].to_numpy(float))
        blocks_fit.append(e_fit)
        blocks_held.append(e_held)
    return np.hstack(blocks_fit), np.hstack(blocks_held)


def _aux_scores(aux_pool, aux_people, fit_df, held_df, features):
    """Prior auxiliary: Ridge pada kode kesulitan protokol (0/1/2) dari window v2 aktif peserta yang diizinkan."""
    cols = FEATURE_SETS[features]
    pool = aux_pool[aux_pool.participant_id.isin(aux_people)]
    Xa = pool[cols].to_numpy(float)
    med, iqr = robust_stats(Xa)
    y = pool.difficulty_code.to_numpy(float)
    counts = pool.difficulty_code.map(pool.difficulty_code.value_counts()).to_numpy(float)
    model = Ridge(alpha=1.0).fit(robust_apply(Xa, med, iqr), y, sample_weight=len(y) / (3 * counts))
    s_fit = model.predict(robust_apply(fit_df[cols].to_numpy(float), med, iqr)).reshape(-1, 1)
    s_held = model.predict(robust_apply(held_df[cols].to_numpy(float), med, iqr)).reshape(-1, 1)
    smed, siqr = robust_stats(s_fit)
    return robust_apply(s_fit, smed, siqr), robust_apply(s_held, smed, siqr)


def score_fitset(df, refs, aux_pool, aux_extra_people, fit_people, held_people, configs, track="A",
                 return_windows=False, clip_max=5.0, label_column="y", rating_column="difficulty_rating"):
    """Latih semua konfigurasi pada `fit_people`; kembalikan skor episode (opsional window) untuk `held_people`."""
    fit_people, held_people = frozenset(fit_people), frozenset(held_people)
    if fit_people & held_people:
        raise ValueError("Peserta fitting dan held tumpang tindih.")
    fit_df = df[df.participant_id.isin(fit_people)].reset_index(drop=True)
    held_df = df[df.participant_id.isin(held_people)].reset_index(drop=True)
    if held_df.empty or fit_df[label_column].nunique() < 2:
        return None
    y_fit = fit_df[label_column].to_numpy(int)
    w_fit = episode_balanced_window_weights(fit_df, y_fit, clip_max=clip_max)
    rating = fit_df[rating_column].to_numpy(float)
    stats = fit_df.groupby("participant_id")[rating_column].agg(["mean", "std"])
    sd = stats["std"].where(stats["std"] > 0).fillna(1.0)
    z = ((fit_df[rating_column] - fit_df.participant_id.map(stats["mean"]))
         / fit_df.participant_id.map(sd)).to_numpy(float)
    aux_people = (fit_people | frozenset(aux_extra_people)) - held_people
    designs, aux_cache, windows, out = {}, {}, {}, {}
    for cfg in configs:
        dkey = (cfg["features"], cfg["norm"], cfg["aux"])
        if dkey not in designs:
            aux_block = None
            if cfg["aux"]:
                if cfg["features"] not in aux_cache:
                    aux_cache[cfg["features"]] = _aux_scores(aux_pool, aux_people, fit_df, held_df, cfg["features"])
                aux_block = aux_cache[cfg["features"]]
            designs[dkey] = _design(fit_df, held_df, cfg["features"], cfg["norm"], refs, aux_block, track)
        mkey = dkey + (cfg["target"], cfg["C"])
        if mkey not in windows:
            X_fit, X_held = designs[dkey]
            if cfg["target"] == "bin":
                model = LogisticRegression(C=cfg["C"], max_iter=5000, random_state=SEED)
                model.fit(X_fit, y_fit, sample_weight=w_fit)
                windows[mkey] = model.predict_proba(X_held)[:, 1]
            else:
                target = rating if cfg["target"] == "rating" else z
                windows[mkey] = Ridge(alpha=1.0 / cfg["C"]).fit(X_fit, target, sample_weight=w_fit).predict(X_held)
        out[config_key(cfg)] = aggregate(windows[mkey], held_df.episode_id, cfg["agg"])
    result = {"episode_scores": out}
    if return_windows:
        result["window_scores"] = {config_key(dict(zip(CONFIG_FIELDS, k[:2] + (k[3], k[2], k[4], "mean")))): v
                                   for k, v in windows.items()}
        result["held_windows"] = held_df[["window_id", "episode_id", "participant_id", "elapsed_active_s",
                                          label_column]].rename(columns={label_column: "y"})
    return result


def window_key(cfg):
    """Kunci skor window untuk konfigurasi (agregasi diabaikan)."""
    return config_key(dict(cfg, agg="mean"))


def select_config(inner_scores, inner_y, configs):
    """Pilih konfigurasi dari skor OOF inner-LOPO: AUC tertinggi → BalAcc (youden) → kompleksitas."""
    rows = []
    for cfg in configs:
        key = config_key(cfg)
        s = inner_scores[key].reindex(inner_y.index)
        auc = safe_auc(inner_y, s)
        p = PlattBalanced().fit(s, inner_y).transform(s)
        thr = choose_thresholds(inner_y, p)[PRIMARY_POLICY]
        bal = balanced_accuracy(inner_y, (p >= thr).astype(int))
        rows.append(dict(config=key, inner_auc=auc, inner_balacc=bal, complexity=complexity(cfg), **cfg))
    table = pd.DataFrame(rows).sort_values(["inner_auc", "inner_balacc", "complexity"],
                                           ascending=[False, False, True], kind="mergesort").reset_index(drop=True)
    table["rank"] = np.arange(1, len(table) + 1)
    return table


def run_fitsets(jobs, n_jobs=-1, verbose=0):
    from joblib import Parallel, delayed
    return Parallel(n_jobs=n_jobs, verbose=verbose)(delayed(score_fitset)(**job) for job in jobs)


def nested_lopo(df, meta, refs, aux_pool, aux_extra_people, configs, track="A", n_jobs=-1, verbose=0,
                clip_max=5.0, people=None, label_column="y", rating_column="difficulty_rating"):
    """Nested LOPO penuh: seleksi konfigurasi, kalibrasi, dan ambang hanya dari inner-LOPO tiap outer fold.

    `meta` harus berindeks episode_id dengan kolom participant_id dan `label_column`.
    """
    # Outer: satu peserta jadi data uji. Inner: LOPO lagi pada peserta sisanya untuk memilih model & ambang.
    people = sorted(people or meta.participant_id.unique())
    common = dict(df=df, refs=refs, aux_pool=aux_pool, aux_extra_people=tuple(aux_extra_people), configs=configs,
                  track=track, clip_max=clip_max, label_column=label_column, rating_column=rating_column)
    jobs, index = [], []
    for p in people:
        rest = [q for q in people if q != p]
        jobs.append(dict(common, fit_people=rest, held_people=[p], return_windows=True))
        index.append(("outer", p, None))
        for q in rest:
            jobs.append(dict(common, fit_people=[r for r in rest if r != q], held_people=[q]))
            index.append(("inner", p, q))
    results = run_fitsets(jobs, n_jobs=n_jobs, verbose=verbose)
    outer, inner = {}, {}
    for (kind, p, _), r in zip(index, results):
        if r is None:
            continue
        if kind == "outer":
            outer[p] = r
        else:
            inner.setdefault(p, []).append(r["episode_scores"])
    keys = [config_key(c) for c in configs]
    rows, logs, all_outer, windows, selected_inner = [], [], [], [], {}
    for p in people:
        if p not in outer:
            continue
        inner_scores = {k: pd.concat([d[k] for d in inner[p]]) for k in keys}
        inner_y = meta.loc[inner_scores[keys[0]].index, label_column].astype(int)
        table = select_config(inner_scores, inner_y, configs)
        key = table.iloc[0].config
        s_in = inner_scores[key].reindex(inner_y.index)
        cal = PlattBalanced().fit(s_in, inner_y)
        thresholds = choose_thresholds(inner_y, cal.transform(s_in))
        outer_s = outer[p]["episode_scores"][key]
        prob = cal.transform(outer_s)
        held = meta.loc[outer_s.index]
        for pol, thr in thresholds.items():
            rows.append(pd.DataFrame({"episode_id": outer_s.index, "participant_id": held.participant_id.values,
                                      "y": held[label_column].values.astype(int), "fold": p, "config": key,
                                      "raw_score": outer_s.values, "prob": prob, "policy": pol, "threshold": thr,
                                      "predicted": (prob >= thr).astype(int)}))
        logs.append(table.head(20).assign(fold=p))
        for k in keys:
            s = outer[p]["episode_scores"][k]
            all_outer.append(pd.DataFrame({"episode_id": s.index, "fold": p, "config": k, "raw_score": s.values}))
        hw = outer[p]["held_windows"].copy()
        cfg = parse_key(key)
        raw_w = outer[p]["window_scores"][window_key(cfg)]
        hw["window_raw"] = raw_w
        hw["window_prob"] = cal.transform(raw_w)
        hw["fold"], hw["config"], hw["agg"] = p, key, cfg["agg"]
        hw["threshold_youden"] = thresholds[PRIMARY_POLICY]
        hw["cal_coef"] = float(cal.model.coef_[0, 0])
        hw["cal_intercept"] = float(cal.model.intercept_[0])
        windows.append(hw)
        selected_inner[p] = dict(key=key, inner=s_in, inner_y=inner_y, outer=outer_s,
                                 inner_all={k: inner_scores[k].reindex(inner_y.index) for k in keys},
                                 outer_all={k: outer[p]["episode_scores"][k] for k in keys},
                                 outer_windows=outer[p]["held_windows"],
                                 outer_window_scores=outer[p]["window_scores"], keys=keys)
    return dict(predictions=pd.concat(rows, ignore_index=True), selection_log=pd.concat(logs, ignore_index=True),
                all_outer=pd.concat(all_outer, ignore_index=True), windows=pd.concat(windows, ignore_index=True),
                selected_inner=selected_inner)


def stack_nested(sensor_res, context_res, meta, C=1.0):
    """Track B2: logistik 2-variabel pada skor sensor (Track A terpilih) + skor konteks, per outer fold.

    Stacker, kalibrasi, dan ambang dipelajari dari skor inner-LOPO kedua model (peserta outer tidak terlibat).
    """
    rows, coefs = [], []
    for p, s_info in sensor_res["selected_inner"].items():
        c_info = context_res["selected_inner"][p]
        idx = s_info["inner"].index.intersection(c_info["inner"].index)
        y_in = s_info["inner_y"].reindex(idx).astype(int)
        X_in = np.column_stack([s_info["inner"].reindex(idx), c_info["inner"].reindex(idx)])
        mu, sd = X_in.mean(axis=0), X_in.std(axis=0) + 1e-12
        model = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit((X_in - mu) / sd, y_in)
        p_in = model.predict_proba((X_in - mu) / sd)[:, 1]
        thresholds = choose_thresholds(y_in, p_in)
        out_idx = s_info["outer"].index
        X_out = np.column_stack([s_info["outer"].reindex(out_idx), c_info["outer"].reindex(out_idx)])
        prob = model.predict_proba((X_out - mu) / sd)[:, 1]
        held = meta.loc[out_idx]
        for pol, thr in thresholds.items():
            rows.append(pd.DataFrame({"episode_id": out_idx, "participant_id": held.participant_id.values,
                                      "y": held.y.values.astype(int), "fold": p,
                                      "config": f"stack[{s_info['key']} + context]", "raw_score": prob, "prob": prob,
                                      "policy": pol, "threshold": thr, "predicted": (prob >= thr).astype(int)}))
        coefs.append(dict(fold=p, sensor_key=s_info["key"], coef_sensor=float(model.coef_[0, 0]),
                          coef_context=float(model.coef_[0, 1]), intercept=float(model.intercept_[0]),
                          mu_sensor=mu[0], sd_sensor=sd[0], mu_context=mu[1], sd_context=sd[1],
                          threshold_youden=thresholds[PRIMARY_POLICY]))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(coefs)


def summarize_predictions(pred, meta, group_cols=("policy",), n_boot=2000):
    rows = []
    for keys, g in pred.groupby(list(group_cols)):
        keys = keys if isinstance(keys, tuple) else (keys,)
        m = episode_metrics(g.y, g.prob if "prob" in g else g.raw_score, g.predicted, g.participant_id)
        ci = cluster_bootstrap(g.assign(s=g.prob), lambda h: safe_auc(h.y, h.s), n_boot=n_boot)
        ci_b = cluster_bootstrap(g, lambda h: balanced_accuracy(h.y, h.predicted), n_boot=n_boot)
        rows.append(dict(zip(group_cols, keys), **m, auc_ci_lo=ci["lo"], auc_ci_hi=ci["hi"],
                         balacc_ci_lo=ci_b["lo"], balacc_ci_hi=ci_b["hi"]))
    return pd.DataFrame(rows)


def paired_delta(new, ref, n_boot=2000):
    """Bootstrap berpasangan per peserta: Δ AUC dan Δ BalAcc (new − ref) pada episode yang sama."""
    m = new[["episode_id", "participant_id", "y", "prob", "predicted"]].merge(
        ref[["episode_id", "prob", "predicted"]], on="episode_id", suffixes=("_new", "_ref"), validate="1:1")
    d_auc = safe_auc(m.y, m.prob_new) - safe_auc(m.y, m.prob_ref)
    d_bal = balanced_accuracy(m.y, m.predicted_new) - balanced_accuracy(m.y, m.predicted_ref)
    ci_auc = cluster_bootstrap(m, lambda h: safe_auc(h.y, h.prob_new) - safe_auc(h.y, h.prob_ref), n_boot)
    ci_bal = cluster_bootstrap(m, lambda h: balanced_accuracy(h.y, h.predicted_new)
                               - balanced_accuracy(h.y, h.predicted_ref), n_boot)
    return dict(episodes=len(m), delta_auc=d_auc, delta_auc_lo=ci_auc["lo"], delta_auc_hi=ci_auc["hi"],
                p_delta_auc_le_0=ci_auc["p_le_0"], delta_balacc=d_bal, delta_balacc_lo=ci_bal["lo"],
                delta_balacc_hi=ci_bal["hi"], p_delta_balacc_le_0=ci_bal["p_le_0"])


CONTEXT_CONFIG = dict(features="core9", norm="global", target="bin", aux=False, C=1.0, agg="mean")


def context_frame(df):
    """Salinan window dengan fitur sensor dinolkan: desain Track B hanya berisi log waktu aktif berjalan."""
    ctx = df.copy()
    for col in CORE9:
        ctx[col] = 0.0
    return ctx


def context_nested(df, meta, n_jobs=-1):
    return nested_lopo(context_frame(df), meta, None, None, (), [dict(CONTEXT_CONFIG)], track="B", n_jobs=n_jobs)



def ensemble_nested(res, meta, label="ensemble_all_configs"):
    """Rata-rata skor seluruh konfigurasi pool (tanpa seleksi). Setiap skor distandardisasi dengan statistik inner-OOF
    fold tersebut; kalibrasi dan ambang dari inner-OOF. Menghilangkan variansi pemilihan konfigurasi."""
    rows, windows = [], []
    for p, info in res["selected_inner"].items():
        keys, y_in = info["keys"], info["inner_y"]
        stats = {k: (info["inner_all"][k].mean(), info["inner_all"][k].std() + 1e-12) for k in keys}
        s_in = sum((info["inner_all"][k] - stats[k][0]) / stats[k][1] for k in keys) / len(keys)
        s_out = sum((info["outer_all"][k] - stats[k][0]) / stats[k][1] for k in keys) / len(keys)
        cal = PlattBalanced().fit(s_in, y_in)
        thresholds = choose_thresholds(y_in, cal.transform(s_in))
        prob = cal.transform(s_out)
        held = meta.loc[s_out.index]
        for pol, thr in thresholds.items():
            rows.append(pd.DataFrame({"episode_id": s_out.index, "participant_id": held.participant_id.values,
                                      "y": held.y.values.astype(int), "fold": p, "config": label,
                                      "raw_score": s_out.values, "prob": prob, "policy": pol, "threshold": thr,
                                      "predicted": (prob >= thr).astype(int)}))
        # Simpan skor window per konfigurasi agar prediksi berjalan dapat dihitung ulang dengan statistik yang sama.
        hw = info["outer_windows"].copy()
        for k in keys:
            hw["w|" + k] = info["outer_window_scores"][window_key(parse_key(k))]
        hw["fold"] = p
        hw["cal_coef"], hw["cal_intercept"] = float(cal.model.coef_[0, 0]), float(cal.model.intercept_[0])
        hw["threshold_youden"] = thresholds[PRIMARY_POLICY]
        for k in keys:
            hw["mu|" + k], hw["sd|" + k] = stats[k]
        windows.append(hw)
        info_e = dict(key=label, inner=s_in, inner_y=y_in, outer=s_out)
        res.setdefault("ensemble_inner", {})[p] = info_e
    return pd.concat(rows, ignore_index=True), pd.concat(windows, ignore_index=True)


def stack_from_ensemble(res, context_res, meta):
    """Track B3: stacking skor ensemble Track A + skor konteks (sama seperti stack_nested)."""
    proxy = {"selected_inner": res["ensemble_inner"]}
    return stack_nested(proxy, context_res, meta)
