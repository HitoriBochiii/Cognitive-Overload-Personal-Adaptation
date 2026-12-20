"""Bandingkan seluruh hasil aplikasi dengan CSV resmi sebelum membuka UI."""
import json
from datetime import datetime, timezone

import numpy as np
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from prepare_data import DATA, ROOT, GROUP, KEY, read, digest, eligible
from replay import comparison, load_tables, participant_metrics

TOL = 1e-9


def verify(folder=DATA):
    errors = []
    counts = {}
    max_error = 0.0

    def check(label, actual, expected):
        nonlocal max_error
        if np.isnan(actual) and np.isnan(expected):
            return
        diff = float(abs(actual - expected))
        if np.isfinite(diff):
            max_error = max(max_error, diff)
        if not np.isfinite(diff) or diff > TOL:
            errors.append(f"{label}: aplikasi={actual}, resmi={expected}")

    def require(ok, message):
        if not ok:
            errors.append(message)

    manifest = json.loads((folder / "manifest.json").read_text())
    for rel, expected in manifest["sources"].items():
        require(digest(ROOT / rel) == expected, f"SHA-256 sumber berubah: {rel}")
    for name, expected in manifest["exports"].items():
        require(digest(folder / name) == expected, f"SHA-256 ekspor berubah: {name}")

    def official(name):
        path, = [ROOT / rel for rel in manifest["sources"] if rel.endswith("/" + name)]
        return read(path)

    ep, pred, windows, summary = load_tables(folder)
    require(summary.equals(official("summary_all_schemes.csv")), "Ringkasan aplikasi berbeda dari sumber")
    people = official("per_participant_all_schemes.csv").drop(columns="participant_id")
    sets = official("test_sets.csv")
    base_ref = official("metrics.csv").query("policy == 'youden' and track in ['A_ens', 'B3']")
    require(not pred.duplicated(GROUP + KEY).any(), "Prediksi duplikat")
    require(pred.fold.eq(pred.code).all(), "Fold berbeda dari pemilik episode")
    require(pred.prob.between(0, 1).all() and pred.predicted.eq(pred.prob.ge(pred.threshold)).all(),
            "Probabilitas atau keputusan ambang tidak sah")
    check("Jumlah episode", len(ep), 126)
    check("Jumlah window", len(windows), 1693)
    base = pred.query("scheme == 'base'")
    last = windows.sort_values("minute").groupby(KEY).tail(1)
    endpoints = last.merge(base.query("track == 'A_ens'"), on=KEY, validate="1:1")
    check("Jumlah titik akhir kurva", len(endpoints), 126)
    check("Probabilitas window terakhir vs episode A-ens", (endpoints.prob_x - endpoints.prob_y).abs().max(), 0)
    check("Ambang kurva A-ens", (endpoints.threshold_youden - endpoints.threshold).abs().max(), 0)

    actual_groups = set(pred.query("scheme != 'base'")[GROUP].itertuples(index=False, name=None))
    expected_groups = set()
    participant_rows = 0
    summary_keys = set()
    baselines = {}

    def pooled(label, frame, suffix, ref):
        prob = frame["prob_" + suffix]
        predicted = frame["predicted_" + suffix]
        auc = roc_auc_score(frame.y, prob)
        balacc = balanced_accuracy_score(frame.y, predicted)
        within = [roc_auc_score(g.y, g["prob_" + suffix]) for _, g in frame.groupby("code") if g.y.nunique() == 2]
        for key, actual in [("auc", auc), ("balanced_accuracy", balacc), ("within_person_auc", np.mean(within)),
                            ("episodes", len(frame)), ("positives", frame.y.sum()), ("participants", frame.code.nunique())]:
            check(f"{label} {key}", actual, ref[key])
        return dict(auc=float(auc), balacc=float(balacc), within=float(np.mean(within)))

    for _, ref in base_ref.iterrows():
        frame = comparison(ep, pred, ref.track, "base", "semua")
        check(f"Baseline {ref.track}", len(frame.dropna(subset="prob_new")), 126)
        baselines[ref.track] = pooled(ref.track, frame, "base", ref)
    for track, key, published in [("A_ens", "auc", 0.826), ("B3", "auc", 0.890), ("A_ens", "within", 0.712)]:
        check(f"ROUNDS ronde 0 {track} {key}", round(baselines[track][key], 3), published)

    for row in sets.itertuples():
        scheme = row.scheme.translate(str.maketrans("", "", "()"))
        for track in ["A_ens", "B3"]:
            group = (scheme, row.point, track)
            expected_groups.add(group)
            label = " ".join(group)
            data = comparison(ep, pred, track, scheme, row.point)
            scored = data.dropna(subset=["prob_new"])
            require(set(scored.episode_id) == set(ep.loc[eligible(ep, row.point), "episode_id"]),
                    label + " himpunan episode salah")
            for key, actual in [("episodes", len(scored)), ("overload", scored.y.sum()), ("participants", scored.code.nunique())]:
                check(label + " " + key, actual, getattr(row, key))
            # Exp04 menyimpan baseline sekali saja untuk setiap pasangan titik/track.
            subset = summary[summary.point.eq(row.point) & summary.track.eq(track)]
            for suffix, matches in [("base", subset[subset.model.str.endswith(" baseline")]),
                                    ("new", subset[subset.scheme.eq(row.scheme) & ~subset.model.str.endswith(" baseline")])]:
                if len(matches) != 1:
                    errors.append(label + " baris ringkasan hilang atau ganda: " + suffix)
                    continue
                summary_keys.update(matches.index)
                pooled(label + " " + suffix, scored, suffix, matches.iloc[0])
            refs = people[people.scheme.eq(row.scheme) & people.point.eq(row.point) & people.track.eq(track)].set_index("code")
            require(refs.index.is_unique, label + " peserta duplikat")
            require(set(refs.index) == set(scored.code), label + " daftar peserta berbeda")
            for code, g in scored.groupby("code"):
                if code not in refs.index:
                    continue
                participant_rows += 1
                ref = refs.loc[code]
                check(label + " " + code + " episode", len(g), ref.test_episodes)
                check(label + " " + code + " overload", g.y.sum(), ref.test_overload)
                for suffix in ["base", "new"]:
                    metrics = participant_metrics(g.y, g["prob_" + suffix], g["predicted_" + suffix])
                    for key, actual in metrics.items():
                        check(f"{label} {code} {key}_{suffix}", actual, ref[key + "_" + suffix])
    require(expected_groups == actual_groups and len(expected_groups) == 68, "Cakupan titik prediksi berbeda")
    check("Cakupan ringkasan", len(summary_keys), len(summary))
    check("Cakupan peserta", participant_rows, len(people))
    counts.update(points=len(sets), track_points=len(expected_groups), summary_rows=len(summary_keys),
                  participant_rows=participant_rows, windows=len(windows), episodes=len(ep))
    return dict(passed=not errors, tolerance=TOL, max_abs_difference=max_error, counts=counts,
                baseline=baselines, manifest_sha256=digest(folder / "manifest.json"), errors=errors)


if __name__ == "__main__":
    sources = json.loads((DATA / "manifest.json").read_text())["sources"]
    if not all((ROOT / path).is_file() for path in sources):
        raise SystemExit("Verifikasi ulang memerlukan keluaran asli Adaptive-IDE. Laporan tersimpan tetap dipertahankan.")
    try:
        result = verify()
    except Exception as err:
        result = {"passed": False, "errors": [f"{type(err).__name__}: {err}"]}
    result["checked_utc"] = datetime.now(timezone.utc).isoformat()
    message = json.dumps(result, indent=2, ensure_ascii=False)
    (DATA / "verification.json").write_text(message, encoding="utf-8")
    print(message)
    raise SystemExit(0 if result["passed"] else 1)

