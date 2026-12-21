"""Siapkan replay anonim dari prediksi outer LOPO yang tersimpan."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import shutil
import tempfile

import numpy as np
import pandas as pd
from scipy.special import expit

APP = Path(__file__).resolve().parent
# Di proyek Adaptive-IDE, aplikasi berada di dalam folder Tahap 2; di repositori ini langsung di folder utama.
ROOT = APP.parents[2] if APP.parent.name == "batch-10" else APP.parent
EXP = APP.parent / "exp03_personal_adaptation"
DATA = APP / "app_data"
KEY = ["code", "episode_id"]
GROUP = ["scheme", "point", "track"]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path, **kwargs):
    return pd.read_csv(path, **kwargs)


def eligible(episodes, point):
    mask = pd.Series(True, index=episodes.index)
    for item in point.split(",") if point != "semua" else []:
        unit, value = item.split("=")
        column = {"k": "start_minutes", "n": "order_rank"}[unit]
        mask &= episodes[column] >= int(value)
    return mask


def windows_table(w, episodes):
    # Jam dinding mengikat batas k menit pada sesi yang sama dengan exp04.
    ends = pd.to_datetime(w.window_id.str.rsplit("|", n=1).str[-1], utc=True, format="mixed")
    start = pd.to_datetime(w.episode_id.map(episodes.start_ms), unit="ms", utc=True)
    w["minute"] = w.episode_id.map(episodes.start_minutes) + (ends - start).dt.total_seconds() / 60
    configs = [c[2:] for c in w if c.startswith("w|")]
    if len(configs) != 16 or not all(c.endswith("agg=top50") for c in configs):
        raise ValueError("Konfigurasi window berbeda dari ensemble ronde 0")
    w = w.sort_values(["code", "episode_id", "minute"]).copy()
    for _, block in w.groupby("episode_id"):
        scores = block[["w|" + c for c in configs]].to_numpy()
        mu = block[["mu|" + c for c in configs]].iloc[0].to_numpy()
        sd = block[["sd|" + c for c in configs]].iloc[0].to_numpy()
        for length, idx in enumerate(block.index, 1):
            top = np.sort(scores[:length], axis=0)[length // 2:].mean(axis=0)
            w.loc[idx, "prob"] = expit(((top - mu) / sd).mean() * w.at[idx, "cal_coef"] + w.at[idx, "cal_intercept"])
    return w[KEY + ["elapsed_active_s", "minute", "prob", "threshold_youden"]]


def prepare(out):
    sources = {}
    runs = [max(p for p in EXP.glob(f"exp{i:02d}_*/outputs/*") if p.is_dir()) for i in range(5)]

    def source(i, name):
        path = runs[i] / name
        sources[path.relative_to(ROOT).as_posix()] = digest(path)
        return path

    people = read(source(4, "per_participant_all_schemes.csv"))[["participant_id", "code"]].drop_duplicates()
    codes = people.set_index("participant_id").code
    if not codes.index.is_unique or sorted(codes) != [f"P{i:02d}" for i in range(1, 18)]:
        raise ValueError("Pemetaan kode peserta tidak lengkap")
    labels = read(source(4, "labels_used.csv"))
    meta = ROOT / "models/data/v4_self_reported_rating/episode_ratings.csv"
    sources[meta.relative_to(ROOT).as_posix()] = digest(meta)
    expected_hash = json.loads(source(4, "manifest.json").read_text())["inputs"]["v4/episode_ratings.csv"]
    if digest(meta) != expected_hash:
        raise ValueError("SHA-256 metadata soal berbeda dari manifest exp04")
    cols = ["episode_id", "participant_id", "start_ms", "end_ms", "puzzle_set"]
    ep = labels.merge(read(meta, usecols=cols), on=cols[:2], how="left", validate="1:1")
    ep["difficulty"] = ep.puzzle_set.str.extract(r"^(easy|demo|medium|hard)")[0].replace("demo", "easy")
    ep["end_minutes"] = ep.start_minutes + (ep.end_ms - ep.start_ms) / 60000
    ep["code"] = ep.participant_id.map(codes)
    epcols = KEY + ["order_rank", "start_minutes", "end_minutes", "difficulty", "difficulty_rating", "y"]
    if ep[epcols].isna().any().any() or not ep.episode_id.str.fullmatch("[a-f0-9]{24}").all():
        raise ValueError("Metadata episode tidak lengkap atau ID episode tidak anonim")
    ep[epcols].sort_values(["code", "order_rank"]).to_csv(out / "episodes.csv", index=False)
    owners = ep.set_index("episode_id")

    def identify(frame):
        frame = frame.copy()
        frame["code"] = frame.participant_id.map(codes)
        frame["fold"] = frame.fold.map(codes)
        matches = (frame.code.eq(frame.fold) & frame.code.eq(frame.episode_id.map(owners.code))
                   & frame.y.eq(frame.episode_id.map(owners.y)))
        if not matches.fillna(False).all():
            raise ValueError("Pemilik episode, label atau fold outer tidak sesuai")
        return frame

    w = identify(read(source(0, "trackA_ens_outer_windows.csv")))
    windows_table(w, owners).to_csv(out / "windows_base.csv", index=False)
    pieces = []
    for track, name in [("A_ens", "trackA_ens"), ("B3", "trackB3")]:
        frame = read(source(0, name + "_outer_predictions.csv"))
        pieces.append(frame.assign(track=track, scheme="base", point="semua"))
    for i, scheme, unit, variant in [(1, "a", "k", "center"), (2, "b", "n", "recal"), (3, "c", "n", "recal")]:
        frame = read(source(i, f"outer_predictions_all_{unit}.csv.gz"))
        frame = frame[frame.variant.eq(variant) & frame[unit].gt(0)]
        pieces.append(frame.assign(scheme=scheme, point=unit + "=" + frame[unit].astype(str)))
    combo = read(source(4, "outer_predictions_combined.csv.gz"))
    pieces.append(combo.assign(scheme=combo.scheme.str.replace(r"[()]", "", regex=True)))
    pred = identify(pd.concat(pieces, ignore_index=True).query("policy == 'youden'"))
    pred = pred.join(owners[["start_minutes", "order_rank"]], on="episode_id")
    selected = [g[eligible(g, point)] for point, g in pred.groupby("point")]
    cols = KEY + ["fold"] + GROUP + ["prob", "threshold", "predicted"]
    pd.concat(selected)[cols].sort_values(GROUP + KEY).to_csv(out / "predictions.csv", index=False)
    shutil.copyfile(source(4, "summary_all_schemes.csv"), out / "summary.csv")
    source(4, "test_sets.csv")
    source(0, "metrics.csv")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "sources": sources,
                "policy": "youden", "variants": {"a": "center", "b": "recal", "c": "recal"},
                "exports": {p.name: digest(p) for p in sorted(out.glob("*.csv"))}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    if not (ROOT / "models/data/v4_self_reported_rating/episode_ratings.csv").is_file():
        raise SystemExit("Persiapan ulang memerlukan data asli Adaptive-IDE. Untuk simulasi, jalankan streamlit run app.py.")
    with tempfile.TemporaryDirectory(dir=APP) as tmp:
        staging = Path(tmp)
        prepare(staging)
        DATA.mkdir(exist_ok=True)
        (DATA / "verification.json").unlink(missing_ok=True)
        for path in staging.iterdir():
            path.replace(DATA / path.name)
    print("Empat CSV anonim dan manifest siap diverifikasi.")

