"""Aplikasi lokal untuk membaca hasil simulasi adaptasi pengguna baru."""
from hashlib import sha256
from math import ceil, floor
from pathlib import Path
import json

import pandas as pd
import streamlit as st

from replay import load_tables, participant_metrics, comparison, scheme_deltas

DATA = Path(__file__).resolve().parent / "app_data"
SCHEMES = {"base": "Tanpa adaptasi", "a": "(a) Normalisasi personal", "b": "(b) Kalibrasi intersep",
           "c": "(c) Fine-tuning", "a+b": "(a)+(b) Normalisasi dan kalibrasi",
           "a+c": "(a)+(c) Normalisasi dan fine-tuning"}
# Warna seri grafik. Pasangan ini lolos cek buta warna (protan ΔE 9,9) dan kontras >= 3:1 di latar putih.
UMUM = "#00897b"
ADAPT = "#c4561d"
INK_MUTED = "#4b5d61"
RULE = "#b9c6c4"
GRID = "#edf1f0"
SHADE_K = "#f7dfae"
SHADE_N = "#cfe0ee"
FONT = "'Source Sans', 'Source Sans 3', 'Source Sans Pro', sans-serif"
# Format angka desimal dengan koma di sumbu dan tooltip Vega-Lite.
COMMA = "replace(format(datum.value, '.1f'), '.', ',')"
st.set_page_config(page_title="Simulasi adaptasi pengguna baru", layout="wide")


@st.cache_data(show_spinner=False)
def verified_tables(stamps):
    report = json.loads((DATA / "verification.json").read_text())
    manifest = json.loads((DATA / "manifest.json").read_text())
    if not report["passed"] or sha256((DATA / "manifest.json").read_bytes()).hexdigest() != report["manifest_sha256"]:
        raise ValueError("Gerbang verifikasi belum lulus untuk manifest ini.")
    if any(sha256((DATA / f).read_bytes()).hexdigest() != h for f, h in manifest["exports"].items()):
        raise ValueError("Gerbang verifikasi belum lulus.")
    return load_tables(DATA)


def fmt(value):
    return "—" if pd.isna(value) else f"{value:.3f}".replace(".", ",")


def table(frame):
    st.html('<div class="table-wrap">' + frame.to_html(index=False, border=0, na_rep="—", escape=True)
            + "</div>")


def chart_config():
    axis = {"labelColor": INK_MUTED, "titleColor": INK_MUTED, "gridColor": GRID, "domainColor": RULE,
            "tickColor": RULE, "labelFontSize": 12, "titleFontSize": 12, "titleFontWeight": 600,
            "labelFont": FONT, "titleFont": FONT}
    return {"font": FONT, "view": {"stroke": None}, "axis": axis,
            "legend": {"labelFont": FONT, "titleFont": FONT, "labelFontSize": 13, "labelColor": "#192e32"}}


# ---- Legenda ---------------------------------------------------------------

def swatch(kind, color):
    # st.html membuang <svg>, jadi simbol legenda digambar dengan CSS (kelas .sw-*).
    prop = {"band": "background", "diamond": "background", "circle": "background"}.get(kind, "border-color")
    return f'<i class="sw sw-{kind}" style="{prop}:{color}" aria-hidden="true"></i>'


def legend(items):
    st.html('<div class="chart-legend">' + "".join(
        f"<span>{swatch(kind, color)}{label}</span>" for kind, color, label in items) + "</div>")


# ---- Grafik ------------------------------------------------------------------

def timeline(windows, frame, k, n, scheme):
    base = windows.merge(frame[["episode_id", "order_rank"]], on="episode_id")
    base["soal"] = base.order_rank + 1
    scored = frame.dropna(subset="prob_new")
    x_max = ceil(max(frame.end_minutes.max(), base.minute.max()))
    x = {"field": "minute", "type": "quantitative", "title": "Menit sejak awal sesi pertama",
         "scale": {"domain": [0, x_max], "nice": False}, "axis": {"tickMinStep": 1, "grid": False}}
    y = {"field": "prob", "type": "quantitative", "title": "Probabilitas overload",
         "scale": {"domain": [0, 1]}, "axis": {"values": [0, 0.25, 0.5, 0.75, 1], "labelExpr": COMMA.replace(".1f", ".2f")}}
    tooltip = [{"field": "soal", "title": "Soal"}, {"field": "menit_txt", "title": "Menit"},
               {"field": "p_txt", "title": "Probabilitas"}]
    readable = [{"calculate": "replace(format(datum.minute, '.1f'), '.', ',')", "as": "menit_txt"},
                {"calculate": "replace(format(datum.prob, '.3f'), '.', ',')", "as": "p_txt"}]
    layers = []

    def layer(data, mark, enc, transform=None):
        spec = {"data": {"values": data}, "mark": mark, "encoding": enc}
        if transform:
            spec["transform"] = transform
        return spec

    def shade(intervals, color):
        layers.append(layer(intervals, {"type": "rect", "color": color, "opacity": 0.7},
                            {"x": dict(x, field="awal"), "x2": {"field": "akhir"}}))

    if k:
        shade([{"awal": 0, "akhir": k}], SHADE_K)
    if n:
        shade([{"awal": r.start_minutes, "akhir": r.end_minutes} for r in frame.itertuples() if r.order_rank < n],
              SHADE_N)
    starts = [{"minute": r.start_minutes, "soal": str(r.order_rank + 1)} for r in frame.itertuples()]
    layers.append(layer(starts, {"type": "rule", "color": RULE, "strokeDash": [2, 3]}, {"x": x}))
    # Nomor soal di atas tiap garis awal soal, supaya grafik bisa dicocokkan dengan tabel "Hasil per soal".
    layers.append(layer([dict(s, prob=1) for s in starts],
                        {"type": "text", "align": "left", "baseline": "top", "dx": 3, "dy": 2,
                         "fontSize": 11, "color": INK_MUTED},
                        {"x": x, "y": y, "text": {"field": "soal"}}))
    threshold = float(base.threshold_youden.iloc[0])
    layers.append(layer([{"prob": threshold}], {"type": "rule", "color": INK_MUTED, "strokeDash": [6, 4],
                                                "strokeWidth": 1.2}, {"y": y}))
    layers.append(layer([{"prob": threshold, "minute": x_max, "label": "ambang " + fmt(threshold)}],
                        {"type": "text", "align": "right", "baseline": "bottom", "dy": -3, "fontSize": 11,
                         "color": INK_MUTED},
                        {"x": x, "y": y, "text": {"field": "label"}}))
    layers.append(layer(base[["minute", "prob", "soal"]].to_dict("records"),
                        {"type": "line", "color": UMUM, "strokeWidth": 2, "interpolate": "monotone"},
                        {"x": x, "y": y, "detail": {"field": "soal", "type": "nominal"},
                         "order": {"field": "minute"}, "tooltip": tooltip}, readable))
    # Wajik dibuat lebih besar dari titik agar ujungnya tetap terlihat saat keduanya bertumpuk di akhir soal.
    for suffix, color, shape, size in [("base", UMUM, "diamond", 170), ("new", ADAPT, "circle", 70)]:
        if suffix == "new" and scheme == "base":
            continue
        points = [{"minute": r.end_minutes, "prob": getattr(r, "prob_" + suffix), "soal": r.order_rank + 1}
                  for r in (frame if suffix == "base" else scored).itertuples()]
        layers.append(layer(points, {"type": "point", "shape": shape, "filled": True, "size": size, "color": color,
                                     "stroke": "#ffffff", "strokeWidth": 1.5, "opacity": 1},
                            {"x": x, "y": y, "tooltip": tooltip}, readable))
    st.vega_lite_chart(spec={"height": 250, "layer": layers, "config": chart_config()},
                       width="stretch", theme=None)


def forest(s, points):
    lo = max(0.0, floor((s.auc_ci_lo.min() - 0.02) * 10) / 10)
    axis = {"type": "quantitative", "scale": {"domain": [lo, 1], "nice": False}, "title": "AUC",
            "axis": {"labelExpr": COMMA.replace(".1f", ".2f"), "tickCount": 8}}
    common = {"y": {"field": "point", "type": "ordinal", "sort": points, "title": None,
                    "axis": {"labelFontSize": 13, "labelPadding": 8, "ticks": False, "domain": False}},
              "yOffset": {"field": "jenis", "sort": ["Umum", "Adaptasi"]},
              "color": {"field": "jenis", "type": "nominal", "title": None,
                        "scale": {"domain": ["Umum", "Adaptasi"], "range": [UMUM, ADAPT]},
                        "legend": {"orient": "top", "direction": "horizontal", "symbolType": "circle"}}}
    tooltip = [{"field": "point", "title": "Titik"}, {"field": "jenis", "title": "Model"},
               {"field": "auc_txt", "title": "AUC"}, {"field": "ci_txt", "title": "CI 95%"}]
    readable = [{"calculate": "replace(format(datum.auc, '.3f'), '.', ',')", "as": "auc_txt"},
                {"calculate": "replace(format(datum.auc_ci_lo, '.3f'), '.', ',') + ' – ' + "
                              "replace(format(datum.auc_ci_hi, '.3f'), '.', ',')", "as": "ci_txt"}]
    layers = []
    if lo < 0.5:
        layers.append({"data": {"values": [{"auc": 0.5}]}, "mark": {"type": "rule", "color": RULE, "strokeDash": [4, 3]},
                       "encoding": {"x": dict(axis, field="auc")}})
        layers.append({"data": {"values": [{"auc": 0.5, "label": "tebakan acak"}]},
                       "mark": {"type": "text", "align": "left", "dx": 4, "baseline": "top", "fontSize": 11,
                                "color": INK_MUTED, "y": 0},
                       "encoding": {"x": dict(axis, field="auc"), "text": {"field": "label"}}})
    layers.append({"data": {"values": s.to_dict("records")}, "transform": readable, "encoding": common, "layer": [
        {"mark": {"type": "rule", "strokeWidth": 2}, "encoding": {"x": dict(axis, field="auc_ci_lo"),
                                                                 "x2": {"field": "auc_ci_hi"}, "tooltip": tooltip}},
        {"mark": {"type": "point", "filled": True, "size": 90, "stroke": "#ffffff", "strokeWidth": 1.5,
                  "opacity": 1}, "encoding": {"x": dict(axis, field="auc"), "tooltip": tooltip}}]})
    st.vega_lite_chart(spec={"height": max(140, len(points) * 46), "layer": layers, "config": chart_config()},
                       width="stretch", theme=None)


def signed(value):
    return "—" if pd.isna(value) else f"{value:+.3f}".replace(".", ",").replace("-", "−")


OVERVIEW_METRICS = {"auc": "AUC gabungan", "balanced_accuracy": "BalAcc", "within_person_auc": "AUC dalam-peserta"}
SAME = 5e-4  # selisih di bawah ini dianggap sama (angka tampil dibulatkan tiga desimal)


def overview_chart(d, metric):
    order = [SCHEMES[s] for s in SCHEMES if s != "base"]
    data = [{"skema": SCHEMES[r.scheme], "titik": r.point, "delta": getattr(r, "delta_" + metric),
             "umum": fmt(getattr(r, metric + "_base")), "adaptasi": fmt(getattr(r, metric + "_new")),
             "selisih": signed(getattr(r, "delta_" + metric))} for r in d.itertuples()]
    medians = [{"skema": SCHEMES[s], "delta": g["delta_" + metric].median()} for s, g in d.groupby("scheme")]
    # Rentang mengikuti data (kelipatan 0,05) tapi selalu memuat nol dan sedikit ruang di kedua sisinya.
    lo = min(-0.05, floor(d["delta_" + metric].min() * 20) / 20)
    hi = max(0.05, ceil(d["delta_" + metric].max() * 20) / 20)
    x = {"field": "delta", "type": "quantitative", "title": "Selisih terhadap model umum (adaptasi − umum)",
         "scale": {"domain": [lo, hi], "nice": False},
         "axis": {"labelExpr": "replace(replace(format(datum.value, '+.2f'), '.', ','), '-', '−')", "tickCount": 9}}
    y = {"field": "skema", "type": "nominal", "sort": order, "title": None,
         "axis": {"labelFontSize": 13, "labelPadding": 10, "ticks": False, "domain": False, "labelLimit": 260}}
    tooltip = [{"field": "skema", "title": "Skema"}, {"field": "titik", "title": "Titik"},
               {"field": "umum", "title": "Umum"}, {"field": "adaptasi", "title": "Adaptasi"},
               {"field": "selisih", "title": "Selisih"}]
    layers = [
        {"data": {"values": [{"delta": 0}]}, "mark": {"type": "rule", "color": INK_MUTED, "strokeWidth": 1.2},
         "encoding": {"x": x}},
        {"data": {"values": [{"delta": 0, "label": "sama dengan model umum"}]},
         "mark": {"type": "text", "align": "left", "dx": 5, "baseline": "top", "y": 0, "fontSize": 11,
                  "color": INK_MUTED}, "encoding": {"x": x, "text": {"field": "label"}}},
        {"data": {"values": data}, "mark": {"type": "point", "filled": True, "size": 85, "color": ADAPT,
                                            "opacity": 0.85, "stroke": "#ffffff", "strokeWidth": 1.2},
         "encoding": {"x": x, "y": y, "tooltip": tooltip}},
        {"data": {"values": medians}, "mark": {"type": "tick", "color": "#192e32", "thickness": 2.5, "size": 26},
         "encoding": {"x": x, "y": y}},
    ]
    st.vega_lite_chart(spec={"height": 5 * 52, "layer": layers, "config": chart_config()}, width="stretch",
                       theme=None)


def overview_table(d, metric):
    col = "delta_" + metric
    rows = []
    for s in [s for s in SCHEMES if s != "base"]:
        g = d[d.scheme.eq(s)]
        if g.empty:
            continue
        best, worst = g.loc[g[col].idxmax()], g.loc[g[col].idxmin()]
        rows.append({"Skema": SCHEMES[s], "Titik diuji": len(g),
                     "Lebih baik dari umum": f"{int((g[col] > SAME).sum())} dari {len(g)}",
                     "Median selisih": signed(g[col].median()),
                     "Selisih terbaik": f"{signed(best[col])} ({best.point})",
                     "Selisih terburuk": f"{signed(worst[col])} ({worst.point})"})
    table(pd.DataFrame(rows))


# ---- Tampilan ----------------------------------------------------------------

METRICS = [("auc", "AUC dalam-peserta", True), ("correct", "Prediksi benar / dinilai", True),
           ("prob_overload", "Rerata p pada soal overload", True),
           ("prob_nonoverload", "Rerata p pada soal non-overload", False)]


def change(before, after, higher_is_better, whole):
    """Kalimat singkat arah perubahan umum → adaptasi, tidak hanya bergantung pada warna."""
    if pd.isna(before) or pd.isna(after):
        return ""
    diff = after - before
    if abs(diff) < (0.5 if whole else 5e-4):
        return ":gray[tidak berubah]"
    amount = f"{abs(int(diff))} soal" if whole else fmt(abs(diff))
    better = (diff > 0) == higher_is_better
    word = ("▲ naik " if diff > 0 else "▼ turun ") + amount
    return f":{'green' if better else 'red'}[{word}, {'lebih baik' if better else 'lebih buruk'}]"


def participant_view(code, track, scheme, point, k, n, ep, pred, windows):
    frame = comparison(ep[ep.code.eq(code)], pred[pred.code.eq(code)], track, scheme, point)
    scored = frame.dropna(subset="prob_new")
    st.subheader(f"Peserta {code}: {SCHEMES[scheme]}")
    if scheme != "base":
        st.caption("Pada setiap kartu, angka kiri berasal dari model umum dan angka kanan dari model setelah adaptasi.")
    score = {side: participant_metrics(scored.y, scored["prob_" + side], scored["predicted_" + side])
             for side in ("base", "new")}
    cols = st.columns(4)
    for col, (key, label, higher) in zip(cols, METRICS):
        def value(side):
            return f"{score[side][key]} / {len(scored)}" if key == "correct" else fmt(score[side][key])
        with col.container(border=True, key=f"metric_{key}"):
            st.caption(label)
            st.markdown(f"**{value('base')}**" + (f" → **{value('new')}**" if scheme != "base" else ""))
            if scheme != "base" and not scored.empty:
                st.caption(change(score["base"][key], score["new"][key], higher, key == "correct") or " ")
    if scored.empty:
        st.info("Semua soal digunakan untuk adaptasi. Tidak ada episode uji untuk menghitung metrik.")
    elif pd.isna(score["base"]["auc"]):
        st.info("AUC tidak dapat dihitung: peserta tidak memiliki soal overload dan non-overload pada himpunan uji.")

    st.markdown("#### Skor overload sepanjang sesi")
    name = track.replace("_", "-")
    items = [("line", UMUM, "Skor berjalan A-ens"), ("diamond", UMUM, f"Akhir soal, model umum {name}")]
    if scheme != "base":
        items.append(("circle", ADAPT, f"Akhir soal, model adaptasi {name}"))
    items += [("dash", INK_MUTED, "Ambang Youden A-ens"), ("dot", INK_MUTED, "Awal soal (angka = nomor soal)")]
    if k:
        items.append(("band", SHADE_K, f"Menit normalisasi (0–{k})"))
    if n:
        items.append(("band", SHADE_N, "Soal berlabel untuk adaptasi"))
    legend(items)
    timeline(windows[windows.code.eq(code)], frame, k, n, scheme)
    note = ("Skor berjalan adalah rerata separuh skor tertinggi dari awal soal sampai window tersebut, "
            "sehingga titik akhirnya sama dengan prediksi episode model umum A-ens.")
    if track == "B3":
        note += " Garis dan ambang tetap memakai A-ens karena sumber B3 hanya menyediakan prediksi per episode."
    st.caption(note)

    st.markdown("#### Hasil per soal")
    result = pd.DataFrame({"Soal": frame.order_rank + 1, "Kesulitan": frame.difficulty,
                           "Rating": frame.difficulty_rating, "Label": frame.y.map({1: "Overload", 0: "Non-overload"}),
                           "Status": frame.prob_new.notna().map({True: "Dinilai", False: "Data adaptasi"})})
    for side, title in [("base", "umum"), ("new", "adaptasi")]:
        if side == "new" and scheme == "base":
            continue
        result["p " + title] = frame["prob_" + side].map(fmt)
        result["Ambang " + title] = frame["threshold_" + side].map(fmt)
        result["Prediksi " + title] = frame["predicted_" + side].map({1: "Overload", 0: "Non-overload"}).fillna("—")
    table(result)
    st.caption("Metrik kedua model dihitung pada soal berstatus Dinilai. Sumber prediksi episode dan ambang per fold tercatat di manifest.json.")


def summary_view(summary, track):
    st.subheader("Ringkasan seluruh peserta")
    st.markdown("#### Perbandingan semua skema")
    metric = st.radio("Metrik perbandingan", list(OVERVIEW_METRICS), format_func=OVERVIEW_METRICS.get,
                      horizontal=True, key="overview_metric")
    d = scheme_deltas(summary, track)
    legend([("circle", ADAPT, "Satu titik (nilai k, n, atau kombinasinya)"),
            ("tick", "#192e32", "Median skema"), ("solid", INK_MUTED, "Sama dengan model umum")])
    overview_chart(d, metric)
    st.caption("Selisih dihitung di titik yang sama, sehingga model umum dan model adaptasi dinilai pada episode "
               "uji yang sama. Nilai positif berarti adaptasi lebih baik. Berkas resmi tidak menyediakan selang "
               "kepercayaan untuk selisih, jadi grafik ini tidak menunjukkan signifikansi.")
    overview_table(d, metric)

    st.markdown("#### Detail per skema")
    scheme = st.selectbox("Skema ringkasan", list(SCHEMES)[1:], format_func=SCHEMES.get, key="summary_scheme",
                          width=380)
    rows = summary[summary.track.eq(track)]
    new = rows[rows.scheme.str.replace(r"[()]", "", regex=True).eq(scheme) & ~rows.model.str.endswith(" baseline")]
    base = rows[rows.model.str.endswith(" baseline") & rows.point.isin(new.point)]
    s = pd.concat([base.assign(jenis="Umum"), new.assign(jenis="Adaptasi")], ignore_index=True)
    st.markdown("##### AUC gabungan dan selang kepercayaan 95%")
    forest(s, new.point.tolist())
    st.caption("Titik menunjukkan AUC dan garis mendatar menunjukkan selang bootstrap 95% per peserta. "
               "Setiap pasangan umum dan adaptasi memakai episode uji yang sama.")
    s = s.sort_values(["point", "jenis"], ascending=[True, False])
    result = pd.DataFrame({"Titik": s.point, "Model": s.jenis, "Episode uji": s.episodes, "Peserta": s.participants})
    for col, prefix, label in [("auc", "auc", "AUC"), ("balanced_accuracy", "balacc", "BalAcc")]:
        result[label] = s[col].map(fmt)
        result["CI 95% " + label] = s[prefix + "_ci_lo"].map(fmt) + " – " + s[prefix + "_ci_hi"].map(fmt)
    result["AUC dalam-peserta"] = s.within_person_auc.map(fmt)
    table(result)
    st.caption("Sumber: summary_all_schemes.csv, exp04. Berkas resmi menyediakan CI untuk AUC gabungan dan BalAcc.")


try:
    ep, pred, windows, summary = verified_tables(tuple(p.stat().st_mtime_ns for p in sorted(DATA.iterdir())))
except (FileNotFoundError, KeyError, ValueError):
    st.error("Data belum siap. Jalankan prepare_data.py dan verify_data.py dari folder aplikasi.")
    st.stop()

st.html("""<style>
.block-container {padding-top:2rem; padding-bottom:3rem; max-width:1320px}
.intro {color:#4b5d61; max-width:72ch; margin:-.4rem 0 .4rem; line-height:1.55}
/* Baris pengaturan peserta di atas isi tab "Per peserta". */
.st-key-controls {background:#f3f6f5; border:1px solid #d5dfdd; border-radius:.3rem; padding:.85rem 1rem 1rem; margin:.25rem 0 .75rem}
.st-key-controls [data-baseweb="select"] > div, .st-key-controls [data-testid="stSelectbox"] [role="group"] {background:#ffffff}
/* Kartu metrik: angka besar dan rata digit; angka model umum diredam agar hasil adaptasi terbaca lebih dulu. */
[class*="st-key-metric_"] p strong {font-size:1.5rem; font-weight:600; font-variant-numeric:tabular-nums; letter-spacing:-.01em}
[class*="st-key-metric_"] p strong:first-child:not(:last-child) {color:#6a7b7e; font-weight:500}
[class*="st-key-metric_"] [data-testid="stCaptionContainer"] p {font-size:.85rem}
.chart-legend {display:flex; flex-wrap:wrap; gap:.3rem 1.3rem; font-size:.875rem; color:#34494d; margin:.1rem 0 .2rem}
.chart-legend span {display:inline-flex; align-items:center; gap:.4rem; white-space:nowrap}
.sw {display:inline-block; flex:none; width:22px; height:0; box-sizing:border-box}
.sw-line {border-top:2px solid}
.sw-dash {border-top:1.5px dashed}
.sw-dot {width:0; height:14px; margin:0 10px; border-left:1.5px dotted}
.sw-diamond {width:9px; height:9px; margin:0 6.5px; transform:rotate(45deg); box-shadow:0 0 0 1px #fff}
.sw-circle {width:10px; height:10px; margin:0 6px; border-radius:50%; box-shadow:0 0 0 1px #fff}
.sw-band {height:12px; border-radius:2px}
.sw-tick {width:0; height:14px; margin:0 10px; border-left:2.5px solid}
.sw-solid {width:0; height:14px; margin:0 10px; border-left:1.2px solid}
.table-wrap {overflow:auto; max-height:29rem; border:1px solid #d5dfdd; border-radius:.3rem}
.table-wrap table {border-collapse:collapse; width:100%; font-size:.9rem; font-variant-numeric:tabular-nums}
.table-wrap th,.table-wrap td {text-align:left; padding:.5rem .75rem; border-bottom:1px solid #e6eceb; white-space:nowrap}
.table-wrap th {background:#f3f6f5; color:#192e32; font-weight:600; position:sticky; top:0; border-bottom-color:#d5dfdd}
.table-wrap tr:last-child td {border-bottom:0}
.table-wrap tbody tr:hover td {background:#f7faf9}
</style>""")
# Tanpa sidebar: track (berlaku untuk kedua tab) di samping judul, pengaturan peserta di dalam tab-nya sendiri.
head, side = st.columns([3, 1], vertical_alignment="bottom", gap="large")
with head:
    st.title("Simulasi adaptasi pengguna baru")
    st.html('<p class="intro">Memutar ulang prediksi outer-fold LOPO dari 17 peserta dan 126 episode untuk '
            'membandingkan model umum dengan model yang sudah diadaptasi ke tiap peserta.</p>')
with side:
    track = st.radio("Track model", ["A_ens", "B3"], format_func=lambda t: t.replace("_", "-"), horizontal=True)
    st.caption("Berlaku untuk kedua tab.")
person_tab, all_tab = st.tabs(["Per peserta", "Ringkasan semua"])
with person_tab:
    with st.container(key="controls"):
        cols = iter(st.columns([0.8, 2.2, 1.1, 1.1], vertical_alignment="bottom"))
        with next(cols):
            code = st.selectbox("Peserta", sorted(ep.code.unique()))
        with next(cols):
            scheme = st.selectbox("Skema peserta", list(SCHEMES), format_func=SCHEMES.get)
        k = n = 0
        if scheme in {"a", "a+b", "a+c"}:
            with next(cols):
                k = st.selectbox("Menit normalisasi (k)", [1, 2, 3, 5])
        if scheme in {"b", "c", "a+b", "a+c"}:
            with next(cols):
                n = st.selectbox("Soal awal berlabel (n)", [1, 2, 3])
    point = ",".join(([f"k={k}"] if k else []) + ([f"n={n}"] if n else [])) or "semua"
    participant_view(code, track, scheme, point, k, n, ep, pred, windows)
with all_tab:
    summary_view(summary, track)
