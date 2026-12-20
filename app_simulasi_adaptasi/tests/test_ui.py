"""Uji widget dan hasil render Streamlit memakai API AppTest."""
import json
import re
import unittest

import pandas as pd

from streamlit.testing.v1 import AppTest

from prepare_data import APP, DATA, ROOT, read
from replay import load_tables


class ReplayUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ep, cls.pred, _, cls.summary = load_tables(DATA)
        manifest = json.loads((DATA / "manifest.json").read_text())
        people, = [ROOT / p for p in manifest["sources"] if p.endswith("/per_participant_all_schemes.csv")]
        cls.people = read(people if people.is_file() else APP / "tests/metrics_p01.csv")

    def setUp(self):
        self.at = AppTest.from_file(str(APP / "app.py"), default_timeout=15).run()
        self.assertFalse(self.at.exception)

    def choose(self, label, value):
        widget, = [w for w in [*self.at.selectbox, *self.at.radio] if w.label == label]
        widget.set_value(value).run()
        self.assertFalse(self.at.exception)

    def tables(self):
        return [node.proto.body for node in self.at.get("html") if "<table" in node.proto.body]

    def test_controls_and_scored_rows(self):
        self.assertEqual(self.tables()[0].count("<td>Dinilai</td>"), 10)
        self.choose("Skema peserta", "a")
        self.choose("Menit normalisasi (k)", 3)
        self.assertEqual(self.tables()[0].count("<td>Data adaptasi</td>"), 3)
        self.choose("Skema peserta", "b")
        self.choose("Soal awal berlabel (n)", 2)
        self.assertEqual(self.tables()[0].count("<td>Data adaptasi</td>"), 2)
        self.assertNotIn("Menit normalisasi (k)", [w.label for w in self.at.selectbox])
        self.choose("Skema peserta", "a+c")
        self.choose("Menit normalisasi (k)", 2)
        self.choose("Soal awal berlabel (n)", 3)
        self.assertEqual(self.tables()[0].count("<td>Data adaptasi</td>"), 3)

    def test_track_and_metrics(self):
        self.choose("Skema peserta", "b")
        self.choose("Soal awal berlabel (n)", 2)
        for track in ["A_ens", "B3"]:
            self.choose("Track model", track)
            official = self.people.query("code == 'P01' and scheme == '(b)' and point == 'n=2' and track == @track").iloc[0]
            cards = [m.value for m in self.at.markdown]
            def card(base, new):
                return f"**{base}** → **{new}**"
            self.assertIn(card(f"{official.correct_base} / 8", f"{official.correct_new} / 8"), cards)
            for metric in ["auc", "prob_nonoverload", "prob_overload"]:
                values = [f"{official[metric + '_' + side]:.3f}".replace(".", ",") for side in ["base", "new"]]
                self.assertIn(card(*values), cards)

    def test_single_class_and_empty_subset(self):
        code = next(code for code, g in self.ep.groupby("code") if g.y.nunique() == 1)
        self.choose("Peserta", code)
        self.assertIn("AUC tidak dapat dihitung", self.at.info[0].value)
        self.choose("Peserta", "P10")
        self.choose("Skema peserta", "c")
        self.choose("Soal awal berlabel (n)", 3)
        self.assertIn("Tidak ada episode uji", self.at.info[0].value)

    def test_summary_table(self):
        def number(x):
            return f"{x:.3f}".replace(".", ",")

        for track in ["A_ens", "B3"]:
            self.choose("Track model", track)
            rows = self.summary[self.summary.track == track]
            for scheme in ["a", "b", "c", "a+b", "a+c"]:
                self.choose("Skema ringkasan", scheme)
                html, = [t for t in self.tables() if "CI 95% BalAcc" in t]
                new = rows[(rows.scheme.str.replace(r"[()]", "", regex=True) == scheme)
                           & ~rows.model.str.endswith(" baseline")]
                base = rows[rows.point.isin(new.point) & rows.model.str.endswith(" baseline")]
                for kind, data in [("Umum", base), ("Adaptasi", new)]:
                    for r in data.itertuples():
                        expected = [r.point, kind, str(r.episodes), str(r.participants), number(r.auc),
                                    f"{number(r.auc_ci_lo)} – {number(r.auc_ci_hi)}", number(r.balanced_accuracy),
                                    f"{number(r.balacc_ci_lo)} – {number(r.balacc_ci_hi)}", number(r.within_person_auc)]
                        cells = "".join(f"<td>{v}</td>" for v in expected)
                        self.assertIn(cells, re.sub(r">\s+<", "><", html))

    def test_scheme_overview(self):
        """Selisih berpasangan adaptasi − umum di titik yang sama, dihitung ulang langsung dari summary."""
        def signed(x):
            return f"{x:+.3f}".replace(".", ",").replace("-", "−")

        labels = {"a": "(a) Normalisasi personal", "b": "(b) Kalibrasi intersep", "c": "(c) Fine-tuning",
                  "a+b": "(a)+(b) Normalisasi dan kalibrasi", "a+c": "(a)+(c) Normalisasi dan fine-tuning"}
        for track in ["A_ens", "B3"]:
            self.choose("Track model", track)
            rows = self.summary[self.summary.track == track]
            base = rows[rows.model.str.endswith(" baseline")].set_index("point")
            new = rows[~rows.model.str.endswith(" baseline")]
            self.assertEqual(len(new), 34)
            for metric in ["auc", "balanced_accuracy", "within_person_auc"]:
                self.choose("Metrik perbandingan", metric)
                html, = [t for t in self.tables() if "Median selisih" in t]
                html = re.sub(r">\s+<", "><", html)
                for scheme, label in labels.items():
                    g = new[new.scheme.str.replace(r"[()]", "", regex=True) == scheme]
                    delta = g[metric].values - base.loc[g.point, metric].values
                    self.assertTrue((g.episodes.values == base.loc[g.point, "episodes"].values).all())
                    better = int((delta > 5e-4).sum())
                    cells = (f"<td>{label}</td><td>{len(g)}</td><td>{better} dari {len(g)}</td>"
                             f"<td>{signed(float(pd.Series(delta).median()))}</td>")
                    self.assertIn(cells, html)

    def test_rendered_privacy(self):
        if "participant_id" not in self.people:
            self.skipTest("Pencocokan nama memerlukan daftar peserta asli.")
        names = self.people.participant_id.str.strip().str.casefold().unique()
        identities = re.compile(r"(?<![^\W_])(?:" + "|".join(map(re.escape, names)) + r")(?![^\W_])")
        for i, code in enumerate(sorted(self.ep.code.unique())):
            self.choose("Peserta", code)
            self.choose("Track model", ["A_ens", "B3"][i % 2])
            self.choose("Skema peserta", ["base", "a", "b", "c", "a+b", "a+c"][i % 6])
            self.choose("Skema ringkasan", ["a", "b", "c", "a+b", "a+c"][i % 5])
            for node in self.at:
                proto = getattr(node, "proto", None)
                if proto is not None:
                    self.assertFalse(identities.search(str(proto).casefold()), "Identitas muncul di tampilan " + code)


if __name__ == "__main__":
    unittest.main()

