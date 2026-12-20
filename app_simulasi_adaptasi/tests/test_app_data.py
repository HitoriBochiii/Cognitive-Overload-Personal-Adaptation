"""Uji data replay. Jalankan dari direktori aplikasi melalui unittest discover."""
import json
import re
import unittest

from prepare_data import DATA, ROOT, GROUP, read
from replay import load_tables


class ReplayDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes, cls.pred, cls.windows, _ = load_tables(DATA)
        cls.manifest = json.loads((DATA / "manifest.json").read_text())

    def test_privacy(self):
        path, = [ROOT / p for p in self.manifest["sources"] if p.endswith("/labels_used.csv")]
        if not path.is_file():
            self.skipTest("Pencocokan nama memerlukan daftar peserta asli.")
        names = read(path).participant_id.str.strip().str.casefold().unique()
        # Pemisah termasuk "_" pada ID gabungan. Potongan kata pada nama
        # kolom resmi dan jalur sumber tidak mengidentifikasi seorang peserta.
        identities = re.compile(r"(?<![^\W_])(?:" + "|".join(map(re.escape, names)) + r")(?![^\W_])")
        for file in DATA.rglob("*"):
            if file.is_file():
                content = file.read_text(encoding="utf-8").casefold()
                self.assertFalse(identities.search(content) or identities.search(file.name.casefold()),
                                 f"Identitas peserta terdeteksi di {file.name}")


    def test_outer_folds(self):
        self.assertEqual(set(self.episodes.code), {f"P{i:02d}" for i in range(1, 18)})
        owners = self.episodes.set_index("episode_id").code
        for rows in [self.pred, self.windows]:
            self.assertTrue(rows.code.eq(rows.episode_id.map(owners)).all())
        self.assertTrue(self.pred.code.eq(self.pred.fold).all())
        self.assertFalse(self.pred.duplicated(GROUP + ["episode_id"]).any())

    def test_adaptation_excluded(self):
        for (_, point, _), g in self.pred.groupby(GROUP):
            expected = self.episodes
            if point != "semua":
                params = dict(item.split("=") for item in point.split(","))
                if "k" in params:
                    expected = expected[expected.start_minutes >= int(params["k"])]
                if "n" in params:
                    expected = expected[expected.order_rank >= int(params["n"])]
            self.assertEqual(set(expected.episode_id), set(g.episode_id))

    def test_window_endpoints(self):
        end = self.windows.sort_values("minute").groupby("episode_id").tail(1).set_index("episode_id")
        base = self.pred.query("scheme == 'base' and track == 'A_ens'").set_index("episode_id")
        self.assertEqual(set(end.index), set(base.index))
        self.assertLess((end.prob - base.prob).abs().max(), 1e-9)


if __name__ == "__main__":
    unittest.main()

