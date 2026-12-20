"""Bangun notebook mandiri J3: kode B8 (cell 3 & 5 notebook B8 exp02, tanpa perubahan) + src J3."""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[2]
B8_NB = ROOT / "models/batch-08/exp02_nested_main/EyeHeartCognitiveLoad.ipynb"

SETUP = """import sys
from pathlib import Path

cwd = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in [cwd, *cwd.parents] if (p / 'analysis_sessions/dataset_fusion/output').exists()), cwd)
DATASET_ROOT = PROJECT_ROOT / 'analysis_sessions/dataset_fusion/output'
EXP_ROOT = PROJECT_ROOT / 'models/batch-10/exp03_personal_adaptation'
EXP00_DIR = EXP_ROOT / 'exp00_baseline_repro/outputs/nested_round3_20261201T141423Z_05fe301a'   # baseline resmi J3
REFERENCE_DIR = PROJECT_ROOT / 'models/batch-08/exp01_reference/outputs/reference_20261127T031942Z_2fb708e7'
OUTPUT_ROOT = EXP_ROOT / '{name}/outputs'
print('PROJECT_ROOT:', PROJECT_ROOT)
"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def build(name, title, src_file, force=False):
    b8 = json.loads(B8_NB.read_text(encoding="utf-8"))
    common = "".join(b8["cells"][3]["source"])
    engine = "".join(b8["cells"][5]["source"])
    cells = [md(f"# {title}\n\nNotebook mandiri hasil `tools/build_notebooks.py`. Kernel: `adaptive-b9` "
                "(Python 3.14, scikit-learn 1.7.2). Desain: `skripsi/Alif/DESAIN_SIMULASI.md`.\n"),
             code(SETUP.replace("{name}", name)),
             md("## Kode bersama Batch 08 · `b8_common.py` (tanpa perubahan)\n"), code(common),
             md("## Kode bersama Batch 08 · `b8_engine.py` (tanpa perubahan)\n"), code(engine),
             md("## Kode bersama J3 · `src/j3_common.py`\n"), code((EXP / "src/j3_common.py").read_text(encoding="utf-8")),
             *[c for f in (src_file if isinstance(src_file, tuple) else (src_file,))
               for c in (md(f"## Eksperimen · `src/{f}`\n"), code((EXP / "src" / f).read_text(encoding="utf-8")))],
             md("## Jalankan dan simpan output\n"),
             code("RUN_DIR = run(DATASET_ROOT, OUTPUT_ROOT, EXP00_DIR, REFERENCE_DIR)\nprint('Output:', RUN_DIR)\n")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "adaptive-b9", "display_name": "Python 3.14 (batch-09)",
                                                      "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = EXP / name / "EyeHeartCognitiveLoad.ipynb"
    if path.exists() and not force and any(c.get("outputs") for c in json.loads(path.read_text(encoding="utf-8"))["cells"]):
        print("LEWATI (sudah dieksekusi; pakai --force untuk menimpa):", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("notebook:", path)


NOTEBOOKS = {
    "exp01_norm_k": ("Batch 10 · Exp03 (J3) · Exp01 · Skema (a) normalisasi personal k menit", "exp01_norm_k.py"),
    "exp02_calib_n": ("Batch 10 · Exp03 (J3) · Exp02 · Skema (b) kalibrasi intercept n soal", "exp02_calib_n.py"),
    "exp03_finetune_n": ("Batch 10 · Exp03 (J3) · Exp03 · Skema (c) fine-tune warm-start n soal", "exp03_finetune_n.py"),
    "exp04_combined": ("Batch 10 · Exp03 (J3) · Exp04 · Skema (d) kombinasi + analisis per peserta & urutan soal",
                       ("exp02_calib_n.py", "exp03_finetune_n.py", "exp04_combined.py")),
}

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not names:
        sys.exit("Sebutkan nama notebook, mis.: python tools/build_notebooks.py exp04_combined  (opsi: --force)")
    for n in names:
        build(n, *NOTEBOOKS[n], force="--force" in sys.argv)
