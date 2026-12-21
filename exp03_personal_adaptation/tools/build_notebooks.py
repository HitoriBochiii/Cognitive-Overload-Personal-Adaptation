"""Bangun notebook mandiri Tahap 2: kode model dasar (Tahap 1) + kode adaptasi dari folder src/."""
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
SRC = EXP / "src"

SETUP = """import sys
from pathlib import Path

cwd = Path.cwd().resolve()
PROJECT_ROOT = next((p for p in [cwd, *cwd.parents] if (p / 'analysis_sessions/dataset_fusion/output').exists()), cwd)
DATASET_ROOT = PROJECT_ROOT / 'analysis_sessions/dataset_fusion/output'
# Folder Tahap 1 (model dasar) dan Tahap 2 (adaptasi) di proyek Adaptive-IDE.
TAHAP1_DIR = PROJECT_ROOT / 'models/batch-08'
TAHAP2_DIR = PROJECT_ROOT / 'models/batch-10/exp03_personal_adaptation'
EXP00_DIR = TAHAP2_DIR / 'exp00_baseline_repro/outputs/nested_round3_20261201T141423Z_05fe301a'   # prediksi resmi model dasar
REFERENCE_DIR = TAHAP1_DIR / 'exp01_reference/outputs/reference_20261127T031942Z_2fb708e7'
OUTPUT_ROOT = TAHAP2_DIR / '{name}/outputs'
print('PROJECT_ROOT:', PROJECT_ROOT)
"""


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def src(name):
    return (SRC / name).read_text(encoding="utf-8")


def build(name, title, src_file, force=False):
    cells = [md(f"# {title}\n\nNotebook mandiri hasil `tools/build_notebooks.py` (Python 3.14, scikit-learn 1.7.2). "
                "Desain: `skripsi/Alif/DESAIN_SIMULASI.md`.\n"),
             code(SETUP.replace("{name}", name)),
             md("## Kode bersama model dasar (Tahap 1) · `src/model_dasar_common.py`\n"), code(src("model_dasar_common.py")),
             md("## Kode bersama model dasar (Tahap 1) · `src/model_dasar_engine.py`\n"), code(src("model_dasar_engine.py")),
             md("## Kode bersama adaptasi (Tahap 2) · `src/adaptasi_common.py`\n"), code(src("adaptasi_common.py")),
             *[c for f in (src_file if isinstance(src_file, tuple) else (src_file,))
               for c in (md(f"## Eksperimen · `src/{f}`\n"), code(src(f)))],
             md("## Jalankan dan simpan output\n"),
             code("RUN_DIR = run(DATASET_ROOT, OUTPUT_ROOT, EXP00_DIR, REFERENCE_DIR)\nprint('Output:', RUN_DIR)\n")]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "adaptive-b9", "display_name": "Python 3.14",
                                                      "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path = EXP / name / "EyeHeartCognitiveLoad.ipynb"
    if path.exists() and not force and any(c.get("outputs") for c in json.loads(path.read_text(encoding="utf-8"))["cells"]):
        print("LEWATI (sudah dieksekusi; pakai --force untuk menimpa):", path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("notebook:", path)


NOTEBOOKS = {
    "exp01_norm_k": ("Tahap 2 · Exp01 · Skema (a) normalisasi personal k menit", "exp01_norm_k.py"),
    "exp02_calib_n": ("Tahap 2 · Exp02 · Skema (b) kalibrasi intercept n soal", "exp02_calib_n.py"),
    "exp03_finetune_n": ("Tahap 2 · Exp03 · Skema (c) fine-tune warm-start n soal", "exp03_finetune_n.py"),
    "exp04_combined": ("Tahap 2 · Exp04 · Skema (d) kombinasi + analisis per peserta & urutan soal",
                       ("exp02_calib_n.py", "exp03_finetune_n.py", "exp04_combined.py")),
}

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not names:
        sys.exit("Sebutkan nama notebook, mis.: python tools/build_notebooks.py exp04_combined  (opsi: --force)")
    for n in names:
        build(n, *NOTEBOOKS[n], force="--force" in sys.argv)
