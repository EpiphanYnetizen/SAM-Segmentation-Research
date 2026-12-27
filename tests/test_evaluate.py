import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def test_evaluate_rejects_extra_predictions(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    Image.fromarray(mask).save(gt_dir / "a.png")
    Image.fromarray(mask).save(pred_dir / "a.png")
    Image.fromarray(mask).save(pred_dir / "stale.png")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "evaluation/evaluate.py"),
            "--gt",
            str(gt_dir),
            "--pred",
            str(pred_dir),
            "--out",
            str(tmp_path / "metrics.json"),
            "--allow-missing",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )

    assert result.returncode != 0
    assert "stale" in result.stdout + result.stderr
