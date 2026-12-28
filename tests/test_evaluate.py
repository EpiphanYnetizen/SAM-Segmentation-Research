import json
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


def test_evaluate_writes_per_class_summary(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    gt_dir.mkdir()
    pred_dir.mkdir()
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[1:5, 1:5] = 1
    gt[7:10, 7:10] = 3
    pred = gt.copy()
    pred[1, 1] = 0
    Image.fromarray(gt).save(gt_dir / "a.png")
    Image.fromarray(pred).save(pred_dir / "a.png")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "evaluation/evaluate.py"),
            "--gt", str(gt_dir),
            "--pred", str(pred_dir),
            "--out", str(tmp_path / "metrics.json"),
            "--min-instance-area", "1",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert payload["per_class"]["1"]["n"] == 1
    assert payload["per_class"]["1"]["mIoU"] < 1
    assert payload["per_class"]["3"]["mIoU"] > 0.999
    assert "2" not in payload["per_class"]


def test_matrix_summary_writes_per_class_table(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "matrix" / "raw" / "public_test"
    metrics_dir.mkdir(parents=True)
    payload = {
        "n": 1,
        "summary": {"mIoU": 0.5, "meanDice": 0.6, "meanBoundaryF1": 0.4},
        "per_class": {
            "1": {"n": 1, "mIoU": 0.5, "meanDice": 0.6, "meanBoundaryF1": 0.4}
        },
    }
    (metrics_dir / "metrics.json").write_text(json.dumps(payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/summarize_matrix.py"),
            "--matrix-dir", str(tmp_path / "matrix"),
            "--out", str(tmp_path / "matrix/summary.md"),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )

    assert result.returncode == 0, result.stdout + result.stderr
    table = (tmp_path / "matrix/per_class.md").read_text(encoding="utf-8")
    assert "| 仅自采集 | 原始 SAM | 公开 test | meat | 1 | 0.500 | 0.600 | 0.400 |" in table
