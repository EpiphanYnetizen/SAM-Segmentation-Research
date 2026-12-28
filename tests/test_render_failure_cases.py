from pathlib import Path

import numpy as np
from PIL import Image

from scripts.render_failure_cases import generate_failure_cases


def test_failure_cases_rank_worst_first_and_write_gallery(tmp_path: Path) -> None:
    gt_dir = tmp_path / "gt"
    pred_dir = tmp_path / "pred"
    (gt_dir / "images").mkdir(parents=True)
    (gt_dir / "masks").mkdir()
    pred_dir.mkdir()
    gt = np.zeros((12, 12), dtype=np.uint8)
    gt[2:8, 2:8] = 1
    for name, predicted in (("good", gt), ("bad", np.zeros_like(gt))):
        Image.fromarray(np.zeros((12, 12, 3), dtype=np.uint8)).save(
            gt_dir / "images" / f"{name}.jpg"
        )
        Image.fromarray(gt).save(gt_dir / "masks" / f"{name}.png")
        Image.fromarray(predicted).save(pred_dir / f"{name}.png")

    selected = generate_failure_cases(
        gt_dir, pred_dir, tmp_path / "out", limit=1, min_instance_area=1
    )

    assert selected[0]["file"] == "bad"
    assert (tmp_path / "out/contact_sheet.png").is_file()
    assert (tmp_path / "out/candidates.json").is_file()
    assert "未人工复核" in (tmp_path / "out/review.md").read_text(encoding="utf-8")
