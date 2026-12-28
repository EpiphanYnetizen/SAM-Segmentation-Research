"""原始 SAM 的固定网格点自动分割补充实验。

输出实例编号的 16 位 PNG，不是 0..5 的语义类别 mask。指标由
evaluation/evaluate_automatic.py 单独计算，不能与 oracle-point 主表直接比较。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from sam_runtime import list_image_mask_pairs, load_sam


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--model-type", default="vit_b")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--min-instance-area", type=int, default=500)
    parser.add_argument("--limit", type=int, help="只处理前 N 张，用于 smoke test")
    args = parser.parse_args()
    if args.points_per_side < 1 or args.min_instance_area < 1:
        raise SystemExit("网格点数与最小实例面积必须 >= 1")

    from segment_anything import SamAutomaticMaskGenerator

    pairs = list_image_mask_pairs(args.data_dir)
    selected = pairs if args.limit is None else pairs[: args.limit]
    sam = load_sam(args.checkpoint, args.model_type, args.device)
    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        min_mask_region_area=args.min_instance_area,
        crop_n_layers=0,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    records = {}
    for index, (image_path, _mask_path) in enumerate(selected, 1):
        image = np.asarray(Image.open(image_path).convert("RGB"))
        results = generator.generate(image)
        results = [row for row in results if int(row["area"]) >= args.min_instance_area]
        results.sort(key=lambda row: (-int(row["area"]), -float(row["predicted_iou"])))
        if len(results) > 65535:
            raise RuntimeError(f"{image_path.name}: 自动实例超过 65535 个")
        instance_map = np.zeros(image.shape[:2], dtype=np.uint16)
        masks = []
        for instance_id, row in enumerate(results, 1):
            selected_mask = row["segmentation"].astype(bool)
            instance_map[selected_mask] = instance_id
            masks.append({
                "id": instance_id,
                "area": int(row["area"]),
                "predicted_iou": float(row["predicted_iou"]),
                "stability_score": float(row["stability_score"]),
                "bbox": [int(value) for value in row["bbox"]],
            })
        Image.fromarray(instance_map).save(args.out / f"{image_path.stem}.png")
        records[image_path.stem] = {"num_masks": len(masks), "masks": masks}
        print(f"自动分割 {index}/{len(selected)}: {image_path.name} | masks {len(masks)}", flush=True)

    manifest = {
        "protocol": "original_sam_fixed_grid_automatic",
        "data_dir": str(args.data_dir),
        "checkpoint": str(args.checkpoint),
        "points_per_side": args.points_per_side,
        "pred_iou_thresh": 0.86,
        "stability_score_thresh": 0.92,
        "crop_n_layers": 0,
        "min_instance_area": args.min_instance_area,
        "images": records,
    }
    (args.out.parent / f"{args.out.name}_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
