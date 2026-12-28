"""评估自动实例 mask 对 GT 实例的覆盖能力，不进行语义分类。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def match_instances(gt: np.ndarray, predicted_ids: np.ndarray, min_area: int = 500) -> list[dict]:
    if gt.shape != predicted_ids.shape:
        raise ValueError(f"尺寸不一致: {gt.shape} vs {predicted_ids.shape}")
    if min_area < 1:
        raise ValueError("min_area 必须 >= 1")
    ids, areas = np.unique(predicted_ids, return_counts=True)
    areas_by_id = {int(instance_id): int(area) for instance_id, area in zip(ids, areas) if instance_id != 0}
    rows = []
    for label in sorted({int(value) for value in np.unique(gt) if value not in (0, 255)}):
        components, _count = ndimage.label(gt == label)
        for instance_id, region in enumerate(ndimage.find_objects(components), 1):
            if region is None:
                continue
            target = components[region] == instance_id
            target_area = int(target.sum())
            if target_area < min_area:
                continue
            candidate_ids, intersections = np.unique(predicted_ids[region][target], return_counts=True)
            best_id, best_iou = 0, 0.0
            for candidate_id, intersection in zip(candidate_ids, intersections):
                if candidate_id == 0:
                    continue
                union = target_area + areas_by_id[int(candidate_id)] - int(intersection)
                score = float(intersection / union) if union else 0.0
                if score > best_iou:
                    best_id, best_iou = int(candidate_id), score
            rows.append({
                "label": int(label),
                "gt_area": target_area,
                "matched_prediction_id": best_id,
                "best_iou": best_iou,
            })
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0, "mean_best_iou": 0.0, "recall_at_0.5": 0.0, "recall_at_0.75": 0.0}
    scores = np.asarray([row["best_iou"] for row in rows], dtype=np.float64)
    return {
        "n": len(rows),
        "mean_best_iou": float(scores.mean()),
        "recall_at_0.5": float((scores >= 0.5).mean()),
        "recall_at_0.75": float((scores >= 0.75).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-instance-area", type=int, default=500)
    args = parser.parse_args()
    gt_paths = {path.stem: path for path in (args.gt / "masks").glob("*.png")}
    pred_paths = {path.stem: path for path in args.pred.glob("*.png")}
    if not gt_paths or set(gt_paths) != set(pred_paths):
        raise SystemExit("GT 与自动预测必须同名且一一对应")

    per_image = {}
    all_rows = []
    for stem in sorted(gt_paths):
        gt = np.asarray(Image.open(gt_paths[stem]).convert("L"), dtype=np.uint8)
        pred = np.asarray(Image.open(pred_paths[stem]), dtype=np.uint16)
        rows = match_instances(gt, pred, args.min_instance_area)
        all_rows.extend(rows)
        per_image[stem] = {
            **summarize(rows),
            "predicted_masks": int(len(np.unique(pred)) - (0 in pred)),
            "instances": rows,
        }
    labels = sorted({row["label"] for row in all_rows})
    payload = {
        "protocol": "class_agnostic_oracle_best_instance_match",
        "min_instance_area": args.min_instance_area,
        "n_images": len(per_image),
        "summary": summarize(all_rows),
        "predicted_masks": sum(row["predicted_masks"] for row in per_image.values()),
        "per_class": {str(label): summarize([row for row in all_rows if row["label"] == label]) for label in labels},
        "per_image": per_image,
        "note": "每个 GT 实例独立选择 IoU 最大的自动 mask；不是语义 mIoU、分类准确率或自动检测 mAP。",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("n_images", "summary", "predicted_masks", "per_class")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
