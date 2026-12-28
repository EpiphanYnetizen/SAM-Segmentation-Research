"""按同名 mask 评估 GT 与预测。

匹配数必须大于 0，否则直接报错退出，避免生成 n=0 的“全零指标”被误读。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from .metrics import compute_per_class_metrics, filter_small_components, mean_metrics
except ImportError:
    from metrics import compute_per_class_metrics, filter_small_components, mean_metrics


def find_masks(root: Path, role: str) -> dict[str, Path]:
    if not root.is_dir():
        raise SystemExit(f"{role} 目录不存在: {root}")
    masks_dir = root / "masks"
    files = sorted((masks_dir if masks_dir.is_dir() else root).glob("*.png"))
    if not files:
        raise SystemExit(f"{role} 目录里没有 PNG mask: {masks_dir if masks_dir.is_dir() else root}")
    return {p.stem: p for p in files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, default=Path("data/splits/val"))
    parser.add_argument("--pred", type=Path, default=Path("outputs/zero_shot"))
    parser.add_argument("--out", type=Path, default=Path("outputs/zero_shot_metrics.json"))
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="允许 GT 缺少对应预测并跳过；仅用于排查，正式结果不要使用",
    )
    parser.add_argument(
        "--min-instance-area",
        type=int,
        default=500,
        help="GT 与提示使用同一面积过滤规则；默认 500，设 1 表示不过滤",
    )
    args = parser.parse_args()
    if args.min_instance_area < 1:
        raise SystemExit("--min-instance-area 必须 >= 1")

    gt_map = find_masks(args.gt, "GT")
    pred_map = find_masks(args.pred, "预测")
    common = sorted(set(gt_map) & set(pred_map))
    missing = sorted(set(gt_map) - set(pred_map))
    extra = sorted(set(pred_map) - set(gt_map))
    if not common:
        raise SystemExit(
            "GT 与预测没有任何同名 mask，无法评测。\n"
            f"  GT 示例: {', '.join(sorted(gt_map)[:5])}\n"
            f"  预测示例: {', '.join(sorted(pred_map)[:5])}\n"
            "检查 --pred 是否指向 outputs/<run>（直接含 PNG），以及文件名是否与 GT 一致。"
        )
    if missing and not args.allow_missing:
        raise SystemExit(
            f"{len(missing)} 张 GT 没有对应预测，评测会不完整。\n"
            f"  缺失示例: {', '.join(missing[:10])}\n"
            "请补齐预测。若只是排查，可显式加 --allow-missing 跳过；"
            "跳过后的指标会偏高，不能作为正式结果。"
        )
    if extra:
        raise SystemExit(
            f"{len(extra)} 张预测没有对应 GT，可能是旧输出或错误目录。\n"
            f"  多余示例: {', '.join(extra[:10])}\n"
            "请使用与本次 GT 完全对应的预测目录；--allow-missing 不会放过多余预测。"
        )
    if missing:
        print(
            f"警告: 已跳过 {len(missing)} 张缺少预测的 GT；"
            "该指标只用于排查，不能写入正式对比表。"
        )

    per_image = {}
    class_rows: dict[int, list[dict[str, float]]] = {}
    for name in common:
        gt = np.asarray(Image.open(gt_map[name]).convert("L"), dtype=np.uint8)
        pred = np.asarray(Image.open(pred_map[name]).convert("L"), dtype=np.uint8)
        if pred.shape != gt.shape:
            raise SystemExit(
                f"{name}: GT 与预测尺寸不一致 {gt.shape} vs {pred.shape}"
            )
        gt = filter_small_components(gt, args.min_instance_area)
        class_metrics = compute_per_class_metrics(pred, gt)
        per_image[name] = mean_metrics(list(class_metrics.values()))
        for label, values in class_metrics.items():
            class_rows.setdefault(label, []).append(values)

    agg: dict[str, float] = {}
    if common:
        keys = ["mIoU", "meanDice", "meanBoundaryF1"]
        agg = {k: float(np.mean([per_image[n][k] for n in common])) for k in keys}
    payload = {
        "n": len(common),
        "summary": agg,
        "skipped_missing": len(missing),
        "allow_missing": bool(args.allow_missing),
        "min_instance_area": args.min_instance_area,
        "extra_predictions": len(extra),
        "per_image": per_image,
        "per_class": {
            str(label): {"n": len(rows), **mean_metrics(rows)}
            for label, rows in sorted(class_rows.items())
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
