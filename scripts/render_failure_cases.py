"""按 mIoU 初筛低分图片，生成原图 / GT / 预测对比图，不代替人工归因。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.evaluate import find_masks  # noqa: E402
from evaluation.metrics import compute_metrics, filter_small_components  # noqa: E402


def load_categories() -> dict[int, dict]:
    path = ROOT / "data" / "categories.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {int(label): item for label, item in payload["categories"].items()}


def overlay(image: np.ndarray, mask: np.ndarray, colors: dict[int, tuple[int, int, int]]) -> Image.Image:
    canvas = image.astype(np.float32).copy()
    for label, color in colors.items():
        selected = mask == label
        canvas[selected] = canvas[selected] * 0.55 + np.asarray(color) * 0.45
    return Image.fromarray(canvas.astype(np.uint8))


def font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def panel(image: Image.Image, title: str, footer: str = "") -> Image.Image:
    width, height = 420, 390
    result = Image.new("RGB", (width, height), "white")
    resized = image.copy()
    resized.thumbnail((400, 320))
    result.paste(resized, ((width - resized.width) // 2, 40 + (320 - resized.height) // 2))
    draw = ImageDraw.Draw(result)
    draw.text((10, 8), title, fill="black", font=font(20))
    draw.text((10, 366), footer, fill="black", font=font(16))
    return result


def generate_failure_cases(
    gt_dir: Path,
    pred_dir: Path,
    out_dir: Path,
    limit: int = 6,
    min_instance_area: int = 500,
) -> list[dict]:
    gt_paths = find_masks(gt_dir, "GT")
    pred_paths = find_masks(pred_dir, "预测")
    if set(gt_paths) != set(pred_paths):
        missing = sorted(set(gt_paths) - set(pred_paths))
        extra = sorted(set(pred_paths) - set(gt_paths))
        raise SystemExit(f"GT 与预测文件不一致；缺少={missing[:5]}，多余={extra[:5]}")

    image_paths = {
        path.stem: path
        for path in (gt_dir / "images").glob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    }
    candidates = []
    categories = load_categories()
    colors = {label: tuple(item["color"]) for label, item in categories.items()}
    for name, gt_path in gt_paths.items():
        gt = np.asarray(Image.open(gt_path).convert("L"), dtype=np.uint8)
        pred = np.asarray(Image.open(pred_paths[name]).convert("L"), dtype=np.uint8)
        if gt.shape != pred.shape:
            raise SystemExit(f"{name}: GT 与预测尺寸不一致")
        gt = filter_small_components(gt, min_instance_area)
        candidates.append({"file": name, **compute_metrics(pred, gt)})
    candidates.sort(key=lambda row: (row["mIoU"], row["file"]))
    selected = candidates[:limit]
    if not selected:
        raise SystemExit("没有可展示的图片")

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for rank, candidate in enumerate(selected, start=1):
        name = candidate["file"]
        image = np.asarray(Image.open(image_paths[name]).convert("RGB"))
        gt = filter_small_components(
            np.asarray(Image.open(gt_paths[name]).convert("L"), dtype=np.uint8),
            min_instance_area,
        )
        pred = np.asarray(Image.open(pred_paths[name]).convert("L"), dtype=np.uint8)
        footer = f"mIoU={candidate['mIoU']:.3f} Dice={candidate['meanDice']:.3f} BF1={candidate['meanBoundaryF1']:.3f}"
        panels = [
            panel(Image.fromarray(image), f"{rank}. Original", name),
            panel(overlay(image, gt, colors), "GT (filtered)", footer),
            panel(overlay(image, pred, colors), "Prediction", "Human review required"),
        ]
        row = Image.new("RGB", (420 * 3, 390), "white")
        for column, item in enumerate(panels):
            row.paste(item, (420 * column, 0))
        rows.append(row)

    sheet = Image.new("RGB", (1260, 390 * len(rows)), "white")
    for index, row in enumerate(rows):
        sheet.paste(row, (0, 390 * index))
    sheet.save(out_dir / "contact_sheet.png")
    payload = {
        "gt_dir": str(gt_dir),
        "pred_dir": str(pred_dir),
        "min_instance_area": min_instance_area,
        "selection": "lowest mIoU",
        "reviewed": False,
        "candidates": selected,
    }
    (out_dir / "candidates.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    review_lines = [
        "# 失败案例候选（未人工复核）",
        "",
        "按 mIoU 从低到高自动选取，只用于初筛。不能据此自动判定小目标、遮挡、反光或细长/透明；",
        "低分也可能来自 GT 标注错误。人工确认后再把案例写入报告。",
        "",
        "![候选对比图](contact_sheet.png)",
        "",
        "| 排名 | 文件 | mIoU | Dice | BF1 | 人工归因 |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for rank, candidate in enumerate(selected, start=1):
        review_lines.append(
            f"| {rank} | `{candidate['file']}` | {candidate['mIoU']:.3f} | "
            f"{candidate['meanDice']:.3f} | {candidate['meanBoundaryF1']:.3f} | 待确认 |"
        )
    (out_dir / "review.md").write_text("\n".join(review_lines) + "\n", encoding="utf-8")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--pred", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=6)
    parser.add_argument("--min-instance-area", type=int, default=500)
    args = parser.parse_args()
    if args.limit < 1 or args.min_instance_area < 1:
        raise SystemExit("--limit 和 --min-instance-area 必须 >= 1")
    selected = generate_failure_cases(
        args.gt, args.pred, args.out, args.limit, args.min_instance_area
    )
    print(f"已生成 {len(selected)} 张候选：{args.out / 'contact_sheet.png'}")


if __name__ == "__main__":
    main()
