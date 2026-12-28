"""Build report figures from saved GT and prediction masks; no model inference."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import compute_metrics, filter_small_components  # noqa: E402

FIGURE_DIR = ROOT / "paper" / "figures"
MIN_INSTANCE_AREA = 500


def load_font(size: int) -> ImageFont.ImageFont:
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def load_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def find_image(directory: Path, stem: str) -> Path:
    for extension in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        candidate = directory / f"{stem}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Missing image for {stem} in {directory}")


def score_configurations(gt_dir: Path, raw_dir: Path, best_dir: Path) -> list[dict]:
    rows = []
    for gt_path in sorted((gt_dir / "masks").glob("*.png")):
        stem = gt_path.stem
        gt = filter_small_components(load_mask(gt_path), MIN_INSTANCE_AREA)
        raw = load_mask(raw_dir / f"{stem}.png")
        best = load_mask(best_dir / f"{stem}.png")
        raw_metrics = compute_metrics(raw, gt)
        best_metrics = compute_metrics(best, gt)
        rows.append(
            {
                "stem": stem,
                "gt_dir": gt_dir,
                "raw_dir": raw_dir,
                "best_dir": best_dir,
                "raw_metrics": raw_metrics,
                "best_metrics": best_metrics,
                "improvement": best_metrics["mIoU"] - raw_metrics["mIoU"],
            }
        )
    return rows


def overlay(image: np.ndarray, mask: np.ndarray, colors: dict[int, tuple[int, int, int]]) -> Image.Image:
    canvas = image.astype(np.float32).copy()
    for label, color in colors.items():
        selected = mask == label
        canvas[selected] = canvas[selected] * 0.48 + np.asarray(color) * 0.52
    return Image.fromarray(canvas.astype(np.uint8))


def make_panel(
    image: Image.Image,
    footer: str,
    width: int = 400,
    height: int = 330,
) -> Image.Image:
    panel = Image.new("RGB", (width, height), "white")
    resized = image.copy()
    resized.thumbnail((380, 268), Image.Resampling.LANCZOS)
    panel.paste(resized, ((width - resized.width) // 2, 8 + (268 - resized.height) // 2))
    draw = ImageDraw.Draw(panel)
    lines = footer.split("\n")
    for line_index, line in enumerate(lines[:2]):
        draw.text((10, 286 + line_index * 19), line, fill="black", font=load_font(16))
    return panel


def build_qualitative_figure() -> list[dict]:
    categories = yaml.safe_load((ROOT / "data" / "categories.yaml").read_text(encoding="utf-8"))
    colors = {
        int(label): tuple(item["color"])
        for label, item in categories["categories"].items()
    }
    matrix = ROOT / "outputs" / "matrix"
    configurations = [
        (
            "Self",
            ROOT / "data" / "splits" / "test",
            matrix / "raw" / "self_test" / "preds",
            matrix / "mixed" / "both" / "self_test" / "preds",
        ),
        (
            "Public",
            ROOT / "data" / "experiments" / "foodseg103_mix_42" / "public" / "test",
            matrix / "raw" / "public_test" / "preds",
            matrix / "public" / "both" / "public_test" / "preds",
        ),
    ]
    selected_rows = []
    for source, gt_dir, raw_dir, best_dir in configurations:
        scored = score_configurations(gt_dir, raw_dir, best_dir)
        improved = max(scored, key=lambda row: (row["improvement"], row["stem"]))
        failure = min(scored, key=lambda row: (row["best_metrics"]["mIoU"], row["stem"]))
        selected_rows.extend(
            [
                {**improved, "source": source, "selection": "largest mIoU gain"},
                {**failure, "source": source, "selection": "lowest fine-tuned mIoU"},
            ]
        )

    sheet = Image.new("RGB", (1600, 62 + 330 * len(selected_rows)), "white")
    draw = ImageDraw.Draw(sheet)
    for column_index, title in enumerate(("Original", "Filtered GT", "Raw SAM", "Best region model")):
        draw.text((column_index * 400 + 12, 15), title, fill="black", font=load_font(27))
    for row_index, row in enumerate(selected_rows):
        stem = row["stem"]
        original = Image.open(find_image(row["gt_dir"] / "images", stem)).convert("RGB")
        image = np.asarray(original)
        gt = filter_small_components(load_mask(row["gt_dir"] / "masks" / f"{stem}.png"), MIN_INSTANCE_AREA)
        raw = load_mask(row["raw_dir"] / f"{stem}.png")
        best = load_mask(row["best_dir"] / f"{stem}.png")
        raw_score = row["raw_metrics"]["mIoU"]
        best_score = row["best_metrics"]["mIoU"]
        panels = [
            make_panel(original, f"{row['source']} | {row['selection']}\n{stem[:12]}"),
            make_panel(overlay(image, gt, colors), "Project categories 1-5\narea filter: 500 pixels"),
            make_panel(overlay(image, raw, colors), f"Raw SAM\nmIoU={raw_score:.3f}"),
            make_panel(overlay(image, best, colors), f"Fine-tuned\nmIoU={best_score:.3f}"),
        ]
        for column_index, panel in enumerate(panels):
            sheet.paste(panel, (column_index * 400, 62 + row_index * 330))
    sheet.save(FIGURE_DIR / "qualitative_results.png", dpi=(300, 300))
    serializable = []
    for row in selected_rows:
        serializable.append(
            {
                key: (str(value.relative_to(ROOT)) if isinstance(value, Path) else value)
                for key, value in row.items()
            }
        )
    (FIGURE_DIR / "qualitative_selection.json").write_text(
        json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return serializable


def build_automatic_figure() -> None:
    automatic_dir = ROOT / "outputs" / "automatic"
    sources = [
        ("Self test", automatic_dir / "self_test" / "metrics.json", (29, 132, 125)),
        ("Public test", automatic_dir / "public_test" / "metrics.json", (214, 117, 44)),
    ]
    metric_keys = ("mean_best_iou", "recall_at_0.5", "recall_at_0.75")
    labels = ("Mean best IoU", "Recall @ IoU 0.5", "Recall @ IoU 0.75")
    chart = Image.new("RGB", (1400, 720), "white")
    draw = ImageDraw.Draw(chart)
    draw.text((60, 28), "Automatic mask coverage without GT prompts", fill="black", font=load_font(34))
    chart_left, chart_top, chart_bottom = 105, 105, 595
    chart_right = 1320
    for tick_index in range(5):
        value = tick_index / 4
        y_position = int(chart_bottom - value * (chart_bottom - chart_top))
        draw.line((chart_left, y_position, chart_right, y_position), fill=(220, 224, 228), width=2)
        draw.text((48, y_position - 12), f"{value:.2f}", fill="black", font=load_font(19))
    group_width = (chart_right - chart_left) / 3
    bar_width = 100
    for group_index, (metric_key, label) in enumerate(zip(metric_keys, labels)):
        center = chart_left + group_width * (group_index + 0.5)
        for source_index, (source_name, path, color) in enumerate(sources):
            metrics = json.loads(path.read_text(encoding="utf-8"))["summary"]
            value = float(metrics[metric_key])
            x_position = int(center + (source_index - 1) * (bar_width + 14))
            y_position = int(chart_bottom - value * (chart_bottom - chart_top))
            draw.rectangle((x_position, y_position, x_position + bar_width, chart_bottom), fill=color)
            value_label = f"{value:.3f}"
            label_width = draw.textlength(value_label, font=load_font(21))
            draw.text((x_position + (bar_width - label_width) / 2, y_position - 28), value_label, fill="black", font=load_font(21))
        label_width = draw.textlength(label, font=load_font(22))
        draw.text((center - label_width / 2, 620), label, fill="black", font=load_font(22))
    for source_index, (source_name, _path, color) in enumerate(sources):
        x_position = 950 + source_index * 205
        draw.rectangle((x_position, 42, x_position + 28, 66), fill=color)
        draw.text((x_position + 38, 40), source_name, fill="black", font=load_font(22))
    chart.save(FIGURE_DIR / "automatic_coverage.png", dpi=(300, 300))


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    selected = build_qualitative_figure()
    build_automatic_figure()
    for row in selected:
        print(
            f"{row['source']} | {row['selection']} | {row['stem']} | "
            f"raw={row['raw_metrics']['mIoU']:.3f} best={row['best_metrics']['mIoU']:.3f}"
        )
    print(f"Figures written to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
