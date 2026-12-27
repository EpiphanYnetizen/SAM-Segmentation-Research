"""Report class coverage and annotation component anomalies without changing masks."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def audit(data_dir: Path, min_area: int) -> dict:
    class_pixels: Counter[int] = Counter()
    class_images: Counter[int] = Counter()
    small_components: Counter[int] = Counter()
    images = []
    for mask_path in sorted((data_dir / "masks").glob("*.png")):
        mask = np.asarray(Image.open(mask_path).convert("L"))
        image_small = 0
        for label in sorted({int(x) for x in np.unique(mask) if x not in (0, 255)}):
            class_images[label] += 1
            class_pixels[label] += int((mask == label).sum())
            components, _ = ndimage.label(mask == label)
            for instance, region in enumerate(ndimage.find_objects(components), start=1):
                if region is None:
                    continue
                area = int((components[region] == instance).sum())
                if area < min_area:
                    small_components[label] += 1
                    image_small += 1
        images.append({"file": mask_path.name, "small_components": image_small})

    present = sorted(class_images)
    missing = [label for label in (1, 2, 3, 4) if label not in present]
    return {
        "data_dir": str(data_dir),
        "images": len(images),
        "min_component_area": min_area,
        "class_images": dict(sorted(class_images.items())),
        "class_pixels": dict(sorted(class_pixels.items())),
        "small_components_by_class": dict(sorted(small_components.items())),
        "missing_target_classes": missing,
        "warnings": [
            f"类别 {label} 没有样本，不能报告该类别的微调效果。"
            for label in missing
        ],
        "review_first": sorted(images, key=lambda row: -row["small_components"])[:15],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/exports"))
    parser.add_argument("--out", type=Path, default=Path("outputs/dataset_audit.json"))
    parser.add_argument("--min-area", type=int, default=500)
    args = parser.parse_args()
    if args.min_area < 1:
        raise SystemExit("--min-area 必须 >= 1")
    result = audit(args.data_dir, args.min_area)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
