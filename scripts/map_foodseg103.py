"""将 FoodSeg103 原始 mask 映射到项目的统一类别。

输入保持不动，输出单独写到 data/public/FoodSeg103_mapped。

用法:
    python scripts/map_foodseg103.py
"""
from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "validation")
SOURCE_IDS = set(range(104))
TARGET_NAMES = {
    0: "background",
    1: "meat",
    2: "fish",
    3: "vegetable",
    4: "rice",
    5: "other",
    255: "ignore",
}


def load_mapping(path: Path) -> dict[int, int]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    grouped = config.get("source_ids")
    if not isinstance(grouped, dict):
        raise ValueError(f"{path} 缺少 source_ids")

    mapping: dict[int, int] = {}
    for raw_target, raw_sources in grouped.items():
        target = int(raw_target)
        if target not in TARGET_NAMES:
            raise ValueError(f"不支持的目标类别: {target}")
        for raw_source in raw_sources or []:
            source = int(raw_source)
            if source not in SOURCE_IDS:
                raise ValueError(f"不是 FoodSeg103 类别编号: {source}")
            if source in mapping:
                raise ValueError(f"FoodSeg103 类别重复映射: {source}")
            mapping[source] = target

    missing = sorted(SOURCE_IDS - set(mapping))
    if missing:
        raise ValueError(f"以下 FoodSeg103 类别没有映射: {missing}")
    return mapping


def map_mask(mask: np.ndarray, mapping: dict[int, int]) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError(f"mask 必须是单通道，实际 shape={mask.shape}")
    present = {int(value) for value in np.unique(mask)}
    unknown = sorted(present - set(mapping))
    if unknown:
        raise ValueError(f"mask 中有未映射的类别: {unknown}")

    lookup = np.zeros(256, dtype=np.uint8)
    for source, target in mapping.items():
        lookup[source] = target
    return lookup[mask]


def convert_split(
    source_dir: Path,
    out_dir: Path,
    split: str,
    mapping: dict[int, int],
) -> tuple[Counter[int], int]:
    source_images = source_dir / split / "images"
    source_masks = source_dir / split / "masks"
    out_images = out_dir / split / "images"
    out_masks = out_dir / split / "masks"
    out_images.mkdir(parents=True, exist_ok=True)
    out_masks.mkdir(parents=True, exist_ok=True)

    images = sorted(
        path
        for path in source_images.glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        raise ValueError(f"没有找到图片: {source_images}")

    pixel_counts: Counter[int] = Counter()
    for image_path in images:
        mask_path = source_masks / f"{image_path.stem}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"缺少对应的 mask: {mask_path}")

        with Image.open(image_path) as image:
            image_size = image.size
            out_image_path = out_images / image_path.name
            if not out_image_path.exists():
                shutil.copy2(image_path, out_image_path)

        with Image.open(mask_path) as mask_image:
            if mask_image.size != image_size:
                raise ValueError(
                    f"图片与 mask 尺寸不一致: {image_path.name} "
                    f"{image_size} vs {mask_image.size}"
                )
            mapped = map_mask(np.asarray(mask_image), mapping)

        Image.fromarray(mapped).save(out_masks / f"{image_path.stem}.png")
        values, counts = np.unique(mapped, return_counts=True)
        pixel_counts.update(
            {int(value): int(count) for value, count in zip(values, counts)}
        )

    return pixel_counts, len(images)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("data/public/FoodSeg103"),
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("data/foodseg103_mapping.yaml"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/public/FoodSeg103_mapped"),
    )
    args = parser.parse_args()

    mapping = load_mapping(args.mapping)
    all_counts: Counter[int] = Counter()
    for split in SPLITS:
        counts, image_count = convert_split(args.source_dir, args.out, split, mapping)
        all_counts.update(counts)
        print(f"{split}: 已映射 {image_count} 张 mask")

    total = sum(all_counts.values())
    print(f"输出目录: {args.out}")
    for label in sorted(all_counts):
        name = TARGET_NAMES.get(label, "unknown")
        print(f"  {label:>3} {name:<11} {all_counts[label] / total:6.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
