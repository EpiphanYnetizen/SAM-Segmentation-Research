"""Build a fixed FoodSeg103 subset and a self+public mixed training set."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_rows(metadata_path: Path, mapping_path: Path) -> list[dict]:
    mapping = yaml.safe_load(mapping_path.read_text(encoding="utf-8"))
    source_to_target: dict[int, int] = {}
    for target, source_ids in mapping["source_ids"].items():
        for source_id in source_ids or []:
            source_to_target[int(source_id)] = int(target)

    rows = []
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        mapped = {
            source_to_target[source_id]
            for source_id in record["classes"]
            if source_id in source_to_target
        }
        foreground = sorted(label for label in mapped if 1 <= label <= 5)
        if not foreground:
            continue
        rows.append(
            {
                "image": record["image"],
                "mask": record["mask"],
                "classes": foreground,
                "width": record.get("width"),
                "height": record.get("height"),
            }
        )
    if not rows:
        raise SystemExit(f"没有可用公开图片: {metadata_path}")
    return rows


def select_rows(
    rows: list[dict],
    count: int,
    seed: int,
    fish_fraction: float = 0.2,
) -> list[dict]:
    if not 0 <= fish_fraction <= 1:
        raise ValueError("fish_fraction 必须在 0 到 1 之间")
    fish_rows = [row for row in rows if 2 in row["classes"]]
    other_rows = [row for row in rows if 2 not in row["classes"]]
    fish_count = round(count * fish_fraction)
    other_count = count - fish_count
    if fish_count > len(fish_rows):
        raise ValueError(
            f"候选不足: 需要 {fish_count} 张含鱼类图片，只有 {len(fish_rows)} 张"
        )
    if other_count > len(other_rows):
        raise ValueError(
            f"候选不足: 需要 {other_count} 张非鱼类图片，只有 {len(other_rows)} 张"
        )
    rng = random.Random(seed)
    selected = rng.sample(fish_rows, fish_count) + rng.sample(other_rows, other_count)
    return sorted(selected, key=lambda row: row["image"])


def select_disjoint_rows(
    rows: list[dict],
    split_counts: list[tuple[str, int]],
    seed: int,
    fish_fraction: float = 0.2,
) -> dict[str, list[dict]]:
    """一次确定性洗牌，按 (split, 图片数) 依次取数，保证 split 之间互不重叠。"""
    if not 0 <= fish_fraction <= 1:
        raise ValueError("fish_fraction 必须在 0 到 1 之间")
    fish_rows = sorted(
        (row for row in rows if 2 in row["classes"]), key=lambda row: row["image"]
    )
    other_rows = sorted(
        (row for row in rows if 2 not in row["classes"]), key=lambda row: row["image"]
    )
    rng = random.Random(seed)
    rng.shuffle(fish_rows)
    rng.shuffle(other_rows)
    fish_cursor = other_cursor = 0
    result: dict[str, list[dict]] = {}
    for name, count in split_counts:
        fish_count = round(count * fish_fraction)
        other_count = count - fish_count
        if fish_cursor + fish_count > len(fish_rows):
            raise ValueError(
                f"{name}: 需要 {fish_count} 张含鱼类图片，剩余只有 {len(fish_rows) - fish_cursor} 张"
            )
        if other_cursor + other_count > len(other_rows):
            raise ValueError(
                f"{name}: 需要 {other_count} 张非鱼类图片，剩余只有 {len(other_rows) - other_cursor} 张"
            )
        chosen = fish_rows[fish_cursor : fish_cursor + fish_count] + other_rows[
            other_cursor : other_cursor + other_count
        ]
        fish_cursor += fish_count
        other_cursor += other_count
        result[name] = sorted(chosen, key=lambda row: row["image"])
    return result


def copy_subset(
    rows: list[dict],
    source_dir: Path,
    target_dir: Path,
) -> None:
    image_dir = target_dir / "images"
    mask_dir = target_dir / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        image_path = source_dir / "images" / row["image"]
        mask_path = source_dir / "masks" / row["mask"]
        if not image_path.is_file() or not mask_path.is_file():
            raise SystemExit(f"公开集文件缺失: {image_path} 或 {mask_path}")
        shutil.copy2(image_path, image_dir / image_path.name)
        shutil.copy2(mask_path, mask_dir / mask_path.name)


def copy_mixed_sources(
    sources: list[tuple[Path, str]],
    target_dir: Path,
) -> list[dict]:
    image_dir = target_dir / "images"
    mask_dir = target_dir / "masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    records = []
    seen_stems: set[str] = set()
    for source_dir, source_name in sources:
        images = sorted(
            path
            for path in (source_dir / "images").glob("*")
            if path.is_file()
            and not path.name.startswith(".")
            and path.suffix.lower() in IMAGE_EXTS
        )
        if not images:
            raise SystemExit(f"训练来源没有图片: {source_dir / 'images'}")
        for image_path in images:
            mask_path = source_dir / "masks" / f"{image_path.stem}.png"
            if not mask_path.is_file():
                raise SystemExit(f"图片缺少 mask: {image_path}")
            if image_path.stem in seen_stems:
                raise SystemExit(f"混合数据文件名冲突: {image_path.stem}")
            seen_stems.add(image_path.stem)
            shutil.copy2(image_path, image_dir / image_path.name)
            shutil.copy2(mask_path, mask_dir / mask_path.name)
            records.append(
                {"source": source_name, "image": image_path.name, "mask": mask_path.name}
            )
    return records


def split_summary(rows: list[dict]) -> dict:
    presence = Counter()
    for row in rows:
        presence.update(row["classes"])
    return {
        "images": len(rows),
        "target_presence": {
            str(label): presence.get(label, 0) for label in range(1, 6)
        },
        "files": rows,
    }


def build_experiment(
    public_dir: Path,
    metadata_dir: Path,
    mapping_path: Path,
    self_dir: Path,
    out_dir: Path,
    seed: int,
    n_train: int,
    n_val: int,
    n_test: int,
    fish_fraction: float,
) -> dict:
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已有内容，请换新的 --out: {out_dir}")

    train_pool = load_rows(metadata_dir / "train.jsonl", mapping_path)
    test_pool = load_rows(metadata_dir / "validation.jsonl", mapping_path)
    selected = select_disjoint_rows(
        train_pool,
        [("train", n_train), ("val", n_val)],
        seed,
        fish_fraction,
    )
    train_rows = selected["train"]
    val_rows = selected["val"]
    test_rows = select_rows(test_pool, n_test, seed + 1, fish_fraction)
    if {row["image"] for row in train_rows} & {row["image"] for row in val_rows}:
        raise SystemExit("内部错误: 公开 train 与 val 出现重叠")

    public_out = out_dir / "public"
    copy_subset(train_rows, public_dir / "train", public_out / "train")
    copy_subset(val_rows, public_dir / "train", public_out / "val")
    copy_subset(test_rows, public_dir / "validation", public_out / "test")

    mixed_out = out_dir / "mixed"
    mixed_train = copy_mixed_sources(
        [(public_out / "train", "public_train"), (self_dir / "train", "self_train")],
        mixed_out / "train",
    )
    mixed_val = copy_mixed_sources(
        [(public_out / "val", "public_val"), (self_dir / "val", "self_val")],
        mixed_out / "val",
    )
    manifest = {
        "seed": seed,
        "public_source": str(public_dir),
        "self_source": str(self_dir),
        "fish_fraction": fish_fraction,
        "public": {
            "train": split_summary(train_rows),
            "val": split_summary(val_rows),
            "test": split_summary(test_rows),
        },
        "mixed": {
            "train": {
                "images": len(mixed_train),
                "by_source": dict(
                    sorted(Counter(row["source"] for row in mixed_train).items())
                ),
                "files": mixed_train,
            },
            "val": {
                "images": len(mixed_val),
                "by_source": dict(
                    sorted(Counter(row["source"] for row in mixed_val).items())
                ),
                "files": mixed_val,
            },
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--public-dir",
        type=Path,
        default=Path("data/public/FoodSeg103_mapped"),
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=Path("data/public/FoodSeg103/metadata"),
    )
    parser.add_argument(
        "--mapping",
        type=Path,
        default=Path("data/foodseg103_mapping.yaml"),
    )
    parser.add_argument("--self-dir", type=Path, default=Path("data/splits"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/experiments/foodseg103_mix_42"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--public-train", type=int, default=80)
    parser.add_argument("--public-val", type=int, default=20)
    parser.add_argument("--public-test", type=int, default=80)
    parser.add_argument("--fish-fraction", type=float, default=0.2)
    args = parser.parse_args()
    for name in ("public_train", "public_val", "public_test"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} 必须 >= 1")

    manifest = build_experiment(
        args.public_dir,
        args.metadata_dir,
        args.mapping,
        args.self_dir,
        args.out,
        args.seed,
        args.public_train,
        args.public_val,
        args.public_test,
        args.fish_fraction,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
