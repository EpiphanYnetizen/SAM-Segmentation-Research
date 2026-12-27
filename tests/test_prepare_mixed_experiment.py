import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from scripts.prepare_mixed_experiment import (
    build_experiment,
    select_disjoint_rows,
    select_rows,
)


def test_select_rows_is_deterministic_and_controls_fish() -> None:
    rows = [
        {"image": f"fish_{index}.jpg", "classes": [2, 3]}
        for index in range(5)
    ] + [
        {"image": f"other_{index}.jpg", "classes": [1, 3]}
        for index in range(10)
    ]
    first = select_rows(rows, 10, seed=7, fish_fraction=0.2)
    second = select_rows(rows, 10, seed=7, fish_fraction=0.2)

    assert first == second
    assert len(first) == 10
    assert sum(2 in row["classes"] for row in first) == 2


def test_select_disjoint_rows_keeps_split_isolation_and_fish_ratio() -> None:
    rows = [
        {"image": f"fish_{index}.jpg", "classes": [2, 3]}
        for index in range(15)
    ] + [
        {"image": f"other_{index}.jpg", "classes": [1, 3]}
        for index in range(50)
    ]
    selected = select_disjoint_rows(
        rows,
        [("train", 40), ("val", 10)],
        seed=42,
        fish_fraction=0.2,
    )
    train_names = {row["image"] for row in selected["train"]}
    val_names = {row["image"] for row in selected["val"]}

    assert len(train_names) == 40
    assert len(val_names) == 10
    assert not train_names & val_names
    assert sum(2 in row["classes"] for row in selected["train"]) == 8
    assert sum(2 in row["classes"] for row in selected["val"]) == 2


def write_pair(root: Path, name: str, label: int) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "masks").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(
        root / "images" / f"{name}.jpg"
    )
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[1:7, 1:7] = label
    Image.fromarray(mask).save(root / "masks" / f"{name}.png")


def test_build_experiment_copies_public_and_mixed_pairs(tmp_path: Path) -> None:
    public_dir = tmp_path / "public"
    metadata_dir = tmp_path / "metadata"
    self_dir = tmp_path / "self"
    metadata_dir.mkdir()
    for split, labels in (("train", [1, 2, 3, 4]), ("validation", [1, 2, 4])):
        rows = []
        for index, label in enumerate(labels):
            name = f"{split}_{index:03d}"
            source_root = public_dir / split
            write_pair(source_root, name, label)
            rows.append(
                {"id": index, "image": f"{name}.jpg", "mask": f"{name}.png", "classes": [label]}
            )
        (metadata_dir / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
    mapping_path = tmp_path / "mapping.yaml"
    mapping_path.write_text(
        yaml.safe_dump(
            {"source_ids": {"0": [0], "1": [1], "2": [2], "3": [3], "4": [4], "5": []}},
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    write_pair(self_dir / "train", "self_train", 1)
    write_pair(self_dir / "val", "self_val", 3)

    out_dir = tmp_path / "out"
    manifest = build_experiment(
        public_dir,
        metadata_dir,
        mapping_path,
        self_dir,
        out_dir,
        seed=42,
        n_train=2,
        n_val=1,
        n_test=2,
        fish_fraction=0.5,
    )

    assert manifest["public"]["train"]["images"] == 2
    assert manifest["public"]["val"]["images"] == 1
    assert manifest["public"]["test"]["images"] == 2
    assert manifest["mixed"]["train"]["images"] == 3
    assert manifest["mixed"]["val"]["images"] == 2
    assert {p.stem for p in (out_dir / "mixed/train/images").glob("*")} == {
        p.stem for p in (out_dir / "mixed/train/masks").glob("*")
    }
    assert len(list((out_dir / "public/test/images").glob("*"))) == 2
