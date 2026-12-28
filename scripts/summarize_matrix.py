"""把 outputs/matrix 下的评估 JSON 汇总成 Markdown 对比表。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


SOURCES = [("self", "仅自采集"), ("public", "仅 FoodSeg103"), ("mixed", "自采集 + FoodSeg103")]
CONFIGS = [("raw", "原始 SAM"), ("decoder", "mask decoder"), ("lora", "encoder LoRA"), ("both", "LoRA + decoder")]
SPLITS = ["val", "self_test", "public_test"]
LABEL_NAMES = {1: "meat", 2: "fish", 3: "vegetable", 4: "rice", 5: "other"}
SPLIT_NAMES = {"self_test": "自采 test", "public_test": "公开 test"}


def load_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {"n": payload.get("n"), **payload.get("summary", {})}


def fmt(row: dict | None, key: str) -> str:
    if not row or key not in row:
        return "—"
    return f"{row[key]:.3f}"


def matrix_configs() -> list[tuple[str, str, str, str, Path]]:
    rows = []
    for source, source_label in SOURCES:
        for config, config_label in CONFIGS:
            if config == "raw" and source != "self":
                continue
            relative = Path("raw") if config == "raw" else Path(source) / config
            rows.append((source, source_label, config, config_label, relative))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-dir", type=Path, default=Path("outputs/matrix"))
    parser.add_argument("--out", type=Path, default=Path("outputs/matrix/summary.md"))
    parser.add_argument("--per-class-out", type=Path, help="默认与 --out 同目录，文件名 per_class.md")
    args = parser.parse_args()

    lines = [
        "| 训练数据 | 模型 | val Dice | 自采 test mIoU | 自采 test Dice | 自采 test BF1 | 公开 test mIoU | 公开 test Dice | 公开 test BF1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    table: list[dict] = []
    class_lines = [
        "| 训练数据 | 模型 | 测试集 | 类别 | 含该类图片数 | mIoU | Dice | BoundaryF1 |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for source, source_label, config, config_label, relative in matrix_configs():
        base = args.matrix_dir / relative
        rows = {split: load_summary(base / split / "metrics.json") for split in SPLITS}
        if config == "raw":
            rows["val"] = None
        lines.append(
            "| "
            + " | ".join(
                [
                    source_label,
                    config_label,
                    fmt(rows["val"], "meanDice"),
                    fmt(rows["self_test"], "mIoU"),
                    fmt(rows["self_test"], "meanDice"),
                    fmt(rows["self_test"], "meanBoundaryF1"),
                    fmt(rows["public_test"], "mIoU"),
                    fmt(rows["public_test"], "meanDice"),
                    fmt(rows["public_test"], "meanBoundaryF1"),
                ]
            )
            + " |"
        )
        table.append({"source": source, "config": config, "splits": rows})
        for split in ("self_test", "public_test"):
            metrics_path = base / split / "metrics.json"
            if not metrics_path.is_file():
                continue
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
            for label, values in sorted(
                payload.get("per_class", {}).items(), key=lambda item: int(item[0])
            ):
                class_lines.append(
                    f"| {source_label} | {config_label} | {SPLIT_NAMES[split]} | "
                    f"{LABEL_NAMES.get(int(label), label)} | {values['n']} | "
                    f"{values['mIoU']:.3f} | {values['meanDice']:.3f} | "
                    f"{values['meanBoundaryF1']:.3f} |"
                )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out.parent / "summary.json").write_text(
        json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    per_class_out = args.per_class_out or args.out.with_name("per_class.md")
    per_class_out.parent.mkdir(parents=True, exist_ok=True)
    per_class_out.write_text("\n".join(class_lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"各类别结果: {per_class_out}")


if __name__ == "__main__":
    main()
