"""按统一口径对实验矩阵做推理与评估：raw / decoder / lora / both。

约定目录（与 docs/experiment-plan.md 对应）：
    outputs/matrix/<source>/<branch>/mask_decoder.pth   或  LoRA adapter 目录
输出：
    outputs/matrix/<source>/<config>/<split>/preds/*.png
    outputs/matrix/<source>/<config>/<split>/metrics.json
    outputs/matrix/raw/<split>/preds/*.png
    outputs/matrix/raw/<split>/metrics.json

可用 --sources / --configs / --splits 只跑其中一部分，便于断点续跑。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str]) -> None:
    print("$ " + " ".join(command), flush=True)
    result = subprocess.run(command, cwd=REPO_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"命令失败，退出码 {result.returncode}: {' '.join(command)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-dir", type=Path, default=Path("data/experiments/foodseg103_mix_42"))
    parser.add_argument("--matrix-dir", type=Path, default=Path("outputs/matrix"))
    parser.add_argument("--self-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/sam_vit_b_01ec64.pth"))
    parser.add_argument("--sources", nargs="+", default=["raw", "self", "public", "mixed"])
    parser.add_argument("--configs", nargs="+", default=["decoder", "lora", "both"])
    parser.add_argument("--splits", nargs="+", default=["val", "self_test", "public_test"])
    parser.add_argument("--force", action="store_true", help="已有指标也重新推理，适用于 GT 或权重更新后")
    parser.add_argument("--evaluate-only", action="store_true", help="不重跑推理，只重新计算已有预测的指标")
    args = parser.parse_args()

    python = sys.executable
    val_dirs = {
        "self": args.self_dir / "val",
        "public": args.experiment_dir / "public" / "val",
        "mixed": args.experiment_dir / "mixed" / "val",
    }
    test_dirs = {
        "self_test": args.self_dir / "test",
        "public_test": args.experiment_dir / "public" / "test",
    }

    for source in args.sources:
        for config in args.configs if source != "raw" else ["raw"]:
            for split in args.splits if source != "raw" else ["self_test", "public_test"]:
                if split == "val" and source == "raw":
                    continue
                data_dir = val_dirs[source] if split == "val" else test_dirs[split]
                out_root = (
                    args.matrix_dir / "raw" / split
                    if source == "raw"
                    else args.matrix_dir / source / config / split
                )
                pred_dir = out_root / "preds"
                metrics_path = out_root / "metrics.json"
                if (
                    not args.evaluate_only
                    and not args.force
                    and metrics_path.is_file()
                    and len(list(pred_dir.glob("*.png"))) > 0
                ):
                    print(f"跳过已完成: {metrics_path}", flush=True)
                    continue
                out_root.mkdir(parents=True, exist_ok=True)

                infer_cmd = [
                    python,
                    "model/zero_shot_inference.py",
                    "--checkpoint",
                    str(args.checkpoint),
                    "--data-dir",
                    str(data_dir),
                    "--out",
                    str(pred_dir),
                    "--min-instance-area",
                    "500",
                ]
                if config in ("lora", "both"):
                    infer_cmd += ["--lora-dir", str(args.matrix_dir / source / "lora")]
                if config in ("decoder", "both"):
                    infer_cmd += [
                        "--decoder-ckpt",
                        str(args.matrix_dir / source / "decoder" / "mask_decoder.pth"),
                    ]
                if not args.evaluate_only:
                    run(infer_cmd)
                run(
                    [
                        python,
                        "evaluation/evaluate.py",
                        "--gt",
                        str(data_dir),
                        "--pred",
                        str(pred_dir),
                        "--out",
                        str(metrics_path),
                        "--min-instance-area",
                        "500",
                    ]
                )


if __name__ == "__main__":
    main()
