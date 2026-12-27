"""image encoder LoRA 微调训练脚本。

只训练注入到 image encoder 的 LoRA 参数；prompt encoder 与 mask decoder 冻结。
训练协议与 mask decoder 分支一致：GT 单点提示、focal + dice、只保留面积
不小于 min_instance_area 的实例。

自检：
    python model/train_lora.py --check

小样训练：
    python model/train_lora.py --epochs 1 --limit 2 --out outputs/smoke_lora
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from scipy import ndimage
from torch.utils.checkpoint import checkpoint

from sam_runtime import list_image_mask_pairs, load_sam


@dataclass
class TrainConfig:
    model_type: str
    checkpoint: Path
    data_dir: Path
    val_dir: Path | None
    out_dir: Path
    device: str
    lora: dict
    training: dict

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainConfig":
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            model_type=cfg["model_type"],
            checkpoint=Path(cfg["checkpoint"]),
            data_dir=Path(cfg["data_dir"]),
            val_dir=Path(cfg["val_dir"]) if cfg.get("val_dir") else None,
            out_dir=Path(cfg["out_dir"]),
            device=cfg.get("device", "cuda"),
            lora=cfg["lora"],
            training=cfg["training"],
        )


def resolve_device(device: str) -> str:
    if device == "cuda" and not torch.cuda.is_available():
        print("未检测到 CUDA，改用 CPU")
        return "cpu"
    return device


def inject_lora(sam_model, cfg: TrainConfig):
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise SystemExit(
            "当前解释器里没有 peft。\n"
            f"  当前解释器: {sys.executable}\n"
            "  用 .venv 安装: .\\.venv\\Scripts\\pip.exe install -r model\\requirements.txt"
        ) from exc

    lora = LoraConfig(
        r=cfg.lora["rank"],
        lora_alpha=cfg.lora["alpha"],
        lora_dropout=cfg.lora["dropout"],
        target_modules=cfg.lora["target_modules"],
    )
    return get_peft_model(sam_model, lora)


def check(cfg: TrainConfig) -> None:
    """不训练，只验证权重能加载、LoRA 能挂上，并打印可训练参数量。"""
    device = resolve_device(cfg.device)
    sam = load_sam(cfg.checkpoint, cfg.model_type, device)
    model = inject_lora(sam, cfg)

    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    total = sum(count for _, count in trainable)
    unexpected = [name for name, _ in trainable if ".image_encoder." not in name]
    if unexpected:
        raise SystemExit(f"LoRA 越出了 image_encoder: {unexpected[:5]}")
    print(f"LoRA 注入成功：{len(trainable)} 个张量，{total / 1e6:.3f} M 可训练参数")
    print(f"target_modules: {cfg.lora['target_modules']}")
    for name, _ in trainable[:5]:
        print(f"  {name}")
    if not trainable:
        raise SystemExit("没有可训练参数，检查 config 里的 target_modules")


def load_image_and_gt(image_path: Path, mask_path: Path) -> tuple[np.ndarray, np.ndarray]:
    image = np.asarray(Image.open(image_path).convert("RGB"))
    gt = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
    if gt.shape[:2] != image.shape[:2]:
        raise SystemExit(
            f"图片与 mask 尺寸不一致: {image_path.name} {image.shape[:2]} vs {gt.shape[:2]}"
        )
    return image, gt


def iter_instances(gt: np.ndarray, min_area: int = 500):
    for label in sorted({int(x) for x in np.unique(gt) if x not in (0, 255)}):
        labeled, _count = ndimage.label(gt == label)
        for inst, region in enumerate(ndimage.find_objects(labeled), start=1):
            if region is None:
                continue
            sub_mask = labeled[region] == inst
            if int(sub_mask.sum()) < min_area:
                continue
            dist = ndimage.distance_transform_edt(sub_mask)
            local_y, local_x = np.unravel_index(int(np.argmax(dist)), dist.shape)
            point = (int(region[1].start + local_x), int(region[0].start + local_y))
            yield point, labeled == inst


def prepare_target(
    target: np.ndarray,
    img_size: int,
    transform,
    device: str,
) -> torch.Tensor:
    height, width = target.shape
    new_h, new_w = transform.get_preprocess_shape(height, width, img_size)
    resized = np.asarray(
        Image.fromarray((target.astype(np.uint8) * 255)).resize((new_w, new_h), Image.NEAREST)
    ) > 0
    padded = np.zeros((img_size, img_size), dtype=np.uint8)
    padded[:new_h, :new_w] = resized.astype(np.uint8)
    low_res = np.asarray(
        Image.fromarray(padded * 255).resize((256, 256), Image.NEAREST)
    ) > 0
    return torch.from_numpy(low_res).float()[None, None].to(device)


def focal_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    prob = torch.sigmoid(logits)
    pt = prob * target + (1 - prob) * (1 - target)
    focal = (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt).pow(gamma) * bce
    focal = focal.mean()

    prob_flat = prob.flatten(1)
    target_flat = target.flatten(1)
    intersection = (prob_flat * target_flat).sum(dim=1)
    dice = 1 - (2 * intersection + 1) / (
        prob_flat.sum(dim=1) + target_flat.sum(dim=1) + 1
    )
    return focal + dice.mean()


def encode_image(encoder, image: torch.Tensor, use_checkpoint: bool) -> torch.Tensor:
    feature = encoder.patch_embed(image)
    if encoder.pos_embed is not None:
        feature = feature + encoder.pos_embed
    for block in encoder.blocks:
        if use_checkpoint and torch.is_grad_enabled():
            feature = checkpoint(block, feature, use_reentrant=False)
        else:
            feature = block(feature)
    return encoder.neck(feature.permute(0, 3, 1, 2))


def forward_image(
    base_sam,
    transform,
    image: np.ndarray,
    instances: list[tuple[tuple[int, int], np.ndarray]],
    device: str,
    use_checkpoint: bool,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    transformed = transform.apply_image(image)
    input_tensor = torch.as_tensor(transformed, device=device)
    input_tensor = input_tensor.permute(2, 0, 1).contiguous()[None].float()
    input_tensor = base_sam.preprocess(input_tensor)
    features = encode_image(base_sam.image_encoder, input_tensor, use_checkpoint)

    original_size = image.shape[:2]
    img_size = base_sam.image_encoder.img_size
    image_pe = base_sam.prompt_encoder.get_dense_pe()
    predictions: list[tuple[torch.Tensor, torch.Tensor]] = []
    for point, target in instances:
        coords = torch.tensor([[point]], dtype=torch.float32, device=device)
        coords = transform.apply_coords_torch(coords, original_size)
        labels = torch.ones((1, 1), dtype=torch.int, device=device)
        sparse, dense = base_sam.prompt_encoder(
            points=(coords, labels), boxes=None, masks=None
        )
        low_res_masks, _iou = base_sam.mask_decoder(
            image_embeddings=features,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
        )
        target_t = prepare_target(target, img_size, transform, device)
        predictions.append((low_res_masks, target_t))
    return predictions


def train_epoch(
    model,
    base_sam,
    transform,
    pairs: list[tuple[Path, Path]],
    optimizer: torch.optim.Optimizer,
    device: str,
    min_area: int,
    use_checkpoint: bool,
    limit: int | None = None,
) -> tuple[float, int, int]:
    model.train()
    base_sam.prompt_encoder.eval()
    base_sam.mask_decoder.eval()
    selected = pairs if limit is None else pairs[:limit]
    total_loss = 0.0
    total_images = 0
    total_instances = 0

    for image_path, mask_path in selected:
        image, gt = load_image_and_gt(image_path, mask_path)
        instances = list(iter_instances(gt, min_area=min_area))
        if not instances:
            continue
        optimizer.zero_grad(set_to_none=True)
        predictions = forward_image(
            base_sam, transform, image, instances, device, use_checkpoint
        )
        loss = torch.stack([
            focal_dice_loss(low_res_masks, target_t)
            for low_res_masks, target_t in predictions
        ]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=1.0
        )
        optimizer.step()

        total_loss += float(loss.detach())
        total_images += 1
        total_instances += len(instances)

    if total_images == 0:
        raise SystemExit("训练集里没有可用实例，检查 mask 是否为 1..5 类别")
    return total_loss / total_images, total_images, total_instances


@torch.no_grad()
def validate(
    model,
    base_sam,
    transform,
    pairs: list[tuple[Path, Path]],
    device: str,
    min_area: int,
    limit: int | None = None,
) -> tuple[float, int]:
    model.eval()
    base_sam.prompt_encoder.eval()
    base_sam.mask_decoder.eval()
    selected = pairs if limit is None else pairs[:limit]
    total_dice = 0.0
    total_instances = 0

    for image_path, mask_path in selected:
        image, gt = load_image_and_gt(image_path, mask_path)
        instances = list(iter_instances(gt, min_area=min_area))
        if not instances:
            continue
        predictions = forward_image(
            base_sam, transform, image, instances, device, use_checkpoint=False
        )
        input_size = transform.get_preprocess_shape(
            *image.shape[:2], base_sam.image_encoder.img_size
        )
        for (_point, target), (low_res_masks, _target_t) in zip(instances, predictions):
            pred = base_sam.postprocess_masks(
                low_res_masks, input_size, image.shape[:2]
            ) > base_sam.mask_threshold
            target_full = torch.from_numpy(target).to(device)
            intersection = (pred & target_full).sum()
            dice = (2 * intersection + 1) / (
                pred.sum() + target_full.sum() + 1
            )
            total_dice += float(dice)
            total_instances += 1

    if total_instances == 0:
        return 0.0, 0
    return total_dice / total_instances, total_instances


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("model/config/default.yaml"))
    parser.add_argument("--check", action="store_true", help="只做环境与 LoRA 挂载自检")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--val-dir", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cfg = TrainConfig.from_yaml(args.config)
    if args.data_dir is not None:
        cfg.data_dir = args.data_dir
    if args.val_dir is not None:
        cfg.val_dir = args.val_dir
    if args.out is not None:
        cfg.out_dir = args.out

    if args.check:
        check(cfg)
        return

    device = resolve_device(cfg.device)
    cfg.device = device
    seed = int(cfg.training.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    epochs = args.epochs if args.epochs is not None else int(cfg.training.get("epochs", 5))
    learning_rate = (
        args.lr if args.lr is not None else float(cfg.training.get("learning_rate", 3e-4))
    )
    min_area = int(cfg.training.get("min_instance_area", 500))

    pairs = list_image_mask_pairs(cfg.data_dir)
    val_pairs: list[tuple[Path, Path]] = []
    if cfg.val_dir is not None and cfg.val_dir.is_dir():
        val_pairs = list_image_mask_pairs(cfg.val_dir)

    sam = load_sam(cfg.checkpoint, cfg.model_type, device)
    model = inject_lora(sam, cfg)
    base_sam = model.base_model.model
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_trainable = sum(p.numel() for p in trainable)
    unexpected = [n for n, p in model.named_parameters() if p.requires_grad and ".image_encoder." not in n]
    if unexpected:
        raise SystemExit(f"LoRA 越出了 image_encoder: {unexpected[:5]}")
    print(f"训练集: {cfg.data_dir} ({len(pairs)} 张)")
    print(f"验证集: {'跳过' if not val_pairs else f'{len(val_pairs)} 张'}")
    print(f"可训练 LoRA 参数: {total_trainable / 1e6:.3f} M | 设备: {device}")
    print(f"epochs: {epochs} | lr: {learning_rate} | min_instance_area: {min_area}")

    from segment_anything.utils.transforms import ResizeLongestSide

    transform = ResizeLongestSide(base_sam.image_encoder.img_size)
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    metrics = {
        "config": {
            "model_type": cfg.model_type,
            "checkpoint": str(cfg.checkpoint),
            "data_dir": str(cfg.data_dir),
            "val_dir": str(cfg.val_dir) if cfg.val_dir else None,
            "device": device,
            "lora": cfg.lora,
            "training": {
                **cfg.training,
                "epochs": epochs,
                "learning_rate": learning_rate,
                "min_instance_area": min_area,
            },
        },
        "epochs": [],
    }
    best_dice = -1.0
    cfg.out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        train_loss, train_images, train_instances = train_epoch(
            model,
            base_sam,
            transform,
            pairs,
            optimizer,
            device,
            min_area,
            use_checkpoint=(device == "cuda"),
            limit=args.limit,
        )
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_images": train_images,
            "train_instances": train_instances,
        }
        if val_pairs:
            val_dice, val_instances = validate(
                model,
                base_sam,
                transform,
                val_pairs,
                device,
                min_area,
                limit=args.limit,
            )
            row["val_dice"] = val_dice
            row["val_instances"] = val_instances
            if val_dice > best_dice:
                best_dice = val_dice
                model.save_pretrained(cfg.out_dir, safe_serialization=False)
                row["saved"] = str(cfg.out_dir)
        else:
            model.save_pretrained(cfg.out_dir, safe_serialization=False)
            row["saved"] = str(cfg.out_dir)

        print(
            f"epoch {epoch}/{epochs} | loss {train_loss:.4f} | images {train_images} | "
            f"instances {train_instances}"
            + (f" | val_dice {row['val_dice']:.4f}" if "val_dice" in row else ""),
            flush=True,
        )
        metrics["epochs"].append(row)

    last_dir = cfg.out_dir / "last"
    model.save_pretrained(last_dir, safe_serialization=False)
    metrics["best_val_dice"] = best_dice if best_dice >= 0 else None
    metrics["adapter_dir"] = str(cfg.out_dir)
    metrics["last_adapter_dir"] = str(last_dir)
    (cfg.out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"完成。adapter: {cfg.out_dir}")
    print(f"训练日志: {cfg.out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
