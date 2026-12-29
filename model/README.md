# 模型与训练

## 职责划分

| 文件 | 归属 | 职责 |
|---|---|---|
| `zero_shot_inference.py` | 组员 B | 加载 SAM，用 GT 点提示跑零样本推理 |
| `train_lora.py` | 组员 B | 冻结主干，给 image encoder 的 `qkv`/`proj` 挂 LoRA 微调 |
| `train_mask_decoder.py` | 组长 | 冻结 image encoder + prompt encoder，只训 mask decoder |
| `config/default.yaml` | 组员 B | `train_lora.py` 的超参 |
| `config/mask_decoder.yaml` | 组长 | `train_mask_decoder.py` 的超参 |
| `sam_runtime.py` | 组长 | 权重/Adapter 加载、实例提示构造，推理与训练共用 |
| `automatic_inference.py` | 组长 | 原始 SAM 固定网格点自动分割，输出实例编号而非语义类别 |

两条实验分支独立推进，最终在 `evaluation/` 统一对比。

## 组员 B（葛瀚然）任务

### 1. 安装依赖

```bash
pip install -r model/requirements.txt
```

### 2. 下载权重

放置于 `checkpoints/`（git 忽略）：

- 训练与主实验使用 `sam_vit_b_01ec64.pth`（Meta SAM ViT-B）。
- 外部基线使用官方 `mobile_sam.pt`（MobileSAM `vit_t`）；它不能加载 ViT-B 的 LoRA 或
  decoder 权重，也不是两条微调分支的替代基座。

### 3. zero-shot 推理

```bash
python model/zero_shot_inference.py --checkpoint checkpoints/sam_vit_b_01ec64.pth --data-dir data/splits/val --out outputs/zero_shot
```

产出 `outputs/zero_shot/`，移交组员 A 评测。
同目录还会生成 `<run>_manifest.json`，记录权重路径、数据目录和 `min_instance_area`，
复现实验时应与 metrics JSON 一起保留。

注意：这是 **GT 点提示**（oracle-point）评测，提示点来自 GT mask，不是自动实例分割。
报告里必须写明提示协议；要回答“SAM 能否自动发现所有菜品”，需要另做网格点或自动
mask 实验，不能和当前指标混在一起。重叠实例当前按写入顺序覆盖，遮挡场景的类别可能
有偏差，结果分析时要单独说明。

### 4. LoRA 微调 image encoder

先自检环境和挂载点，输出应为约 `0.442 M 可训练参数`：

```bash
python model/train_lora.py --check
```

训练循环已实现：从 `data/splits/train` 读图，只给 `image_encoder` 的注意力层挂 LoRA，
冻结 prompt encoder 与 mask decoder；loss 用 focal + dice，保存 PEFT adapter。
实际每张图将其所有实例的 loss 取平均后更新一次，当前没有梯度累积。

```bash
python model/train_lora.py --data-dir data/splits/train --val-dir data/splits/val \
  --epochs 2 --lr 1e-4 --out outputs/lora_encoder_e2_lr1e4_enc
```

训练完成后用同一个推理脚本评测：

```bash
python model/zero_shot_inference.py --data-dir data/splits/val \
  --lora-dir outputs/lora_encoder_e2_lr1e4_enc --out outputs/lora_encoder_e2_lr1e4_enc_val
```

`target_modules` 在 `model/config/default.yaml` 中用正则限定为
`image_encoder\.blocks\.\d+\.attn\.(qkv|proj)$`。不要只写 `proj`，否则会把
mask decoder 的 `q_proj/k_proj/v_proj/out_proj` 一起挂上 LoRA。

### 5. 不标注也能先验证环境

```bash
python model/quick_demo.py --image data/raw/xxx.jpg
python model/quick_demo.py --image data/raw/xxx.jpg --point 800 600
```

自动模式不需要任何标注，用来确认权重能加载、显卡能跑；结果保存在 `outputs/demo/`。
旧示例已归档到 `outputs/archive/legacy_runs/demo/`，再次运行会重新生成 `outputs/demo/`。

### 6. 固定网格点自动分割补充实验

```bash
python model/automatic_inference.py --data-dir data/splits/test --out outputs/automatic/self_test/preds
python evaluation/evaluate_automatic.py --gt data/splits/test --pred outputs/automatic/self_test/preds --out outputs/automatic/self_test/metrics.json
```

默认使用原始 SAM、16×16 网格点、单尺度输入，过滤小于 500 像素的实例。输出 PNG 的像素值是
自动实例编号，不是 `meat/fish/...` 类别；评测只统计每个 GT 实例能找到的最佳 IoU 与召回率，
不得写成自动分类准确率，也不能与 oracle-point 主表的语义 mIoU 直接比较。

### 7. MobileSAM 同协议外部基线（可选复现）

MobileSAM 使用独立依赖，仍在项目 `.venv` 中安装：

```powershell
.venv\Scripts\python.exe -m pip install -r model\requirements-mobilesam.txt
```

将官方 `mobile_sam.pt` 放到 `checkpoints/`。以下命令使用与原始 ViT-B 相同的 GT 单点提示、
`min_instance_area=500` 和评估脚本；不加载任何本项目微调权重：

```powershell
.venv\Scripts\python.exe model\zero_shot_inference.py --model-type vit_t --checkpoint checkpoints\mobile_sam.pt --data-dir data\splits\test --out outputs\baselines\mobile_sam\self_test\preds
.venv\Scripts\python.exe evaluation\evaluate.py --gt data\splits\test --pred outputs\baselines\mobile_sam\self_test\preds --out outputs\baselines\mobile_sam\self_test\metrics.json

.venv\Scripts\python.exe model\zero_shot_inference.py --model-type vit_t --checkpoint checkpoints\mobile_sam.pt --data-dir data\experiments\foodseg103_mix_42\public\test --out outputs\baselines\mobile_sam\public_test\preds
.venv\Scripts\python.exe evaluation\evaluate.py --gt data\experiments\foodseg103_mix_42\public\test --pred outputs\baselines\mobile_sam\public_test\preds --out outputs\baselines\mobile_sam\public_test\metrics.json
```

实测自采 test 为 mIoU 0.325 / Dice 0.414 / BF1 0.189，公开 test 为
0.440 / 0.539 / 0.276。这里只比较相同协议下的分割指标，没有测量速度或显存。

## 组长任务

```bash
python model/train_mask_decoder.py --check
python model/train_mask_decoder.py --config model/config/mask_decoder.yaml
```

训练循环已实现：冻结 `image_encoder` 与 `prompt_encoder`，只更新 `mask_decoder`；
loss 为 focal + dice；checkpoint 保存为 `{"model": state_dict}`。
实际每个实例前向后更新一次，不使用配置里未实现的 batch size 参数。

合成数据 smoke test（不依赖组员 A）：

```bash
python model/train_mask_decoder.py --data-dir outputs/archive/legacy_runs/smoke_train \
  --val-dir outputs/archive/legacy_runs/smoke_train --epochs 2 --limit 2 \
  --out outputs/smoke_train_run
```

实测：4 个合成实例，2 epoch，loss `0.0067 -> 0.0000`，val Dice `1.0000`；
`outputs/smoke_train_run/mask_decoder.pth` 可被
`zero_shot_inference.py --decoder-ckpt` 加载，评测 mIoU≈1.0。旧的 smoke 数据与产物已归档在
`outputs/archive/legacy_runs/`，上面的命令可重新生成一份 `outputs/smoke_train_run/`。

正式训练把 `--data-dir` / `--val-dir` 换成对应来源的 train / val（仅自采集 `data/splits`、公开子集 `data/experiments/foodseg103_mix_42/public` 或混合 `.../mixed`，见根目录 README 与 `docs/experiment-plan.md`），实验输出放 `outputs/matrix/<source>/{decoder,lora}/`，选定后再复制到统一交付路径 `checkpoints/finetuned/mask_decoder.pth` 与 `checkpoints/finetuned/encoder_lora/`。这些权重都被 Git 忽略，需要私下共享。

分工与时间安排见 [`../team-plan.md`](../team-plan.md)。

## 接口约定

- 输入输出目录一律遵守 [`../docs/data-protocol.md`](../docs/data-protocol.md)。
- 脚本报错信息应说明排查方向：缺少依赖 / 缺少权重 / 缺少目录分别提示。

## 当前状态

- `zero_shot_inference.py`、`quick_demo.py`、`sam_runtime.py`：已在真实 `val` / `test` 上跑通；默认忽略面积小于 500 像素的 GT 碎点。
- `train_mask_decoder.py`：已在真实 `data/splits/train` 上训练，图像特征缓存后只训 mask decoder。
- `train_lora.py`：训练循环已实现，只训练 image encoder 的 LoRA 参数，adapter 可被推理脚本和网页加载。
- `automatic_inference.py`：固定网格点自动分割已在自采 test 与公开 test 跑通，实例覆盖结果由
  `evaluation/evaluate_automatic.py` 计算，与 oracle-point 主表分开报告。
- `requirements-mobilesam.txt`：固定 MobileSAM 官方源码提交与 `timm` 版本；官方 `vit_t`
  权重已在自采 test（11 张）和公开 test（80 张）完成同协议 zero-shot 推理与评估。

### 实测结果（首版，仅自采集训练）

下面是首版自采集单集（40 张训练图、355 个有效实例）的结果，保留作历史对照：

```bash
python model/train_mask_decoder.py --epochs 2 --lr 5e-5 --out outputs/mask_decoder_e2_lr5e5
```

首版权重备份位置：`checkpoints/finetuned_self_only/mask_decoder.pth`。

```bash
python model/train_lora.py --data-dir data/splits/train --val-dir data/splits/val \
  --epochs 2 --lr 1e-4 --out outputs/lora_encoder_e2_lr1e4_enc
```

首版 LoRA adapter 备份位置：`checkpoints/finetuned_self_only/encoder_lora/`。
两条分支都只用 `val` 选择 epoch，验证 Dice 在原图尺寸的预测与 GT 上计算。

| 数据 | 方法 | mIoU | Dice | BoundaryF1 |
|---|---|---:|---:|---:|
| val (6 张) | 原始 SAM zero-shot | 0.244 | 0.319 | 0.166 |
| val (6 张) | mask decoder 微调 | 0.284 | 0.376 | 0.131 |
| val (6 张) | encoder LoRA | 0.356 | 0.440 | 0.203 |
| val (6 张) | encoder LoRA + mask decoder | **0.399** | **0.507** | 0.143 |
| test (11 张) | 原始 SAM zero-shot | 0.332 | 0.426 | 0.140 |
| test (11 张) | mask decoder 微调 | 0.382 | 0.496 | 0.120 |
| test (11 张) | encoder LoRA | 0.421 | 0.523 | 0.164 |
| test (11 张) | encoder LoRA + mask decoder | **0.496** | **0.627** | 0.132 |

口径：GT 单点提示（oracle-point），不是自动实例分割；`min_instance_area=500`。
这些是标注语义复核前的首版结果。组合模型的 mIoU / Dice 最高，但 BoundaryF1 没有超过
encoder LoRA 单分支；不能写成“所有指标全面提升”。`fish` 在当前自采集没有样本，
标注修正后需要重新训练并重算全表，不能继续沿用本轮数字。

### 当前统一交付权重（混合训练）

`checkpoints/finetuned/` 现在是“自采集 + FoodSeg103”混合训练按混合 val 选出的组合模型（LoRA + mask decoder）。
2026-12-28 标注返修复评后，自采 test 11 张上 mIoU 0.595 / Dice 0.692 / BoundaryF1 0.155，
公开 test 80 张上 0.544 / 0.659 / 0.296；混合 LoRA 取第 1 轮，混合 decoder 取第 2 轮。
完整三来源对比、验证口径与限制见 [`../docs/report/results.md`](../docs/report/results.md)。
