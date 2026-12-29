# 实验方案

## 实验 1：zero-shot 基线

- 组别：`val`。
- 提示：每个 GT 实例做单点提示，点取实例内部距离变换最大处（凹形物体的质心会落到物体外，
  用质心会低估 SAM 能力）；预测掩码归 GT 类别。
- 小区域：GT 提示与评测统一使用 `min_instance_area=500`，指标 JSON 必须记录该值。
- 指标：mIoU、mean Dice、mean Boundary F1。

> 本实验是 **oracle-point / prompted segmentation**：提示点来自 GT mask，回答的是
> “已知每个菜品实例的位置时，SAM 能否把它分割出来”，**不能**回答“SAM 能否自动发现
> 并分割图中所有菜品”。报告、PPT 和答辩必须写明提示协议，不能把该指标表述成自动
> 实例分割能力。自动模式（网格点或自动 mask）只能作为补充实验单独报告。

> 重叠处理：当前推理按实例顺序写入 mask，重叠像素归后写入的类别；遮挡或菜品重叠时
> 会引入类别偏差。后续可按 SAM score 或实例面积归属，并单独统计实例级指标。

微调后的复测必须用同一套提示与同一份 `val`，否则两条曲线不可比。

## 实验 2：后训练（两条分支并行）

同一个基座、同一份 `data/splits/train`，两个人各跑一条线，最后对比：

| 分支 | 脚本 | 负责人 | 冻结什么 |
|---|---|---|---|
| image encoder LoRA | `model/train_lora.py` | 组员 B | image encoder 主体，只训 LoRA 适配器 |
| mask decoder 微调 | `model/train_mask_decoder.py` | 组长 | image encoder + prompt encoder，只训 mask decoder |

- 组别：`train` -> `val` 复测。
- 两条分支共用数据、提示和 focal + dice loss；mask decoder 分支是全参数更新该模块，不是 LoRA。
- 变量：LoRA rank、冻结点、target_modules、学习率。首版两条分支均训练 2 epoch，学习率分别为
  `1e-4` 与 `5e-5`，不能写成“所有超参数完全相同”。
- 仅根据 `val` 选择 epoch；验证 Dice 在原图尺寸上计算。`test` 已用于首版工程验证，后续不得根据它调参。
- 结论不预设；微调不涨也允许写进报告。

## 实验 3：失败案例定性

按四个错误模式分组：小目标、遮挡/重叠、低对比度/反光、细长/透明。每类挑 3-5 张可视化，形成失败案例图鉴。

## 实验 4：公开集与三来源对比

### 固定公开子集

- 从 FoodSeg103 官方训练集抽 80 张 train + 20 张 val，从官方 validation 抽 80 张 test。
- 固定随机种子 `42`，按 `fish_fraction=0.2` 分层抽样（每个 split 中约 20% 图片含鱼），保证鱼类别有覆盖。
- 抽样脚本 `scripts/prepare_mixed_experiment.py`，清单见 `data/manifests/foodseg103_mix_42.json`。
- 生成的目录在 `data/experiments/foodseg103_mix_42/`，已被 Git 忽略，不进仓库；其他人运行同一脚本并放入完整 FoodSeg103 后可得到同一份清单。

类别覆盖（按 mask 像素实际出现统计，1 meat / 2 fish / 3 vegetable / 4 rice / 5 other）：

| split | 图片 | meat | fish | vegetable | rice | other |
|---|---:|---:|---:|---:|---:|---:|
| public/train | 80 | 27 | 16 | 51 | 9 | 67 |
| public/val | 20 | 9 | 4 | 15 | 2 | 12 |
| public/test | 80 | 41 | 16 | 65 | 6 | 62 |

### 三种训练来源

| 来源 | train | val |
|---|---|---|
| 仅自采集 | `data/splits/train`（40 张，无鱼） | `data/splits/val`（6 张） |
| 仅公开 | `public/train`（80 张） | `public/val`（20 张） |
| 混合 | `mixed/train` = 公开 train + 自采 train（120 张） | `mixed/val` = 公开 val + 自采 val（26 张） |

每个来源都比较 4 种模型配置：原始 SAM（raw）、只微调 mask decoder、只训练 image encoder LoRA、两条分支组合（both，同一来源的 LoRA + decoder 权重同时加载）。训练超参与实验 2 相同（decoder `lr=5e-5`，LoRA `lr=1e-4`，2 epoch，seed 42，`min_instance_area=500`）。

### 选择与报告规则

- 每个微调模型只按各自来源的 `val` 选择 checkpoint；`self test` 与 `public test` 不参与任何调参。
- 最终同时报告两个测试集：自采 test（11 张）看真实食堂场景，公开 test（80 张）看公开数据分布。
- 混合训练的模型同样在自采 test 与公开 test 上分别评估，用来判断公开数据是否帮助食堂场景、以及自采数据是否拖累公开场景。
- 提示协议不变：仍是 GT 单点提示（oracle-point），不是自动发现目标，也不是自动分类。自动 mask / 网格点实验与主表分开报告。

### 复现命令

```powershell
# 1. 生成固定公开子集与混合目录（不进 Git）
python scripts\prepare_mixed_experiment.py

# 2. 训练：对 public、mixed 各跑一次 decoder 和 LoRA（self 同理，--data-dir 换 data\splits）
python model\train_mask_decoder.py --data-dir data/experiments/foodseg103_mix_42/public/train --val-dir data/experiments/foodseg103_mix_42/public/val --out outputs/matrix/public/decoder --epochs 2 --lr 5e-5
python model\train_lora.py --data-dir data/experiments/foodseg103_mix_42/public/train --val-dir data/experiments/foodseg103_mix_42/public/val --out outputs/matrix/public/lora --epochs 2 --lr 1e-4

# 3. 统一推理 + 评测，生成 outputs/matrix 下的 metrics.json
python scripts\run_matrix_inference.py

# 4. 汇总对比表
python scripts\summarize_matrix.py --out outputs/matrix/summary.md

# 5. 只重算已有预测的类别指标；生成失败案例候选图
python scripts\run_matrix_inference.py --evaluate-only
python scripts\summarize_matrix.py --out outputs/matrix/summary.md
python scripts\render_failure_cases.py --gt data\splits\test --pred outputs\matrix\mixed\both\self_test\preds --out outputs\failure_cases\mixed_both_self_test --limit 6
```

汇总会同时生成 `per_class.md`；失败案例脚本只做低分初筛，错误类型与 GT 正确性必须人工看图确认。
结果见 [`docs/report/results.md`](./report/results.md)。

## 实验 5：固定网格点自动分割补充

- 仅使用原始 SAM，16×16 固定网格点，`crop_n_layers=0`，不使用 GT 提供提示点、框或类别。
- 输出是自动实例编号；每个有效 GT 实例独立寻找 IoU 最大的自动 mask，报告 mean best IoU 与
  IoU≥0.5 / 0.75 的实例召回率。
- 该实验回答“不给人工点，SAM 能否自动发现并覆盖目标”，不回答自动分类，也不是检测 mAP。
  不允许与 oracle-point 主表的语义 mIoU 作数值上的直接优劣比较。

```powershell
python model/automatic_inference.py --data-dir data/splits/test --out outputs/automatic/self_test/preds
python evaluation/evaluate_automatic.py --gt data/splits/test --pred outputs/automatic/self_test/preds --out outputs/automatic/self_test/metrics.json
python model/automatic_inference.py --data-dir data/experiments/foodseg103_mix_42/public/test --out outputs/automatic/public_test/preds
python evaluation/evaluate_automatic.py --gt data/experiments/foodseg103_mix_42/public/test --pred outputs/automatic/public_test/preds --out outputs/automatic/public_test/metrics.json
```

## 实验 6：MobileSAM 同协议外部基线

- 使用官方 MobileSAM `vit_t` 权重，不参与本项目训练，也不加载 ViT-B 的 LoRA / decoder 权重。
- 与原始 SAM 使用完全相同的 GT 单点提示、`min_instance_area=500` 和 `evaluation/evaluate.py`。
- 目的是增加一个独立外部参照，不是比较推理速度；本轮没有进行速度或显存 benchmark。
- 输出保存在本地 `outputs/baselines/mobile_sam/{self_test,public_test}/`，不进 Git。

```powershell
# 独立依赖仍安装到项目 .venv；权重放到 checkpoints/mobile_sam.pt
.venv\Scripts\python.exe -m pip install -r model\requirements-mobilesam.txt

# 自采 test
.venv\Scripts\python.exe model\zero_shot_inference.py --model-type vit_t --checkpoint checkpoints\mobile_sam.pt --data-dir data\splits\test --out outputs\baselines\mobile_sam\self_test\preds
.venv\Scripts\python.exe evaluation\evaluate.py --gt data\splits\test --pred outputs\baselines\mobile_sam\self_test\preds --out outputs\baselines\mobile_sam\self_test\metrics.json

# 公开 test
.venv\Scripts\python.exe model\zero_shot_inference.py --model-type vit_t --checkpoint checkpoints\mobile_sam.pt --data-dir data\experiments\foodseg103_mix_42\public\test --out outputs\baselines\mobile_sam\public_test\preds
.venv\Scripts\python.exe evaluation\evaluate.py --gt data\experiments\foodseg103_mix_42\public\test --pred outputs\baselines\mobile_sam\public_test\preds --out outputs\baselines\mobile_sam\public_test\metrics.json
```

实测自采 test：mIoU 0.325 / Dice 0.414 / BF1 0.189；公开 test：0.440 / 0.539 / 0.276。
两套评测均无缺失或多余预测，具体数值以对应 `metrics.json` 为准。

## 对比表

自采集首版对比表由 `scripts/run_ablation.py` 从多份 metrics JSON 生成；三来源矩阵由 `scripts/summarize_matrix.py` 生成。单份表格都是按 mIoU 排序或按来源分组，不能只挑最好的一行写结论。

```bash
python scripts/run_ablation.py --metrics outputs/zero_shot_metrics.json outputs/finetuned_metrics.json outputs/mask_decoder_v1_metrics.json --out outputs/ablation_table.md
```
