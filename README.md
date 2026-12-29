# SAM-Segmentation-Research

> 深度学习课程项目 · Research Track No.2 · Large Visual Model
> 核心研究问题：Does Segment Anything work on all cases?

## 阅读入口

| 你是谁 | 第一步 | 你负责的目录 | 你要交的东西 |
|---|---|---|---|
| 组长（黄闻喆） | [`team-plan.md`](./team-plan.md) | `app/` `docker/` `scripts/`，以及 `model/train_mask_decoder.py` | mask decoder 微调、消融实验、演示 UI、开题 PPT/视频、报告串稿 |
| 组员 B（葛瀚然） | [`model/README.md`](./model/README.md) | `model/`（`train_mask_decoder.py` 除外） | SAM 加载与 zero-shot 推理、image encoder LoRA、checkpoint |
| 组员 A（曹庆科） | [`data/README.md`](./data/README.md) → [`evaluation/README.md`](./evaluation/README.md) | `data/`、`evaluation/` | 自采图片与标注、数据集划分、指标计算、失败案例 |

成员之间通过接口交接，接口定义见 [`docs/data-protocol.md`](./docs/data-protocol.md)，谁产出、谁消费均需在文档中记录，避免口头约定造成偏差。

## 项目要做什么

一句话：在公开数据集 FoodSeg103 和自采食堂数据集上研究 SAM 的分割失败边界，再分别微调 image encoder（LoRA）和 mask decoder，用 mIoU / Dice / 边界 F1 对比原始 SAM、MobileSAM 外部基线与微调模型，最后提供点提示分割演示 UI。

```text
公开 FoodSeg103 ─→ 公开集实验 ─┐
                               ├→ zero-shot vs 两条微调 → 分别评测 → 对比表 → 报告
自采照片 → 标注 → 自采集实验 ──┘
```

公开集完整副本由组长保管并私下共享；下载不方便时直接找组长获取。公开集和自采集的图片、mask 都不进 Git，放置位置和类别规则见 [`data/README.md`](./data/README.md)。

## 当前实现状态

### 已实现（安装依赖后可直接运行）

| 模块 | 用途 |
|---|---|
| `scripts/labelstudio_to_masks.py` | 将 Label Studio 导出的 JSON 转成 `data/exports/{images,masks}` |
| `scripts/validate_dataset.py` | 校验图片与 mask 配套、尺寸一致、类别合法、重复图片 |
| `scripts/split_dataset.py` | 将 `data/exports` 划分为 `data/splits/{train,val,test}` |
| `scripts/audit_dataset.py` | 统计类别覆盖、碎小连通域和需要优先复核的图片，不修改标注 |
| `scripts/prepare_mixed_experiment.py` | 固定抽取 FoodSeg103 子集（80/20/80，seed 42），并生成 `public` / `mixed` 实验目录（不进 Git） |
| `scripts/run_matrix_inference.py` | 对 raw / decoder / lora / both 四种配置统一跑 val 与两个 test 的推理和评估 |
| `scripts/summarize_matrix.py` | 汇总 `outputs/matrix` 下所有 `metrics.json`，生成三来源对比表 |
| `scripts/render_failure_cases.py` | 按 mIoU 初筛低分图片，生成原图 / GT / 预测并排图和人工复核清单 |
| `scripts/convert_masks.py` | 将其他工具导出的 PNG mask 规整为 0..5 类别（Label Studio 流程不需要） |
| `model/zero_shot_inference.py` | 加载 SAM 按 GT 单点提示推理（oracle-point，不是自动实例分割）；`--lora-dir` / `--decoder-ckpt` 可评测两条微调分支 |
| `model/automatic_inference.py` | 原始 SAM 固定网格点自动实例分割；配合 `evaluation/evaluate_automatic.py` 单独评估实例覆盖 |
| `evaluation/evaluate.py` | 对齐 GT 与预测 mask，输出 mIoU / Dice / 边界 F1 |
| `scripts/run_ablation.py` | 汇总多份评测结果，生成 Markdown 对比表 |
| `model/quick_demo.py` | 不依赖标注，单图验证权重与显卡（点提示或自动模式） |
| `app/main.py` | Gradio 点提示演示：默认加载统一微调权重，返回叠加 mask 与 score |
| `model/train_mask_decoder.py` | mask decoder 训练循环：冻结 encoder/prompt，focal+dice，保存 checkpoint |
| `model/train_lora.py` | image encoder LoRA 训练、原图尺寸验证、adapter 保存 |

两条训练流程均已完成真实数据实验，三来源对比实验也已完成。统一交付权重（`checkpoints/finetuned/`）现在是“自采集 + FoodSeg103”混合训练、按混合 val 选出的组合模型，网页默认加载它；首版自采集单集权重备份在本地 `checkpoints/finetuned_self_only/` 作对照（两者都不进 Git）：

- `checkpoints/finetuned/encoder_lora/`
- `checkpoints/finetuned/mask_decoder.pth`

MobileSAM 也已使用官方 `vit_t` 权重完成同协议外部 zero-shot 基线；它不加载本项目 ViT-B 的
LoRA 或 decoder 权重。安装与复现命令见 [`model/README.md`](./model/README.md)，结果见
[`docs/report/results.md`](./docs/report/results.md)。

训练前先跑自检：

```powershell
python model\train_lora.py --check
python model\train_mask_decoder.py --check
```

## 推进顺序

1. 组员 A：按 [`data/README.md`](./data/README.md) 用 Label Studio 标注，导出 JSON 后用 `scripts/labelstudio_to_masks.py` 转成 PNG mask，再划分 `data/splits/{train,val,test}`。
2. 组员 B：安装 `model/requirements.txt`，下载权重，在 `val` 上运行 `model/zero_shot_inference.py`。
3. 组员 A：运行 `evaluation/evaluate.py`，产出第一份 `outputs/zero_shot_metrics.json` 基线。
4. 组员 B：训练 image encoder LoRA，产出 adapter，并只在 `val` 上选择 checkpoint。
5. 组长：训练 mask decoder，使用同一数据划分和提示协议做消融对比。
6. 组长：运行 `app/main.py` 做演示；标注修正后必须重新转换、训练和评测，并在保持测试集隔离的前提下更新划分，旧结果不能沿用。

> `data/exports/images`、`data/exports/masks`、`data/annotations`、`data/splits` 已建好；空目录用 `.gitkeep` 占位，真实数据不会进 Git。


## 常用命令

```powershell
# 标注 JSON -> PNG mask（JSON 和图片位置不限）
python scripts\labelstudio_to_masks.py --export <导出的.json> --image-dir <原图目录> --out data\exports

# 校验、划分
python scripts\validate_dataset.py --data-dir data\exports
python scripts\split_dataset.py --data-dir data\exports --out data\splits

# 只读审查：类别覆盖与碎小连通域，不会修改 mask
python scripts/audit_dataset.py --data-dir data/exports --out outputs/dataset_audit.json

# zero-shot 推理、评测
python model\zero_shot_inference.py --checkpoint checkpoints\sam_vit_b_01ec64.pth --data-dir data\splits\val --out outputs\zero_shot
python evaluation\evaluate.py --gt data\splits\val --pred outputs\zero_shot --out outputs\zero_shot_metrics.json

# 微调后推理（单独分支）
python model\zero_shot_inference.py --data-dir data\splits\val --lora-dir checkpoints\lora\encoder\<run_id> --out outputs\finetuned
python model\zero_shot_inference.py --data-dir data\splits\val --decoder-ckpt checkpoints\lora\mask_decoder\<run_id>\mask_decoder.pth --out outputs\mask_decoder_v1

# 同时加载两条分支的统一交付权重
python model\zero_shot_inference.py --data-dir data\splits\val --lora-dir checkpoints\finetuned\encoder_lora --decoder-ckpt checkpoints\finetuned\mask_decoder.pth --out outputs\finetuned_combined

# 汇总对比表
python scripts\run_ablation.py --metrics outputs\zero_shot_metrics.json outputs\finetuned_metrics.json --out outputs\ablation_table.md

# 三来源对比：准备数据 → 按 docs/experiment-plan.md 完成 6 组训练 → 推理评估
python scripts\prepare_mixed_experiment.py
python scripts\run_matrix_inference.py
python scripts\summarize_matrix.py --out outputs\matrix\summary.md

# GT 或权重已更新时，强制重跑旧输出，不要复用旧预测
python scripts\run_matrix_inference.py --sources self mixed --force

# 固定 16x16 网格点自动分割补充实验
python model\automatic_inference.py --data-dir data\splits\test --out outputs\automatic\self_test\preds
python evaluation\evaluate_automatic.py --gt data\splits\test --pred outputs\automatic\self_test\preds --out outputs\automatic\self_test\metrics.json

# 只重算已有预测的指标；同时生成 per_class.md
python scripts\run_matrix_inference.py --evaluate-only
python scripts\summarize_matrix.py --out outputs\matrix\summary.md

# 失败案例候选图（图片不进 Git，人工复核后再写入报告）
python scripts\render_failure_cases.py --gt data\splits\test --pred outputs\matrix\mixed\both\self_test\preds --out outputs\failure_cases\mixed_both_self_test --limit 6
```

## 硬节点

| 日期 | 事项 | 状态 |
|---|---|---|
| 10/11 | 报名邮件，主题 `深度学习_黄闻喆_曹庆科_葛瀚然_选题_2` | 已发送 |
| **10/25** | **交 `开题报告.ppt`（恰好 3 页）+ `开题报告.mp4`（3 分钟）** | 已完成（成品在本地，按课程要求单独提交） |
| 10/25 后 | zero-shot 跑通 → 双分支微调 → 消融 → 最终报告 | 进行中 |

提交物（PPT、视频、演讲稿）不进 Git，组内自行备份。

## 进度看板

- [x] 仓库骨架、分工、接口契约
- [x] 报名邮件已发送
- [x] 开题 PPT（3 页）+ 视频（3 分钟）
- [x] 数据工具链（JSON 转 mask → 校验 → 7:1:2 划分）
- [x] zero-shot 推理脚本与评测指标
- [x] 三人：返修 13 张自采标注（train 4 / val 3 / test 6），保持原 split 不变；鱼类由公开集补足
- [x] 组员 B：实现 `train_lora.py`，产出 encoder LoRA
- [x] 组长：接入 Gradio 点提示演示
- [x] 组长：实现并跑通 `train_mask_decoder.py` 真实数据训练
- [x] 三人：完成首版 `zero-shot vs fine-tuned` 对比表（标注复核前仅作初步结果）
- [x] 三人：完成 FoodSeg103 公开集实验与三来源对比（固定 80/20/80 子集，结果见 `docs/report/results.md`）
- [x] 三人：完成各类别指标与失败案例候选图（图鉴待人工确认）
- [x] 三人：完成固定 16×16 网格点自动分割补充实验及实例覆盖指标
- [x] 组长：完成 MobileSAM 同协议外部 zero-shot 基线（自采 11 张、公开 80 张）
- [x] 组长：按最新课程说明完成 CVPR 2026 英文初版报告（LaTeX 源文件见 `paper/`）
- [ ] 三人：人工确认返修后的失败案例图鉴，完成答辩演示
- [ ] 组长：复核英文初稿的图表与引用，完成最终版 PDF

## 当前结果边界

- 自采集现有 57 张图；`fish` 类别为 0 张。公开子集已按约 20% 含鱼分层抽取，鱼类别只在公开数据上被训练/评估，自采鱼类性能未知。
- 已按统一食材级口径返修 13 张自采图；`137a885a`、`0bbbcd82` 两张粗标图因自动重写风险较高而保留，
  限制与备份见 `docs/annotation-fixes.md`。
- 面积小于 500 像素的 GT 连通域不参与提示和评测；这只是统一实验口径，不会修复错误类别或错误轮廓。
- 返修后已完成重训与复评，三来源结果见 [`docs/report/results.md`](./docs/report/results.md)：公开 test 上最好的是
  仅公开训练的 LoRA + decoder（mIoU 0.591 / Dice 0.695）；自采 test 上最高是混合训练的
  LoRA + decoder（0.595 / 0.692，仅 11 张，波动大）。旧矩阵保存在本地
  `outputs/archive/pre_annotation_fix/matrix/`，新旧 GT 不同，不直接比较差值。
- 类别拆分显示公开 test 的总体提升主要来自 vegetable 和 other，meat / fish / rice 未同步提升；不能把总体提升写成所有类别都提升。
- 主评测是 **GT 点提示分割**，不是自动分类；补充的固定网格点实验已完成，自采 / 公开 test 的
  Recall@IoU 0.5 分别为 0.228 / 0.464，说明自动发现食材仍困难。返修后的失败案例候选已重新生成，
  具体归因仍需逐张人工确认。
- MobileSAM 同协议外部基线在自采 / 公开 test 上的 mIoU 分别为 0.325 / 0.440，Dice 为
  0.414 / 0.539，区域分数略低于原始 ViT-B；本轮没有测量运行速度，不能据此声称它更快或全面更差。
- 公开子集清单见 `data/manifests/foodseg103_mix_42.json`；`data/experiments/` 与 `outputs/` 均不进 Git，换机器需重跑 `prepare_mixed_experiment.py` 与训练/评估命令。

## 环境准备

训练和评测统一使用仓库根目录的 `.venv`，PyCharm 的解释器也指向它。三个人装同一套依赖，避免版本漂移。Label Studio 是唯一例外，建议装在独立环境，避免 Django 等依赖污染训练环境。

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows；Linux/macOS 用 source .venv/bin/activate
pip install -r requirements.txt
```

| 角色 | 额外安装 |
|---|---|
| 组员 A | Label Studio（建议独立环境，见 [`data/README.md`](./data/README.md)） |
| 组员 B | `pip install -r model/requirements.txt` |
| 组长（要跑 UI） | `pip install -r app/requirements.txt` |
| 复现 MobileSAM 外部基线 | `pip install -r model/requirements-mobilesam.txt` |

当前项目 `.venv` 使用 Python 3.10。Windows GPU 环境在 `model/requirements.txt` 中固定为
`torch==2.11.0+cu128` 与 `torchvision==0.26.0+cu128`，并使用 PyTorch cu128 索引。
组员应统一 Python 与依赖版本；如果显卡或驱动不支持该组合，先全组确认后再整体调整，不要各自混装。

验证环境：

```bash
python -c "import torch, segment_anything; print(torch.__version__, torch.cuda.is_available())"
```

## 仓库规则

1. 禁止 force push `main`。
2. 分支命名 `feature/<角色>-<简短描述>`，例如 `feature/a-label-export`、`feature/b-lora-train`。
3. **只改自己的目录**；`docs/` 和根目录由组长统一汇总，避免三个人同时改同一个文件。
4. 大文件一律不进 git：模型权重、原始照片、视频、PPT、checkpoints 都已写进 `.gitignore`。
5. 交付物命名严格按课程要求：`开题报告.ppt`、`开题报告.mp4`。

## 模块边界

- `data/`：只生产 `data/splits`，不碰模型。
- `model/`：只生产预测 mask 和 checkpoint，不算指标。
- `evaluation/`：只消费 GT 和预测 mask，产出 metrics JSON。
- `app/`：只读模型推理接口和 `outputs/`，不训练、不评测。
- `scripts/`：共享编排脚本，输入输出用 CLI 参数显式声明。
- `docker/`：可选部署文件，不参与训练主流程。
- `docs/`：课程要求、数据协议、实验计划、UI 设计与报告分章。
- `paper/`：课程要求的 CVPR 2026 全英文初版报告、参考文献与论文图生成脚本。
- `tests/`：自动测试，检查数据工具、指标、训练和推理接口。
- `outputs/`：本地预测、指标、日志和归档，除说明文件外不进 Git；目录总览见 [`outputs/README.md`](./outputs/README.md)。
- `checkpoints/`：本地模型权重，不进 Git。

## 文档地图

| 文件 | 内容 | 谁维护 |
|---|---|---|
| [`team-plan.md`](./team-plan.md) | 分工、贡献值、周计划、风险预案 | 组长 |
| [`docs/project-brief.md`](./docs/project-brief.md) | 课程 PDF 原文逐条摘录 | 组长 |
| [`docs/data-protocol.md`](./docs/data-protocol.md) | 目录、命名、类别契约（唯一真源） | 组长 |
| [`docs/experiment-plan.md`](./docs/experiment-plan.md) | 三个实验怎么设计 | 组长 |
| [`app/README.md`](./app/README.md) | Gradio 最小演示启动 | 组长 |
| [`docs/app-design.md`](./docs/app-design.md) | UI/API/Docker 设计 | 组长 |
| [`docs/report/`](./docs/report) | 最终报告分章草稿 | 全员写，组长串稿 |
| [`paper/`](./paper) | CVPR 2026 英文初版报告与 26 篇参考文献 | 组长 |

## 报告分章

| 章节 | 文件 | 负责人 |
|---|---|---|
| 1 背景与问题定义 | [`docs/report/background.md`](./docs/report/background.md) | 组长 |
| 2 数据来源与预处理 | [`docs/report/data.md`](./docs/report/data.md) | 组员 A |
| 3 方法与改进 | [`docs/report/method.md`](./docs/report/method.md) | 组员 B + 组长 |
| 4 实验设计与指标 | [`docs/report/experiments.md`](./docs/report/experiments.md) | 组长 |
| 5 结果与失败案例 | [`docs/report/results.md`](./docs/report/results.md) | 组员 A |
| 6 讨论与结论 | [`docs/report/discussion.md`](./docs/report/discussion.md) | 组长 |

## 技术栈

| 层 | 技术 |
|---|---|
| 分割模型 | `segment-anything`（SAM ViT-B 训练基座）；MobileSAM 仅作独立 zero-shot 外部基线 |
| 微调 | PyTorch + `peft`（LoRA） |
| 标注 | Label Studio |
| 评测 | NumPy + SciPy，指标在 `evaluation/metrics.py` 自己实现，不用黑盒 |
| UI | Vue 3 + FastAPI（Gradio 保留为最小演示） |
| 部署 | 本地 Python；Docker Compose 可选 |
| 硬件 | 训练建议 ≥8G 显存（不足可租用算力）；4G 显存只够推理和单图 demo |
