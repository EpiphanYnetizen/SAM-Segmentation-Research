# 数据协议（唯一真源）

下游三方（组员 B 的推理、组员 A 的评测、组长的 UI）只认本文件。变更需全组同步。

## 公开数据集边界

FoodSeg103 是 [GitHub 官方仓库](https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1)发布的公开数据集，不是小组自采数据。完整原始副本放在 `data/public/FoodSeg103/`，保留官方 `train/validation` 和 `0..103` 标签；实验使用 `data/public/FoodSeg103_mapped/`，它通过 `data/foodseg103_mapping.yaml` 映射为项目统一的 `0..5` 类别。两个目录都由组长私下共享，不进 Git，源目录和生成目录都不要手改。公开集不进入下面的自采集 `data/exports` 流程；固定实验子集由 `scripts/prepare_mixed_experiment.py` 生成到 `data/experiments/`（不进 Git），选样清单为 `data/manifests/foodseg103_mix_42.json`，训练配置见 [`experiment-plan.md`](./experiment-plan.md)。获取方式和本地结构见 [`../data/README.md`](../data/README.md)。

## 目录规则

```text
data/splits/{train,val,test}/
  images/<img_id>.jpg
  masks/<img_id>.png
```

- `data/exports/images/` 与 `data/exports/masks/` 是固定路径，空目录由 `.gitkeep` 占位；`.gitkeep` 不是数据，校验和切分脚本会忽略它。
- `data/annotations/` 只用于留底，转换脚本不读它；`data/splits/` 由切分脚本生成，不要手改。
- `<img_id>.png` 是单通道 uint8：
  - `0` 背景
  - `1..5` 前景类别，定义见 [`../data/categories.yaml`](../data/categories.yaml)
  - `255` ignore，推理和评测都会跳过（`evaluation/metrics.py` 默认 `ignore_labels=(0, 255)`）
- 预测 mask 与 GT mask **同名**，放在 `outputs/<run>/` 下。

## 类别

以 `data/categories.yaml` 为唯一真源。当前：1 meat / 2 fish / 3 vegetable / 4 rice / 5 other。

标注细则、Label Studio 配置与 JSON 转换命令见 [`../data/README.md`](../data/README.md)，本文件不重复。

## 标注来源与测试集隔离

- 所有进入 `data/splits` 的 GT 必须由人手工标注。
- 测试集禁止使用 SAM 输出、自动 mask、其他模型预测或任何预标注结果作为 GT。
- 允许用模型结果做标注前预览，但最终 mask 必须逐像素人工确认；测试集建议完全不使用预标注。
- 违反上述规则会使测试集不再独立，zero-shot 与 fine-tuned 的对比结果无效。

Label Studio 导出的 JSON 必须经 `scripts/labelstudio_to_masks.py` 转换后才能进入 `data/exports`。不要手工把 Label Studio 截图或整图 PNG 当作 mask。

## 接口契约

| 接口 | 路径 | 谁产出 | 谁消费 |
|---|---|---|---|
| Label Studio 导出 | 组员 A 自行存放的 JSON（位置不限） | 组员 A | `scripts/labelstudio_to_masks.py` |
| 标注产物 | `data/exports/{images,masks}/` | 组员 A | 组长验收 |
| 数据集划分 | `data/splits/{train,val,test}/` | 组员 A | 组员 B、组长 |
| 推理结果 | `outputs/<run>/` | 组员 B、组长 | 组员 A 评测、组长 UI |
| 评测指标 | `outputs/<run>_metrics.json` | 组员 A | 组长出对比表 |
| encoder checkpoint | `checkpoints/finetuned/encoder_lora/` | 组员 B | 推理与 UI |
| mask decoder checkpoint | `checkpoints/finetuned/mask_decoder.pth` | 组长 | 推理与 UI |

## 评测输入输出

```bash
python evaluation/evaluate.py --gt data/splits/val --pred outputs/zero_shot --out outputs/zero_shot_metrics.json
```

输出 JSON：`n`、`summary`（mIoU / meanDice / meanBoundaryF1）、`min_instance_area`、
`extra_predictions`、`per_image`。默认过滤面积小于 500 像素的 GT 同类连通域，
必须与推理提示使用同一阈值。
