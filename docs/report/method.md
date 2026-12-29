# 3 方法与改进

本轮两条微调分支及微调前后对照统一使用 **SAM ViT-B**。MobileSAM
是额外接入的独立外部 zero-shot 基线，使用官方 `vit_t` 权重、相同 GT 点提示和评估脚本，
但不加载 ViT-B 的 LoRA 或 decoder 权重，也不是本轮训练基座。DINOv2 尚未进入本轮实验。

首先进行零样本单点提示分割：从每个有效 GT 实例内部取距离变换最大的点作为提示，
并将预测 mask 赋予该 GT 实例的类别。这是 oracle-point 协议，不包含自动目标发现或分类。
面积小于 500 像素的同类连通域不参与提示与评测；重叠预测仍按实例写入顺序覆盖。

随后开展两条独立微调分支：

1. **image encoder LoRA**：冻结 SAM 原参数，只在 image encoder 注意力层的 `qkv` / `proj`
   注入 LoRA，冻结 prompt encoder 与 mask decoder。
2. **mask decoder 微调**：冻结 image encoder 与 prompt encoder，只更新 mask decoder 原参数，
   该分支不是 LoRA。

两条分支使用相同的 train/val 划分、GT 点提示和 focal + dice loss，分别在原图尺寸上计算
验证 Dice 并选择 checkpoint。另将两条分支在同一来源下的最优权重组合评测，观察能否互补。

为比较数据来源的影响，实验设置三种训练来源：仅自采集、仅 FoodSeg103 固定子集、以及两者混合；
每种来源都重复上述 raw / decoder / LoRA / both 四种配置。公开子集与混合目录由固定脚本和随机种子生成，
详见 [`docs/experiment-plan.md`](../experiment-plan.md)。当前各组均只训练 2 epoch，属于阶段性对比；
13 张自采图完成标注返修后已重新训练与复评，但仍有两张粗标图和小样本限制，不作过强的性能外推。

补充实验使用原始 SAM 的 16×16 固定网格点自动生成实例 mask，不使用 GT 提示或类别。
评估只统计每个 GT 实例能找到的最佳 IoU 与实例召回率，单独回答自动目标发现与覆盖问题，
不与主实验的语义 mIoU 混用。
