# 4 实验设计与指标

## 4.1 实验问题与配置

实验围绕三个问题展开：原始 SAM 在给定目标位置时能否准确分割食堂食材；image encoder LoRA 与
mask decoder 微调是否改善分割；公开数据、自采数据及两者混合对跨场景泛化有什么影响。

所有模型以 SAM ViT-B 为基座。三种训练来源均比较原始 SAM、仅 decoder、仅 encoder LoRA、LoRA + decoder
四种配置。微调使用 AdamW、2 epoch、随机种子 42；decoder 学习率为 `5e-5`，可训练参数约 4.058 M，
LoRA 学习率为 `1e-4`，可训练参数约 0.442 M。decoder 分支逐实例更新，LoRA 分支对每张图的实例损失
取平均后更新。实验在本机 NVIDIA GeForce RTX 5060 Laptop GPU 上运行。

## 4.2 提示与后训练协议

主实验使用 GT 单点提示（oracle-point）：将每个有效 GT 连通域作为一个实例，在距离变换最大的内部像素
放置正点，再把输出 mask 赋予该 GT 实例的类别。该协议用于隔离分割能力与目标位置先验，不代表模型能
自动发现所有食物，也不代表 SAM 具备分类能力。预测重叠时，后写入的实例覆盖先前像素。

两条后训练分支使用相同的 train/val、提示和 focal + dice loss。encoder LoRA 只更新图像编码器注意力层的
低秩适配参数；decoder 分支冻结 image encoder 与 prompt encoder，只更新 mask decoder。组合配置在推理时
同时加载同一训练来源下按 val 选出的两条权重。

## 4.3 评价指标

主指标为 mIoU、mean Dice 和 mean Boundary F1。每张图片先对 GT 中实际出现的类别计算指标并取平均，
再对图片取平均；类别拆分则只在 GT 含该类别的图片上平均。Boundary F1 的边界容差为 2 像素。
这些指标包含 other 类，不统计背景，也不等价于分类准确率。

自动分割补充实验采用原始 SAM 的 16×16 固定网格点、单尺度自动 mask 生成，不使用 GT 提示。
对每个 GT 实例寻找 IoU 最大的自动 mask，报告 mean best IoU 及 IoU≥0.5 / 0.75 的实例召回率。
该匹配是无类别的覆盖分析，允许重复使用同一预测，因此不是语义 mIoU 或检测 mAP。

## 4.4 结果使用规则

模型只按对应 val 的训练期逐实例 Dice 选择 epoch，不根据 test 选择权重或调整超参数。标注返修后保留旧结果
作历史对照，重新训练受影响的模型并重新生成所有受影响预测。test 上的失败案例只用于误差分析和 GT 质量
修正，不用于挑选本轮模型；修正 test GT 本身可能带来复核偏差，因此仍保留小样本与人工标注限制。
