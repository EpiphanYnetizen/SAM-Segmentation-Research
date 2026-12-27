# 数据与标注（组员 A · 曹庆科）

本模块负责将采集的照片转换为模型可直接使用的 `images/` 与 `masks/`，并划分为 train/val/test。
本模块产出是组员 B 与组长的上游输入，规则如需调整，**变更前须在全组同步**。

## 公开数据集：FoodSeg103

课程最终论文要求至少使用一个公开数据集和一个自采数据集。本项目公开集选用
[FoodSeg103](https://github.com/LARC-CMU-SMU/FoodSeg103-Benchmark-v1)，它包含 7,118 张图片、
103 个食材类别和像素级 mask；官方划分为 4,983 张训练图片和 2,135 张验证图片。
**它就是上述 GitHub 官方仓库发布的数据集，不是我们小组自己拍摄的数据。**

- 本地统一放在 `data/public/FoodSeg103/`，整个 `data/public/` 已被 Git 忽略，不要提交图片、mask 或 Parquet 文件。
- 组长黄闻喆保存一份完整副本。**下载不方便的组员直接找组长私发，收到后放到上述路径即可，不需要每个人重复下载。**
- 本地文件通过 [Hugging Face 镜像](https://huggingface.co/datasets/EduardoPacheco/FoodSeg103)下载；镜像只是下载渠道，数据集来源仍是 FoodSeg103 GitHub 官方项目。
- 公开集实验统一使用项目类别：`0` 背景、`1` 肉、`2` 鱼、`3` 青菜、`4` 米饭、`5` 其他食物、`255` 忽略。其中 `1..4` 是四类目标，`5 other` 是项目原有的兜底类。
- 原始 `0..103` mask 和 `id2label.json` 保持不动，方便核对；实验使用由它们生成的 `data/public/FoodSeg103_mapped/`。
- 公开集不是组员 A 的人工标注产物，不要放进 `data/raw/`、`data/annotations/` 或 `data/exports/`，也不要用自采集的转换脚本覆盖它。

本地副本已经整理为以下结构，图片与 mask 按文件名一一对应：

```text
data/public/FoodSeg103/
  train/
    images/           # 4,983 张官方训练图片
    masks/            # 对应的单通道 PNG mask
  validation/
    images/           # 2,135 张官方验证图片
    masks/            # 对应的单通道 PNG mask
  parquet/            # 下载的 4 个原始分片，保留用于核对和传输
  metadata/           # 每张图的类别编号、尺寸等基本信息
  id2label.json       # FoodSeg103 的 0..103 类别对照表

data/public/FoodSeg103_mapped/
  train/
    images/           # 与原始训练图片相同
    masks/            # 映射为项目类别 0..5 的训练 mask
  validation/
    images/           # 与原始验证图片相同
    masks/            # 映射为项目类别 0..5 的验证 mask
```

组员 A 不需要标注公开集。`FoodSeg103/` 是完整原始源数据，不要手工增删；`FoodSeg103_mapped/` 是生成的实验副本，也不要手工修改。映射规则保存在 `data/foodseg103_mapping.yaml`：

- `1 meat`：牛排、猪肉、鸡鸭、香肠、炸肉、羊肉（原始编号 46–51）。
- `2 fish`：鱼（54）；螃蟹、贝类、虾归入 `other`，不当作鱼。
- `3 vegetable`：玉米和蔬菜、菌菇、海藻类（59、69–101）。
- `4 rice`：米饭（66）；面条、意面、面包归入 `other`。
- `5 other`：其余食物，包括水果、甜点、饮料、鸡蛋、豆腐、汤、混合菜等。
- `255 ignore`：保留给以后明确无法判断的区域；当前没有原始类别映射到 255。

映射表覆盖全部 104 个原始编号（背景 + 103 个食材类），修改时必须保持每个编号只出现一次。需要重新生成时在仓库根目录运行：

```powershell
python scripts\map_foodseg103.py
```

脚本只重建 `data/public/FoodSeg103_mapped/`，不会修改原始 `FoodSeg103/`。
本地 JPG 已按 EXIF 信息转正，保证程序读入的图片方向与 mask 一致；未经修改的原始下载分片仍保留在 `parquet/`。

### 固定公开子集（三来源实验用）

完整 FoodSeg103 有 7,118 张，课程实验不直接全量训练，而是用固定脚本抽一个可复现的小子集：

- 官方训练集抽 80 张 train + 20 张 val，官方 validation 抽 80 张 test；`seed=42`，每个 split 约 20% 图片含鱼。
- 生成的目录在 `data/experiments/foodseg103_mix_42/`（已被 Git 忽略）：
  `public/{train,val,test}` 是抽出的公开子集，`mixed/{train,val}` 是公开子集与 `data/splits` 自采数据的合并副本。
- 抽中的图片清单保存在 `data/manifests/foodseg103_mix_42.json`（进 Git），记录文件名、类别覆盖和来源。
- 需要本地已有 `data/public/FoodSeg103_mapped/`、`data/public/FoodSeg103/metadata/` 与 `data/splits/`，然后运行：

```powershell
python scripts\prepare_mixed_experiment.py
```

脚本不会改 `data/public/` 或 `data/splits/` 原始内容，只写 `data/experiments/`。不要手工修改生成结果；要换子集大小或随机种子时改命令行参数并同步更新文档。

FoodSeg103 用于公开数据实验，下面的 Label Studio 流程只针对自采食堂照片。

## 自己拍的照片放哪里

**是，自己拍摄的原始 JPG/PNG 照片统一放 `data/raw/`。** 但 `raw/` 只是原图归档处，脚本不会自动读取它；Label Studio 标注时可以直接从这里选图。

自采数据的完整流向是：

```text
自己拍的照片
  → data/raw/                         原始照片归档
  → 在 Label Studio 中勾勒食物轮廓并选择类别
  → 导出 JSON，放 data/annotations/   标注记录留底
  → 运行 labelstudio_to_masks.py
  → data/exports/images/ + masks/     转换后的原图和 PNG mask
  → data/splits/                      划分 train / val / test
```

`annotations/` 保存的是 **Label Studio 导出的 JSON 标注记录**，里面记录每张图画了哪些区域、区域属于什么类别。它不是照片，也不是最终的 mask；保留它是为了以后修改标注或重新转换。

### mask 是什么

mask 是与原图**尺寸相同、文件名对应**的单通道 PNG，用来表示“每个像素属于什么类别”。可以把它理解成人工标注的标准答案：

- 自采集：`0` 背景、`1` 肉、`2` 鱼、`3` 青菜、`4` 米饭、`5` 其他食物、`255` 忽略。
- FoodSeg103 原始文件：类别值 `0..103`，对照表为 `id2label.json`。
- FoodSeg103 实验副本：读取 `FoodSeg103_mapped/`，类别值已映射为项目中相同的 `0..5`。
- 训练和评测会读取 mask；普通看图软件打开时可能接近全黑，因为像素值 `1..5` 本身很暗，不代表文件是空的。
- 一张原图只对应一张 mask；同一张图里的多个食物和不同类别都记录在这张 PNG 中。

## 目录

```text
data/
  public/
    FoodSeg103/       # 公开数据集完整副本，仅保存在本地，不进 Git
    FoodSeg103_mapped/# 映射到项目 0..5 类别的实验副本，不进 Git
  raw/
    .gitkeep            # 占位文件；照片放这里或你自己的目录，内容 git 忽略
  annotations/
    .gitkeep            # 占位文件；Label Studio JSON 可放这里，内容 git 忽略
  exports/
    images/
      .gitkeep          # 占位文件；转换后的原图放这里
    masks/
      .gitkeep          # 占位文件；转换后的 mask 放这里
  splits/               # 由 scripts/split_dataset.py 生成
    .gitkeep
  experiments/          # 由 scripts/prepare_mixed_experiment.py 生成的公开子集/混合副本，内容 git 忽略
  manifests/            # 公开子集的选样清单（纯 JSON，进 Git）
    foodseg103_mix_42.json
  categories.yaml       # 类别清单，唯一真源
```

`.gitkeep` 只是让 Git 保留空文件夹，不是数据，不要删，也不要把它当图片。

## 路径是固定的

- `data/exports/images/` 和 `data/exports/masks/` 是固定路径。`validate_dataset.py` 和 `split_dataset.py` 默认都读 `data/exports`。
- 如果你把输出目录改成别的名字，必须同时给校验和切分脚本传 `--data-dir` 和 `--out`；后续训练、评测文档默认仍按 `data/exports`，所以**不建议改**。
- `data/annotations/` 只是留底，没有任何脚本读它，名字可以不同；但为了组内一致，建议沿用。
- `data/raw/` 只是归档，脚本不读；照片放你自己的目录也可以。
- `data/splits/` 由脚本生成，不要手动重命名或移动。
- 真实图片、mask、JSON 都不会进 Git，只有 `.gitkeep` 和文档会进 Git。

## 目录里放什么

| 内容 | 放哪 | 是否必须 |
|---|---|---|
| 原始照片 | `data/raw/` 或你自己的目录 | 否 |
| Label Studio 导出的 JSON | `data/annotations/` 或你自己的目录 | 否 |
| 转换后的原图 | `data/exports/images/` | 是 |
| 转换后的 mask | `data/exports/masks/` | 是 |
| 划分结果 | `data/splits/` | 由脚本生成 |

## 交付物

| 交付 | 路径 | 消费方 |
|---|---|---|
| 待标注照片 | 由你自行存放，不要提交到 Git | Label Studio |
| 标注产物 | `data/exports/images/` 与 `data/exports/masks/` | 组长验收 |
| 数据集划分 | `data/splits/{train,val,test}/` | 组员 B 训练、本模块评测 |
| 指标结果 | `outputs/*_metrics.json` | 组长汇总对比表 |

## 照片格式要求

照片放在你自己的目录，不要直接提交到仓库。如果需要在仓库内归档，放 `data/raw/`，该目录已被 git 忽略。

- 格式：`.jpg`（优先）或 `.png`；不使用 iPhone 默认的 `.heic`、`.raw`、`.dng`。
- 尺寸：保留原图，或统一缩放至长边 1024-2048；同一批次避免混合横竖比例。
- 命名：`<场景>_<日期>_<序号>.jpg`，例如 `canteen_20261020_001.jpg`。
- 拍摄：不使用滤镜、美颜、裁剪或拼接；同一菜品不连续拍摄大量近似图。
- 不拍摄人脸。
- 单张照片尽量包含 3-8 个可标注食物实例，以提升单位标注成本下的样本密度。
- 入库前筛选：模糊、重复、仅拍到桌面的样本应剔除。

## 类别体系

类别定义以 `data/categories.yaml` 为准，本文件仅作说明。

- `0` 背景；`1-4` 为评测目标类；`5 other` 为兜底类；`255 ignore` 不参与计算。
- 总量建议 80-120 张（4 类合计），单图 3-8 个实例，实际可得到约 400-600 个标注实例；先完成最小闭环，再扩充规模。

### 目标类之外的食物

`meat` / `fish` / `vegetable` / `rice` 是本项目的评测目标类，不等同于「数据中只允许出现这些物体」。
食堂场景会自然包含鸡蛋、豆腐、土豆丝、汤、水果等，处理规则如下：

- 明显为食物但不属于 1-4 类 → 标注为 `5 other`。
- 非食物（餐具、包装袋、饮料瓶、纸巾、桌布、桌面）→ 不标注，作背景 0。
- **不得将「其他食物」标注为背景。** 否则会向模型传递错误信号，使部署时将其误判为背景，该偏差来自标注而非模型。
- **本项目采用“可见食材级实例”规则，不按整盘主导类别归类。** 青椒炒肉中的肉标 `meat`、
  青椒、玉米、胡萝卜、菌菇等蔬菜标 `vegetable`；鸡蛋、豆腐、水果等不属于 1-4 类的食材标 `other`。无法可靠区分食材边界时，
  将难以拆分的混合区域标 `other`，不要把整盘都标成 `meat` 或 `rice`。
- 同一菜品在所有照片中应保持同一类别，对照表如下：

| 菜名 | 类别 |
|---|---|
| 红烧肉 | meat |
| 清蒸鱼 | fish |
| 炒青菜 | vegetable |
| 米饭 | rice |
| 番茄炒蛋 | other |

> 番茄炒蛋若按食材级拆分，则番茄为 `vegetable`、鸡蛋为 `other`；只有无法拆分的混合区域才整体标 `other`。

### 新增类别条件

- 某类食物占比超过 10%（如鸡蛋、土豆）→ 不再归入 `other`，新增为类别 6。
- `other` 占比超过 20% → 表明类别体系需要调整（可改为按主食 / 荤菜 / 素菜划分，而非按食材）。

### 评测口径（报告中需明确）

- 当前脚本忽略 `0` 背景与 `255 ignore`，对剩余前景类取平均。
- 如报告要求「主指标只报 1-4 类，`other` 单列」，需在结果阶段按类拆分。
- `255 ignore` 仅用于确实无法判断的区域，不得作为降低标注成本的批量手段。

## 标注取舍规则

原则：**语义正确、轮廓准确、全组规则一致**。既不为了凑数量乱标，也不能漏掉明显食物。
同一张图由不同人重标，结果应基本一致。

- 实例：单张图最多标注 15 个语义实例。这里的实例是“一份肉、一片青菜区域、一份米饭”，
  不是每粒米、每片碎菜叶或每个连通域；不要为了数量把同一物体拆成许多碎点。
- 小区域：本轮提示与评测默认忽略面积小于 500 像素的同类连通域。过滤只是实验口径，
  不代表可以把明显的大块食物漏标，也不能修正标错的类别。
- 遮挡：被其他食物遮挡且可见部分不足一半者不标。
- 不确定：标注为 255，评测自动忽略，不计算为错误。
- 粘连：实例难以区分时只标可见轮廓，不人为补全。
- 稀疏样本：单图不足 3 个实例，归入「稀疏 / 失败样本」，不进入主训练集。
- 标注分工：同一张图的所有 mask 必须由同一人一次完成，避免不同标注风格引入噪声。

Label Studio 中未覆盖区域自动视为背景 0，因此「不标」即等同于「作背景」，无需额外处理。

## 标注与转换

Label Studio 装在哪里、照片放在哪里、用 pip 还是 Docker 启动，由你按自己的习惯安排，仓库不做限制。仓库只接收转换后的 `data/exports/{images,masks}`。

### 类别

类别以 [`categories.yaml`](./categories.yaml) 为准：

| 像素值 | 标签值 | 含义 |
|---|---|---|
| 0 | 背景 | 不标即可 |
| 1 | `meat` | 肉块 |
| 2 | `fish` | 鱼块 |
| 3 | `vegetable` | 青菜 |
| 4 | `rice` | 米饭 |
| 5 | `other` | 其他食物 |
| 255 | `ignore` | 不确定，评测跳过 |

Label Studio 里的标签值必须和上表的英文名一致，转换脚本按这个名字映射像素值。

### 标注

建议单独建一个环境安装 Label Studio，不要装进项目 `.venv`：

```powershell
pip install label-studio
```

新建项目后，在 **Labeling Interface → Code** 中粘贴：

```xml
<labeling>
  <image name="image" value="$image" zoom="true" zoomControl="true"/>
  <polygonlabels name="label" toName="image" strokeWidth="2">
    <label value="meat" background="#DC143C"/>
    <label value="fish" background="#1E90FF"/>
    <label value="vegetable" background="#228B22"/>
    <label value="rice" background="#FFD700"/>
    <label value="other" background="#FFA500"/>
    <label value="ignore" background="#808080"/>
  </polygonlabels>
</labeling>
```

推荐用多边形。菜品边界不规则时，多边形比矩形更贴近真实轮廓。如果更习惯画笔，把 `<polygonlabels ...>` 换成 `<brushlabels name="label" toName="image">`，标签行不变。不要同一张图混用两种方式。

标注时遵守上一节的取舍规则。核心原则是**不追求标得最多，追求同一个人重标时结果一致**。

### 导出 JSON

标注完成后，在项目页选择 **Export → JSON**。

- 不要选 JSON-MIN、CSV 或 COCO。
- 导出文件放在哪里都可以，只要下一步的 `--export` 指得到。
- 图片如果是拖拽上传进 Label Studio 的，转换时需要额外知道 Label Studio 的 data 目录；这个目录就是启动时 `--data-dir` 指向的位置。

### 转成 PNG mask

在仓库根目录执行：

```powershell
python scripts\labelstudio_to_masks.py --export <导出的.json> --image-dir <原图目录> --out data\exports
```

如果图片是上传进 Label Studio 的，加 `--ls-data-dir`：

```powershell
python scripts\labelstudio_to_masks.py --export <导出的.json> --image-dir <原图目录> --ls-data-dir <Label Studio 的 data 目录> --out data\exports
```

常用参数：

| 参数 | 作用 |
|---|---|
| `--export` | Label Studio 导出的 JSON，必填 |
| `--image-dir` | 原图所在目录 |
| `--ls-data-dir` | Label Studio 的 data 目录，仅上传图片时需要 |
| `--out` | 输出目录，默认 `data/exports` |
| `--overwrite` | 覆盖已有图片和 mask；修改标注后重新导出时使用 |
| `--skip-empty` | 跳过没有任何区域的图片 |
| `--unknown-label other` | 未知标签归到 `other`，默认直接报错 |

脚本支持多边形、画笔 RLE、矩形三种区域，会处理图片 EXIF 方向，并对同名图片、未知标签、旋转标注直接报错。

输出：

```text
data/exports/images/<图片名>.jpg
data/exports/masks/<图片名>.png
```

mask 是单通道 `uint8`：`0` 背景，`1-5` 类别，`255` ignore。

### 校验与划分

```powershell
python scripts\validate_dataset.py --data-dir data\exports
python scripts\split_dataset.py --data-dir data\exports --out data\splits
```

校验必须显示 `校验通过`。划分按图片进行，同一张图的 image 和 mask 会进入同一个 split。

当前脚本按图片随机划分，尚未按场景分组。若同一餐盘或同一拍摄场景有多张近似图，
随机划分可能把近似图分到 train 和 val，造成场景泄漏、验证指标偏高。采集时统一用
`<场景>_<日期>_<序号>` 命名；划分后人工检查同一场景是否只出现在一个 split。后续再给
`split_dataset.py` 增加按场景前缀分组的参数。

### 测试集规定

测试集 GT 必须 100% 人工标注。禁止用 SAM 输出、自动 mask 或其他模型结果直接作为测试集 GT；允许用模型结果做辅助预览，但最终每个像素必须由人确认。否则测试集不再独立，评测结果无效。

### 当前数据必须复核后再做最终实验

本轮审查发现以下问题，数字审查不能替代人工看图：

- 当前共 57 张图，`fish` 为 0 张；肉类、蔬菜、米饭和其他食物分别为 48、50、26、30 张。
- 面积小于 500 像素的连通域共 2,419 个，说明部分区域存在明显碎点化，应优先检查是否误标、漏标或过度拆分。
- 早期图片采用可见食材级拆分，而 Label Studio task 46–59 的区域数量和标注粒度明显不同；
  其中 task 46 已发现整盘主导类别归类问题。请逐张复核这一批，不能只用碎点过滤代替修正。
- 本地对照图已整理在 `outputs/annotation_review/`（图片不进 Git）。最终仍需回到 Label Studio
  对照原图检查类别和边界；自动审查无法判断“这块肉到底是不是鱼”。

修正后重新导出 JSON、转换 mask 并运行校验。**不要让旧训练图片因重新随机划分而进入新 test。**
已有图片只更新对应 mask 并保持原 split；新增图片按拍摄场景分配，任何曾用于训练的图都不得再进入 test。
标注或划分变化后，旧权重与旧指标仅保留作历史记录，最终实验必须重新训练和计算。

只读统计命令：

```powershell
python scripts/audit_dataset.py --data-dir data/exports --out outputs/dataset_audit.json
```

## 下一步

完成标注与划分后，按 [`../evaluation/README.md`](../evaluation/README.md) 执行评测。
