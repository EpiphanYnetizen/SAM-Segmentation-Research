# 自采数据标注返修记录（2026-12-14）

## 范围与口径

- 只修改自采 57 张图，公开集（FoodSeg103 映射数据）未改动。
- 按 `data/README.md` 的“可见食材级实例”规则：肉类为 `meat`，蔬菜/番茄/胡萝卜/玉米等为
  `vegetable`，米饭为 `rice`，鸡蛋/豆腐/水果/混合蛋菜为 `other`；餐具、锅沿、碗沿、盘子、
  筷子、勺子、包装袋、价格牌和桌面均为背景 `0`。
- 图片归属的 `train / val / test` 划分没有移动，只修正对应 mask。

## 已返修的 13 张图

| split | 文件（去扩展名） | 主要问题 | 处理 |
|---|---|---|---|
| test | `3a2792bdf4b5ad2fc7af28c6de39bf82` | 铁锅锅壁、铜锅锅沿被标入 meat/veg | 去掉金属锅壁，只保留锅内食材 |
| test | `2bb400be9231a85bd3049992b16adc8b` | 胡萝卜标成 meat；排骨覆盖整个餐格；底部炒蛋标成 veg | 胡萝卜改 veg，排骨按实际肉块收缩，底部炒蛋/洋葱改 other |
| test | `a2064a7e2e395af201bde22c694146ec` | 饭碗/盘子/筷子被标成 rice/meat，鸡蛋碗整只碗被标 other | 重建各碗内前景，鸡蛋归 other、青菜归 veg，去掉容器与筷子 |
| test | `2fd736205d8b46fdd2afeb875f912236` | 石锅锅沿、勺子、金属边被标入前景 | 裁回锅内并去金属；鸡胸肉归 meat，海藻归 veg |
| test | `17856ed5b79324cf317ea6966db281e1` | 米饭覆盖碗沿和筷子；汤碗覆盖碗沿；牛肉/辣椒炒肉较粗 | 米饭与汤裁回碗内，牛肉和青椒炒肉按颜色细化 |
| test | `14b197f8eb852e514bf0e80893e4c5a9` | 左碗炒蛋混在 meat；青椒与肉区分粗 | 炒蛋改 other，青椒保持 veg，肉保留 meat |
| train | `4341d406e1232c38b35afd3f3eae9154` | 5 个白色价格牌被标成食物 | 全部改回背景 `0` |
| train | `a3fd274811adfa8cdb727501bc347c28` | 烧鸭肉覆盖白色盘面 | 按颜色去掉盘面，只保留鸭肉 |
| train | `b43af36bb53fea1665b8cc29413453ee` | 底部红烧肉标成 veg；rice 覆盖餐盒外；左下米饭漏标 | 底部肉改 meat，重建左下米饭，清掉餐盒外溢出 |
| train | `e81591665331d5ad7273f2b232070ae2` | rice 溢到桌面和碗沿；两碗边界混乱 | 裁回两只碗内，只保留碗内可见白米饭 |
| val | `85acc4ba6b64d652c0f00f2bf9b0f8a3` | 上半盒青椒炒肉被整片标成 veg/meat，食材边界几乎不可用 | 按实际食材重建：青椒归 veg、肉块归 meat；下半盒番茄炒蛋保持 other |
| val | `9d53bd8893b2b62881aaed4b30d6b819` | 西兰花与左侧蔬菜覆盖过大，和肉类的边界过粗 | 西兰花收紧到实际花球，保留胡萝卜 veg，肉类保持 meat |
| val | `5e2da454dcfa41c554158165c3cad5b5` | 左侧餐格整格标成 veg，肉末没有单独标出 | 肉末改 meat，南瓜和白菜保持 veg，并排除白菜被误判为肉 |

## 同步位置与备份

- 已写回：`data/exports/masks/<stem>.png` 与 `data/splits/<split>/masks/<stem>.png`。
- 本机 Label Studio 项目 4 的 `task_completion.result` 已同步为修正后的 mask；对应任务 ID：
  15、45、29、13、42、8（test），46、55、56、36（train），52、54、22（val）。
- 修改前备份（本地 `outputs/` 被 `.gitignore` 忽略，不会进 Git）：
  - `outputs/annotation_review/backup/<stem>.png`：57 张原 mask；
  - `outputs/annotation_review/backup/{train,val,test}/`：原划分 mask；
  - `outputs/annotation_review/backup/label_studio_pre_fix.sqlite3`：返修前 Label Studio 数据库。
- 前后对比图：`outputs/annotation_review/preview/<stem[:8]>_before_after.jpg`（左旧右新，仅本地）。
- 变更清单：`outputs/annotation_review/applied_fixes.json`。

## 校验结果

- `python scripts/validate_dataset.py`：57 张图片、57 张 mask、57 份标注对应成功，校验通过。
- `python -m pytest -q`：`27 passed`。
- 57 张 `data/exports/masks` 与 `data/splits/*/masks` 逐像素一致，尺寸均与对应图片一致。

## 仍需注意

- 这批返修改变了 6 张 test 图、4 张 train 图和 3 张 val 图的 GT。自采与混合模型已于 2026-12-28
  重新训练，所有受影响的预测与指标已重算；新结果见 `docs/report/results.md`。
  旧矩阵保留在本地 `outputs/archive/pre_annotation_fix/matrix/`。新旧 GT 不同，不能把数值差异直接
  解释为返修带来的模型提升。
- 仍有 2 张粗标图没有强行改写：`137a885a`（花菜炒肉只有 vegetable，自动细分容易把花菜误当肉）与
  `0bbbcd82`（混合菜，自动重分会产生大块误覆盖）。这两张保留原 mask，避免引入新的错标。
- 公开集 FoodSeg103 的标注保持原样，没有手工改。

## 如何撤回

把 `outputs/annotation_review/backup/<stem>.png` 复制回 `data/exports/masks/` 和对应的
`data/splits/<split>/masks/`；如需撤回 Label Studio，用 `label_studio_pre_fix.sqlite3` 恢复数据库。
