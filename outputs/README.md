# outputs 目录说明

`outputs/` 是本地运行产物目录：预测图、指标、日志、权重和提交物都放在这里，默认不进入 Git。
仓库只保留这份说明，方便新成员知道每个文件夹是做什么的。

## 先看哪里

- 当前主实验结果：`matrix/summary.md`、`matrix/per_class.md`
- MobileSAM 外部基线：`baselines/mobile_sam/self_test/metrics.json`、`baselines/mobile_sam/public_test/metrics.json`
- 当前自动分割实验：`automatic/self_test/metrics.json`、`automatic/public_test/metrics.json`
- 当前失败案例候选：`failure_cases_post_annotation_fix/`
- 报告中的结果汇总：`../docs/report/results.md`

## 各目录用途

| 目录 | 内容 |
|---|---|
| `matrix/` | 当前主实验：raw / self / public / mixed 四种训练来源，decoder / lora / both 三种配置的预测、metrics 和汇总表 |
| `baselines/mobile_sam/` | MobileSAM 同协议外部 zero-shot 基线，分 `self_test` 与 `public_test`，包含预测、manifest 和 metrics |
| `automatic/` | 固定 16×16 网格点自动实例分割补充实验，分 `self_test` 与 `public_test` |
| `failure_cases_post_annotation_fix/` | 标注返修并重训后的四组最低分候选图、`candidates.json`、`contact_sheet.png` 和 `review.md` |
| `annotation_review/` | 标注返修资料：原 mask 备份、Label Studio 数据库备份、前后对比图、返修改动清单与脚本 |
| `audits/` | 数据集体检结果，如类别覆盖、小连通域和近重复图片候选 |
| `submission/` | 开题 PPT / 视频、结题报告 PDF 与演示验收结果，本地提交物，不进 Git |
| `archive/` | 历史归档，不参与当前结果 |

## 历史归档

- `archive/pre_annotation_fix/matrix/`：标注返修前的旧主实验矩阵
- `archive/pre_annotation_fix/failure_cases/`：标注返修前的旧失败案例候选
- `archive/annotation_work/`：返修时生成的对照图、sheet 和调试文件
- `archive/legacy_runs/`：早期 smoke test、旧单次实验、旧指标和旧 demo 输出

## 整理规则

- 写报告和答辩只使用当前结果：`matrix/`、`baselines/mobile_sam/`、`automatic/`、`failure_cases_post_annotation_fix/`。
- `archive/` 只用于回退或新旧对照，不能当成当前结果。
- `annotation_review/backup/` 和 `archive/pre_annotation_fix/` 建议保留，回退标注或核对旧结果时需要它们。
- `archive/legacy_runs/` 是历史运行记录，磁盘紧张时可以整体移走或删除；不要只删其中的日志而保留不完整目录。
