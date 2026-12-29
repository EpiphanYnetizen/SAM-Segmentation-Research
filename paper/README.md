# 英文结题报告（初版）

本目录使用课程指定的 CVPR 2026 官方 LaTeX 作者包，正文为全英文。

## 文件

- `main.tex`：摘要、Introduction、Related Work、Dataset Description、Approach、Experimental Results、Team Member Contribution、Acknowledgement。
- `references.bib`：26 篇参考文献，包含 SAM 基线、相关分割方法、微调和食物数据集。
- `cvpr.sty`、`preamble.tex`、`ieeenat_fullname.bst`：官方 `CVPR2026-v1(latex)` 模板文件。
- `make_figures.py`：只读取已有 GT、预测 mask 和 metrics，生成论文图，不重新训练或推理。
- `figures/qualitative_selection.json`：定性图选图依据、图片 ID 和逐图指标。

## 编译

项目说明要求的模板来源：
https://cvpr.thecvf.com/Conferences/2026/AuthorGuidelines

本机编译工具位于仓库外的 `project/tools/tectonic/tectonic.exe`。在仓库根目录运行：

```powershell
New-Item -ItemType Directory -Force paper\build | Out-Null
Set-Location paper
..\..\tools\tectonic\tectonic.exe -X compile main.tex --outdir build
```

最终初版 PDF 为 `paper/build/main.pdf`。LaTeX 中间产物放在 `paper/build/`，不要提交到 Git。
交付副本另存为 `outputs/submission/结题报告初版.pdf`，该目录不进入 Git。

## 重新生成论文图

`figures/*.png` 不进入 Git，避免把自采和公开数据图片作为仓库资源上传。已有本地 `data/` 和
`outputs/` 时，先在仓库根目录运行：

```powershell
.venv\Scripts\python.exe paper\make_figures.py
```

该脚本只读取现有结果，不重新训练。`method_overview.tex` 是直接参与 LaTeX 编译的矢量方法图，
无需单独生成。

## 结论边界

- 主表是 GT 单点提示分割，不是自动分类或自动发现所有食材。
- 自采 test 只有 11 张且没有 fish；公开实验是固定小样本子集。
- 两条微调分支独立训练，组合配置只是同时加载各自选出的权重。
- MobileSAM 已作为同协议外部 zero-shot 基线实测，但没有进行速度测试；U-Net、DeepLab、
  Mask2Former 等其他架构未训练，因此不虚构这些模型的数值对比。
- 分工比例是初版分配，最终需把答辩参与情况计入后确认。
