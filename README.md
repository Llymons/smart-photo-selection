# 智能选片 Smart Photo Selection

> 机器视觉课程大作业 · 智能选片原型
>
> 同一场景拍了一组照片，自动选出最值得保留的一张，再给出一个更合适的取景框。

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 期末真实数据进展（2026-12-21）

期末任务与期中的合成原型不同：`testA` 提供 20 组人工真值，每组 `GT.jpg` 是最终
选中的正样本，数字 PNG 是其他候选；`testB` 提供 20 组、133 张无标签候选，需要
按构图提交每组的完整排序。原型的“先自行裁剪再选片”流程不适合直接决定期末名次，
因此新增了一条**不重新裁剪、直接评价给定候选、从人工偏好对中学习权重**的链路：

| 期末真实任务指标 | 期中原型（只读诊断） | 新学习排序器（留一组验证） |
|---|---:|---:|
| GT 排第一 Top-1 | 25.0%（5/20） | **75.0%（15/20）** |
| GT vs 其他候选的成对准确率 | 50.5%（50/99） | **87.9%（87/99）** |
| GT 平均倒数排名 MRR | 0.458 | **0.837** |
| GT 平均预测名次 | 3.45 | **1.60** |

新流程只依赖 NumPy 与 OpenCV：71 维可解释全图特征 → 组均衡 L2 成对逻辑回归
（71 个可学习权重，纯 NumPy 牛顿法）→ 组内连续分数排序。由于只有 20 组，更保守
的**重复 5 折分组验证**（20 次）为 Top-1 **58.0% ± 9.1%**、成对准确率
**82.6%**、MRR **0.739**；随机 Top-1 的解析期望为 21.3%。详细协议、特征、
误差说明与训练细节见 [期末阶段实验记录](docs/final-progress.md)。

```powershell
$env:PYTHONPATH = "src"
python -m sps.cli final-train --data ../testA --out-dir outputs/final
python -m sps.cli final-predict --data ../testB --model outputs/final/model.json `
    --out outputs/final/submission.csv
```

训练报告写入 `outputs/final/metrics.json`，模型与 testB 待提交排序分别写入
`model.json` 和 `submission.csv`；逐图分数、特征贡献与耗时在
`ranking_details.json`。`testB/submission.csv` 原始模板尚未覆盖。核心算法、
桌面 GUI、独立可执行文件和实验图件已就绪，最终报告与课堂 PPT 尚待整理。

### 桌面 GUI 与 Windows 可执行程序

![SPS 智能选片工作台](docs/screenshots/01_dashboard_B01.png)

界面采用 **Apple / macOS 风格的浅色设计**：冷调中性背景、带柔和阴影的白色圆角
卡片、系统蓝 `#0071E3` 强调色、胶囊形标签与按钮、白色圆形滑块的极简滑杆；
负向控制用系统粉提示，成功/警示/复核分别使用系统绿、橙、红。中文使用微软雅黑
UI，数字与标题搭配 Segoe UI Variable Display，图标为自绘蓝色渐变圆角方形镜头。
纯 Tkinter Canvas + Pillow 实现，不依赖额外 UI 框架。

中文 Tkinter 工作台把全部差异化功能集中在同一界面：

- 左侧选择整个数据目录或切换 A01…/B01… 二十组，显示候选缩略图、排名和得分；
- 四个连续滑杆实时调用同一冻结模型，点击预设/恢复默认即重排，无需重训；
- 右侧主工作区自带苹果风细圆角竖向滚动条：单行候选一屏放下时自动隐藏；
  B02/B14 等两行候选或较矮窗口时自动出现，可用鼠标滚轮或拖动滑块查看底部
  决策卡、翻转阈值、复核证据与状态栏，内容不会被裁掉；
- 「决策卡」显示首选对次选的四类贡献差与取舍；「可控翻转」显示各滑杆的精确
  追平阈值；「复核与稳健性」显示分差证据、jackknife 投票分布与复核建议；
- 可导出当前偏好的整批 `folder,ranking` CSV，写盘后自动校验 20 组/133 个编号
  无遗漏无重复。默认 `balanced` 的 GUI 导出与原提交 SHA-256 完全一致；
- 重训共识只对带有匹配数据指纹的默认模型展示；调节滑杆后不会把默认模型的
  稳定性误称为新首选的稳定性。

```powershell
$env:PYTHONPATH = "src"
python -m sps.gui --data ../testB

# 自动创建并操作真实窗口、依次点按钮/页签/导出，再退出
python -m sps.gui --smoke-test --data ../testB --export ../gui_check.csv
```

本机已生成独立的 Windows 可执行目录（约 178 MB，无需安装 Python）：
`outputs/final/release/SPS智能选片/SPS智能选片.exe`。模型与辅助报告随包放在
`models/`，同一可执行文件启动后自动加载相邻的 testB。已从仓库外目录且清除
`PYTHONPATH`/`PYTHONHOME` 实际运行，退出码 0，GUI 冒烟报告确认 20 组、133 张
候选、重训报告匹配成功，导出文件与规范默认排序哈希一致。便于上传的压缩包为
`outputs/final/release/SPS智能选片-Windows-x64.zip`（约 67 MB）；已实际解压
并再次运行其中 exe 通过验收。GUI 使用说明和截图见
[期末阶段实验记录](docs/final-progress.md)。

### 可控选片（用户偏好控制）

同一份训练好的模型可在不重训的情况下，按用户需要调整四类线索的重视程度：
`detail`（清晰度与细节，8 维特征）、`tone`（影调与曝光，9 维）、`color`
（色彩表现，13 维）、`composition`（构图与平衡，41 维）。对每个特征，实际贡献为
`alpha[线索] × 已学权重 × 标准化特征`；`alpha=1` 是训练默认，`0` 关闭该类线索，
`>1` 加强，负值反转该类的已学偏好，合法范围为 `[-3, 3]`。

```powershell
# 查看四类线索、含义与内置预设
python -m sps.cli final-controls

# 预设：detail_focus / composition_focus / vivid_color / balanced
python -m sps.cli final-predict --data ../testB --model outputs/final/model.json `
    --preset composition_focus --out outputs/final/controls/submission_composition_focus.csv

# 自定义：细节放大 2 倍、反转色彩偏好、关闭影调线索
python -m sps.cli final-predict --data ../testB --model outputs/final/model.json `
    --control detail=2 --control color=-1 --control tone=0 `
    --out outputs/final/controls/submission_custom.csv
```

实测默认 `balanced` 重跑与默认提交文件 SHA-256 完全一致。其余预设在 testB 上
改变第一名：清晰细节优先 2/20 组、构图平衡优先 3/20 组、明艳色彩优先 4/20 组
（三种非默认预设各有 10/20 组出现顺序变化）。非默认结果代表用户的取舍，不是
新的监督真值，也不宣称比训练默认更准确；默认 `outputs/final/submission.csv`
仍是主提交版本。详细结果见 [期末阶段实验记录](docs/final-progress.md)。

### 决策卡、翻转阈值与 jackknife 稳健性

在默认或受控推理时，`final-predict` 还会生成 `selection_insights.json`：

- **首选/次选决策卡**：以中文说明第一名领先多少、在四类线索上相对第二名的
  加减分，以及需要接受的取舍。例如 B01 首选 04，对第二名 02 的主要优势是
  构图与平衡（+3.617）和清晰度与细节（+1.063），取舍是影调与曝光（−0.241）。
- **可控翻转阈值**：利用分数对每类系数是线性的，直接解析求出另一张候选追平
  第一名的系数。B03 首选 01，只把构图系数从 1 提到约 **1.055** 就会并列，
  再提高则 04 反超；B15 的细节系数提到约 **1.058** 时，02 会追平 01。它把
  “滑杆怎么调会改变结论”从主观猜测变成了可计算的反事实。
- **jackknife 重训共识**：`final-stability` 逐一留出 20 个训练场景，重新训练
  20 个模型并给 testB 首选投票。14 组高共识、5 组中共识、1 组低共识，
  6/20 组全票一致；B17 的默认首选 05 只获得 14/20 支持。这是对训练场景组成
  的确定性敏感性分析，不是正确率概率。
- **人工复核队列**：`review_queue.json` 合并“相对分差小”与“重训共识未达高”
  两种证据，建议优先复核 B03、B04、B10、B14、B15、B17 共 6 组。

```powershell
# 逐一留出训练场景重训并投票；默认推理会自动同时写出 selection_insights.json
python -m sps.cli final-stability --train ../testA --data ../testB `
    --model outputs/final/model.json --out outputs/final/stability.json

# 输出：outputs/final/stability.json、review_queue.json
```

这些分析只提供额外证据，不修改冻结权重、默认排序或正式提交。当前自动化测试
共 36 个且全部通过；GUI、可执行文件及截图已就绪，最终报告和课堂 PPT 尚待完成。

## 项目简介

出去拍照时，同一场景常常会连拍好几张，回来再一张张挑，既花时间，也很看当时的心情。这个项目想做的就是把这件小事自动化，具体分两部分：

- **单张照片的取景**：在一张照片里找一个更顺眼的裁剪框；
- **一组照片的排序**：同一场景的 N 张照片中，选出最值得保留的那一张。

做法上分四步：先生成候选框，再给每个候选打分，然后在组内排序，最后按需让多模态大模型复核。候选框来自多种画幅、多个尺度和三分法锚定；打分综合考虑技术质量、美学、构图和语义；组内归一化之后，用加权融合或 Bradley–Terry 成对排序模型做选择。VLM 只用来复核少量高分候选，控制成本，也避免把整个流程拖慢。

## 方法概览

```
组照 ──► 候选框生成 ──► 多线索评价 ──► 组内排序 ──► 最佳照片 + 取景框
         多尺度/多比例      技术质量        组内归一化
         三分法/显著性      美学/构图       加权融合 / LTR
         IoU 去重           VLM 语义        VLM 仲裁
```

| 模块 | 做法 |
|---|---|
| 候选生成 | 4 种画幅比例 × 4 个尺度，配合网格和三分法锚定；贪心 NMS 去重，每张图最多 80 个候选 |
| 技术质量 | 清晰度、曝光和截断、对比度、色彩丰富度、噪声 |
| 美学 | 提供可插拔的 `AestheticScorer`，原型里是一个不依赖额外模型和权重的启发式评分 |
| 构图 | 显著性占比、三分法对齐、画面平衡、主体尺度、边界切割、人脸贴边惩罚 |
| 语义 | 提供可插拔的 `VLMRater`，默认给中性分，也可以接本地或云端 VLM |
| 排序 | 组内百分位归一化后加权融合，另外提供 Bradley–Terry 成对排序器 |
| 评测 | 候选召回、Top-1 一致率、成对准确率、NDCG@k、Kendall τ |

## 快速开始

需要 Python 3.9 以上，依赖只有 numpy 和 opencv-python，`pip install -e .` 会一并装好。

```bash
# 可选：创建虚拟环境
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

# 安装
pip install -e .

# 运行合成演示（不需要额外下载数据）
python -m sps.cli demo --out outputs/demo

# 对真实组照目录选片
python -m sps.cli select --input path/to/series --out outputs/run

# 单元测试
python -m unittest discover -s tests -v
```

不想安装也可以，直接用 `PYTHONPATH=src python -m sps.cli demo`。

### 输出文件

| 文件 | 说明 |
|---|---|
| `selected.jpg` | 最佳照片的最佳取景裁剪 |
| `contact_sheet.jpg` | 全组联系表，标注排名、得分与最佳取景框 |
| `candidates.jpg` | 最佳照片上的候选取景框可视化 |
| `scores.json` | 每张照片、每个候选的分项得分与详细指标 |

## 仓库结构

```
smart-photo-selection/
├── src/sps/
│   ├── __init__.py
│   ├── types.py           # 数据结构
│   ├── image_ops.py       # 图像读取与基础操作
│   ├── candidates.py      # 候选取景框生成、去重、可视化
│   ├── scoring.py         # 技术质量、美学、构图评分与融合
│   ├── ranking.py         # 组内归一化与 Bradley–Terry 排序器
│   ├── pipeline.py        # 单图 / 组照推理流程
│   ├── vlm.py             # VLM 评审接口、量表与提示词
│   ├── demo.py            # 合成演示组照生成
│   └── cli.py             # 命令行入口
├── tests/test_smoke.py    # 候选、排序、端到端演示测试
├── examples/demo_series/  # 合成演示组照
├── data/                  # 数据放置说明（数据不入库）
└── outputs/               # 运行输出（不入库）
```

## 期中原型状态（历史）

- [x] 问题定义与任务形式化
- [x] 相关方法调研与系统方案设计
- [x] 可运行的候选生成、评分、排序流水线
- [x] 组内归一化与 Bradley–Terry 排序器接口
- [x] VLM 评审接口与结构化提示词
- [x] 合成演示与单元测试
- [ ] 接入 NIMA / MUSIQ / CLIP-Aesthetic 预训练模型
- [ ] 在 Photo Triage / 自采组照上训练与评测
- [ ] VLM 成对复核与校准
- [ ] 用户研究与个性化反馈

## 数据说明

原型不附带受限数据。本地数据怎么放见 [data/README.md](data/README.md)。演示图像由 `src/sps/demo.py` 程序合成，可以随意使用。

## 团队

王颖超（202393005），个人独立完成。

## 致谢与参考

本项目的选题和数据设定参考：

> Huiwen Chang, Fisher Yu, Jue Wang, Douglas Ashley, Adam Finkelstein. *Automatic Triage for a Photo Series*. ACM Transactions on Graphics (Proc. SIGGRAPH), 2016.

## License

[MIT](LICENSE)。演示图像为程序合成；项目中引用的数据集和模型遵循其原始许可。
