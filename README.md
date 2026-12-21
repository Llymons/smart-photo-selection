# 智能选片 Smart Photo Selection

> 同场景组照的智能选片与偏好排序工具：对已经取景好的候选直接打分、排序并解释结果，也保留自动生成裁剪框的取景流水线。

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 程序概览

同一场景的一组照片往往高度相似，真正的差别可能在取景边界、主体位置、清晰度、曝光或色彩风格。项目提供两条可独立使用的处理链路：

| 能力 | 组内偏好排序主链路 | 自动取景裁剪链路 |
|---|---|---|
| 输入 | 已经取景好的同组候选图片 | 同一场景的原始照片 |
| 输出 | 每组从优到差的完整编号排序 | 最佳照片 + 最佳裁剪框 |
| 核心方法 | 71维全图特征 + 组均衡 L2 成对逻辑回归 | 候选裁剪生成 + 多线索打分 + 组内归一化/融合 |
| 主要入口 | `sps final-train`、`sps final-predict` | `sps select`、`sps demo` |
| 图形界面 | 排序、可控调参、解释、稳定性、CSV导出 | 不包含裁剪界面 |

主链路直接评价给定候选，不再二次裁剪；裁剪链路可作为独立工具或合成演示运行。项目完全离线，不下载模型、不调用外部服务。

## 快速开始

需要 Python 3.9 及以上，核心依赖为 `numpy>=1.23`、`opencv-python>=4.8`、`Pillow>=10.0`。

```powershell
# 可选：创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 安装项目及命令行入口
pip install -e .

# 查看入口与子命令
sps --help
sps-gui --help
```

不安装也可以在项目根目录直接以模块方式运行：

```powershell
$env:PYTHONPATH = "src"
python -m sps.cli --help
python -m sps.gui --help
```

## 输入数据约定

### 带标注的偏好学习目录

`final-train` 读取“根目录 / 场景组 / 图片”的结构。每个标注组包含一张 `GT.jpg`（人工选中的正样本）和若干数字命名的候选 PNG，例如：

```text
testA/
├── A01/
│   ├── GT.jpg        # 正样本，不参与普通候选排名
│   ├── 01.png
│   ├── 02.png
│   └── ...
├── A02/
│   └── ...
```

读取逻辑在 `final_data.load_labelled_groups`：每组以 `GT.jpg` 为正样本，其余图片按文件名自然排序作为数字候选；训练约束为“GT 应优于同组每个候选”。

### 待预测的候选目录

`final-predict` 读取同构目录，但不需要也不能读取 `GT.jpg`：

```text
testB/
├── B01/
│   ├── 01.png
│   ├── 04.png
│   └── ...
└── B02/
    └── ...
```

`final_data.load_blind_groups` 也允许直接传入单个场景目录。候选 ID 取文件 stem，输出 CSV 为 `folder,ranking`，其中排序是从好到差、用 `|` 分隔的候选编号；写盘时会校验组数与编号完整/唯一性。

## 主链路：给定候选的组内偏好排序

### 训练与预测

```powershell
# 1. 在带 GT 的组上做留一组/重复分组验证，并拟合最终排序器
sps final-train --data ../testA --out-dir outputs/final

# 2. 用训练得到的模型对无标签候选排序
sps final-predict --data ../testB --model outputs/final/model.json `
    --out outputs/final/submission.csv

# 3. 也可以直接使用仓库内自带的默认模型
sps final-predict --data ../testB --model models/model.json `
    --out outputs/final/submission.csv
```

主要参数：

| 参数 | 作用 |
|---|---|
| `final-train --data` | 带 `GT.jpg` 的标注根目录 |
| `--l2` | L2 正则系数，默认 `0.001` |
| `--splits --repeats --seed` | 重复分组 K 折的折数、次数与随机种子 |
| `--skip-loo` | 调试时跳过留一组验证 |
| `final-predict --preset` | `balanced`（训练默认）、`detail_focus`、`composition_focus`、`vivid_color` |
| `--control NAME=FACTOR` | 覆盖单个线索系数，可重复，例如 `detail=2`、`color=-1`、`tone=0` |
| `--details`、`--insights` | 自定义逐图详情、决策卡与翻转阈值 JSON 的输出路径 |

### 算法实现

主链路只使用 NumPy 与 OpenCV，代码分布在以下模块：

1. **统一尺度与特征**（`candidate_features.py`）
   - `canonicalize(image, height=256)` 保持纵横比将候选缩到公共高度，减少原图分辨率与 PNG/JPEG 编码差异对高频统计的影响。
   - `extract_candidate_features` 输出 71 维全图特征：细节 8 维、影调 9 维、色彩 13 维、构图与平衡 41 维。
   - 特征包含拉普拉斯方差、Tenengrad、亮度/饱和度统计、宽高比、对称性、边界梯度，以及灰度谱残差与彩色中心-周边显著图的质心、三分点距离、边界质量、熵、集中度、外接框等可解释描述符。
2. **偏好排序器**（`preference_ranker.py`）
   - `PairwiseLogisticRanker` 对显式特征做标准化，以 Bradley–Terry 模型建模 GT 优于同组候选的概率，最小化组均衡的 L2 成对逻辑损失。
   - 采用纯 NumPy 的阻尼牛顿法、梯度/Hessian 与 Armijo 回溯；只有 71 个可学习权重，模型很小且完全离线。
   - `fit` 返回训练审计信息；`predict` 输出组内分数，`contributions` 给出每个特征的标准化贡献；`save/load` 以 JSON 持久化权重、均值、尺度与特征顺序。
3. **评测与推理管线**（`final_pipeline.py`）
   - 按整个场景做留一组验证与重复分组 K 折，避免近重复图片跨折泄漏。
   - 提供 Top-1、成对准确率、MRR、平均名次等指标；`rank_group` 排序并解释一组候选，`write_submission_csv` 输出并校验提交 CSV。
   - `build_training_report` 汇总训练审计、交叉验证和基线指标。

### 可控选片

`preference_controls.py` 把 71 维特征映射到四个控制项：

| 控制键 | 含义 | 特征数 | 作用范围 |
|---|---|---:|---|
| `detail` | 清晰度与细节 | 8 | 拉普拉斯、梯度、高频残差、局部细节 |
| `tone` | 影调与曝光 | 9 | 亮度、对比、动态范围、阴影/高光、偏态 |
| `color` | 色彩表现 | 13 | 饱和度、色相熵、色彩丰富度、对立色通道 |
| `composition` | 构图与平衡 | 41 | 对称性、主体位置、显著区、边界、画幅 |

受控分数为 `alpha[线索] × 已学权重 × 标准化特征`。`alpha=1` 是训练默认，`0` 忽略该族，`1` 以上加强，负值反转该族的已学方向，范围 `[-3, 3]`。控制只修改有效权重，不重训、不改磁盘模型。内置预设：

- `balanced`：四类全为 1；
- `detail_focus`：`detail=2`；
- `composition_focus`：`composition=2`；
- `vivid_color`：`color=-1`。

```powershell
sps final-controls

# 预设
sps final-predict --data ../testB --model models/model.json `
    --preset composition_focus --out outputs/final/submission_composition_focus.csv

# 自定义：细节×2、色彩反转、关闭影调
sps final-predict --data ../testB --model models/model.json `
    --control detail=2 --control color=-1 --control tone=0 `
    --out outputs/final/submission_custom.csv
```

控制系数只表达用户偏好取舍，不是新的监督真值；正式默认结果使用 `balanced`。

### 解释、反事实与稳定性

- **决策卡**（`selection_insights.describe_top_two`）：将首选与次选的特征贡献差聚合到四类线索，输出中文优势、取舍与得分差。
- **偏好翻转阈值**（`control_flip_thresholds`）：利用分数对控制系数的线性关系，解析求出挑战者追平首选所需的系数；仅对正系数做比例外推。
- **相对分差复核**（`build_selection_insights`）：用 `(s_top-s_runner)/(s_top-s_last)` 给出窄分差提示，阈值是启发式而非校准概率。
- **Jackknife 重训**（`stability.jackknife_stability`）：逐一留出一个带标注场景重训排序器，对盲测首选投票；`groups_fingerprint` 用于确认报告与当前候选集合匹配。
- **人工复核队列**（`build_review_queue`）：合并相对分差小与重训共识未达高的两种提示。

```powershell
# 逐一留出训练场景重训并投票；之后生成 review_queue.json
sps final-stability --train ../testA --data ../testB `
    --model outputs/final/model.json --out outputs/final/stability.json
```

`final-predict` 默认还会在 CSV 同目录写出 `ranking_details.json` 与 `selection_insights.json`；`final-stability` 会读取后者生成 `review_queue.json`。这些分析不改变冻结权重和默认排序。

## 桌面工作台

![SPS 智能选片工作台](docs/screenshots/01_dashboard_B01.png)

桌面端以纯 Tkinter Canvas + Pillow 自绘控件，不依赖额外 UI 框架。状态层和界面层分离：

- `gui_state.SelectionWorkspace`：加载模型与盲测目录，按需缓存每组特征矩阵，调用冻结排序器、控制项和解释模块，负责整批/单组 CSV 导出；不依赖 Tk，可单测。
- `gui.SpsApp`：主窗口。左侧选择数据目录、切换场景组、拖动四类滑杆或点击预设、恢复默认、导出；右侧展示候选缩略图、排名、分数、贡献条和三个信息页签（决策卡、可控翻转、复核与稳健性）。
- `gui.SlimScrollbar` 与自定义 Canvas 容器：候选一行放得下时滚动条自动隐藏，两行候选（如 B02/B14）时自动出现，支持滚轮与拖动查看底部详情。
- `gui.RoundedCard`、`Pill`、`PillButton`、`AppleSlider`：圆角卡片、状态胶囊、按钮和滑杆均是自绘画布控件；图标资源位于 `src/sps/assets/`。
- `resource_path`：开发时从 `models/` 或 `outputs/final/` 查找默认模型、稳定性报告；PyInstaller 冻结运行时优先从自带包资源加载。

```powershell
# 启动工作台（默认自动寻找 models/ 中的模型和相邻数据）
sps-gui --data ../testB

# 未安装时用模块启动；可显式指定资源
python -m sps.gui --data ../testB --model models/model.json --stability models/stability.json

# 无人工交互地驱动真实窗口，检查按钮、页签、滚动与导出后退出
python -m sps.gui --smoke-test --data ../testB `
    --export outputs/gui_check.csv --smoke-report outputs/gui_smoke.json
```

`models/model.json` 是默认排序器，`models/stability.json` 是预先计算的 jackknife 报告，二者随仓库分发。GUI 仅在数据指纹匹配时展示对应稳定性；用户调节滑杆后不会把默认模型的共识套用到新的首选。

## 自动取景裁剪链路

保留的 `sps demo` / `sps select` 面向“原始照片 → 候选取景框 → 选出最佳照片与裁剪”：

```text
组照 ─► 候选框生成 ─► 多线索评价 ─► 组内归一化/排序 ─► 最佳照片 + 最佳裁剪框
       多尺度/多比例   技术质量、启发式美学     加权融合或 Bradley–Terry    输出可视化与分数
       三分法/显著性   构图、可选 VLM 语义
```

| 模块 | 关键对象/函数 | 说明 |
|---|---|---|
| `candidates.py` | `CandidateConfig`、`generate_candidates`、`draw_candidates` | 多画幅、多尺度候选框，三分法/显著性锚定，IoU 去重 |
| `scoring.py` | `technical_quality`、`composition_quality`、`score_crop`、`AestheticScorer` | 技术质量、构图、美学先验的统一评分分解；美学评分器可插拔 |
| `ranking.py` | `PairwiseRanker`、`series_scores`、`rank_photos` | 组内归一化/加权融合，并提供候选级 Bradley–Terry 接口 |
| `pipeline.py` | `SmartPhotoSelector`、`save_results`、`make_contact_sheet` | 单图/组照编排，输出最佳裁剪、联系表和可视化 |
| `vlm.py` | `VLMRater`、`NeutralVLMRater`、`CallableVLMRater`、`build_judge_prompt` | 可插拔 VLM 评分协议与结构化提示词，默认中性实现，不发起网络请求 |
| `demo.py` | `generate_demo_series`、`make_scene` | 生成合成演示组照 |

```powershell
# 合成演示：无需外部数据，生成 examples/demo_series 并运行裁剪选片
sps demo --out outputs/demo

# 对一组真实照片生成最佳裁剪；可选 --ranker、--weights、--context、--max-candidates
sps select --input path/to/series --out outputs/run
```

裁剪链路输出：`selected.jpg`（最佳裁剪）、`candidates.jpg`（候选框可视化）、`contact_sheet.jpg`（全组排名联系表）、`scores.json`（逐图逐候选分项得分）。主链路与裁剪链路共享图片读取、类型定义等基础模块，但模型与输出互不混用。

## 关键代码结构

```text
smart-photo-selection/
├── src/sps/
│   ├── candidate_features.py   # 主链路：尺度统一与71维全图特征
│   ├── preference_ranker.py    # 主链路：成对逻辑回归（Bradley–Terry）
│   ├── final_data.py           # 数据读取：带GT/无标签组、CSV解析校验
│   ├── final_pipeline.py       # 主链路：特征数据集、分组验证、训练、推理
│   ├── preference_controls.py  # 主链路：四类控制系数、预设、特征映射
│   ├── selection_insights.py   # 决策卡、翻转阈值、复核队列
│   ├── stability.py            # Jackknife 重训共识与数据指纹
│   ├── gui_state.py            # Tk无关的工作区、缓存、导出
│   ├── gui.py                  # Tkinter 工作台、自绘控件、冒烟测试
│   ├── candidates.py           # 裁剪链路：候选框生成/去重/可视
│   ├── scoring.py              # 裁剪链路：技术/美学/构图评分
│   ├── ranking.py              # 裁剪链路：组内归一化与排序
│   ├── pipeline.py             # 裁剪链路：推理编排
│   ├── vlm.py                  # VLM评审接口与提示词
│   ├── demo.py                 # 合成演示组照生成
│   ├── image_ops.py / types.py # 图像基础操作与数据结构
│   ├── cli.py                  # 命令行入口
│   └── assets/                 # 桌面图标资源
├── models/                     # 默认模型与审计报告（JSON）
├── packaging/gui_entry.py      # PyInstaller GUI 入口
├── tests/                      # 特征、训练、控制、解释、GUI等自动化测试
├── examples/demo_series/       # 合成演示图片
├── data/                       # 本地数据放置说明（数据不入库）
└── outputs/                    # 运行生成文件（默认不提交）
```

## 输出文件

| 命令 | 输出 | 内容 |
|---|---|---|
| `final-train` | `outputs/final/model.json` | 71个权重、特征顺序、标准化均值/尺度、λ与训练审计 |
| `final-train` | `outputs/final/metrics.json` | 模型信息、训练/验证指标、逐组结果与权重 |
| `final-predict` | `outputs/final/submission.csv` | `folder,ranking` 完整排序，写盘后校验 |
| `final-predict` | `outputs/final/ranking_details.json` | 逐组逐图得分、标准化特征贡献、耗时与控制项 |
| `final-predict` | `outputs/final/selection_insights.json` | 首选/次选决策卡、分差与解析翻转阈值 |
| `final-stability` | `outputs/final/stability.json` | 留一重训首选票数、支持率、等级与数据指纹 |
| `final-stability` | `outputs/final/review_queue.json` | 小分差或低共识的人工复核队列 |

`models/` 另有随仓库提供的默认 `model.json`、`metrics.json`、`stability.json`、`review_queue.json`，不依赖本机 `outputs/` 即可直接推理。`outputs/` 与 `data/` 默认被 `.gitignore` 排除。

## 测试

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

测试覆盖候选框/排序/端到端演示、数据协议与提交校验、71维特征稳定性、成对优化与持久化、重复分组交叉验证、可控系数作用域、决策卡与翻转阈值、jackknife计票、GUI缓存/导出与真实 Tk 交互、长画廊滚动等。开发并打包时可安装 `requirements-dev.txt`（包含 `pytest` 与 `PyInstaller`）。

## License

[MIT](LICENSE)。合成演示图像由 `src/sps/demo.py` 生成；如接入外部数据集或模型，请遵循其原始许可。

## 参考

选题与组内相对质量学习思路参考：

> Huiwen Chang, Fisher Yu, Jue Wang, Douglas Ashley, Adam Finkelstein. *Automatic Triage for a Photo Series*. ACM Transactions on Graphics (Proc. SIGGRAPH), 2016.

作者：王颖超（202393005）。
