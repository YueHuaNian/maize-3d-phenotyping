# 运行脚本与结果目录

[项目首页](../README.md) · [技术路线](../docs/路线.md) · [结果解读](../docs/method.md) · [研究验证](../src/maize_leaf/experiments/README.md)

从仓库根目录运行以下命令。想先看一片叶，运行单株示例。想得到整株排名，使用同一批植株依次完成重建、表型提取、分类和评分。已有结果时，从需要更新的那一步开始即可。

## 选择入口

| 现在手里有什么 | 从哪里开始 | 接下来检查什么 |
|---|---|---|
| 成对的 TXT 点云和 CSV 标签 | [run.py](run.py) | 茎秆中心线、单叶曲面和质量报告 |
| 已有连续模型，想重新限定叶缘 | [refine_surface_support.py](refine_surface_support.py) | 修正前后的叶面积、远离扫描点的面积比例 |
| 已重建的整株模型 | [extract_traits.py](extract_traits.py) | 基部角度、远端高差、投影面积和冠层包络 |
| 同一批植株的逐叶表 | [classify_leaf_pose.py](classify_leaf_pose.py) | 三类叶姿、规则修正和按株留出预测 |
| 表型三张表和逐叶分类表 | [compute_index.py](compute_index.py) | 分项得分、总分、排名与稳定性 |
| 模型、分类或指数结果 | [visualize.py](visualize.py) | 三维选叶、原始点云、插值与外推区域 |
| 人工叶姿标签 | [标定形态规则](calibrate_pose_from_manual_labels.py) 或 [比较监督模型](benchmark_supervised_pose_classifiers.py) | 按株留出的分类表现 |
| 两版模型或一项验证问题 | [validate.py](validate.py) 和 [plot_validation.py](plot_validation.py) | 逐叶误差、配对差异、诊断图 |
| 代码修改 | [run_tests.py](run_tests.py) | Python 回归测试和查看器交互测试 |

## 第一次运行

在已激活的 Python 环境中安装依赖。依赖清单已包含 NumPy 2.x，表型积分使用其中的 `numpy.trapezoid`。查看器交互测试另需 Node.js。

```bash
python -m pip install -r requirements.txt
python scripts/run_tests.py
```

输入格式见[数据准备](../README.md#阶段一-数据准备)。下面用 `1-1-2` 举例，换成自己的 TXT 和 CSV 共有的文件主名。`--no-prior-calibration` 跳过对整批叶片的先验估计，适合快速检查配对、坐标和网格。

```bash
python scripts/run.py --input-root dataset --plant 1-1-2 --no-prior-calibration --output outputs/demo
python scripts/visualize.py --root outputs/demo --list
python scripts/visualize.py --root outputs/demo --plant 1-1-2 --color-by region
```

先确认茎秆竖向与 Z 轴一致、叶基靠近茎秆、叶尖方向正确。`--leaf 1` 可进一步缩小到一片叶。单叶调试目录中的整株网格只包含选中的叶片，正式计算冠层指标时要用完整植株。

## 一次跑完并保留原结果

下例将一批结果放在 `outputs/run_a/`。换批次时统一替换 `run_a`。默认分类会轮流留出整株做验证，需要至少两株，且每轮剩余训练数据在对应特征空间里至少有 3 个不同的样本点。只有一株时可以先重建并提取表型，再[复用已有模型](#用已有模型预测新植株)。

```bash
python scripts/run.py --input-root dataset --run-dir outputs/run_a
python scripts/extract_traits.py --run-dir outputs/run_a
python scripts/classify_leaf_pose.py --run-dir outputs/run_a
python scripts/compute_index.py --run-dir outputs/run_a
python scripts/visualize.py --run-dir outputs/run_a --export-viewer outputs/run_a/viewer
```

打开 `outputs/run_a/viewer/index.html`。总览中可直接点击复核清单里的叶号，跳到对应植株。导出时会将逐叶分类表、已有的分类报告、指数网页和复核清单复制到 `viewer/`。离线查看时保留整个目录。只有模型时也可导出三维页面，缺失的分类或评分不会从其他批次补入。

要启动本地网页服务，去掉最后一条命令的 `--export-viewer outputs/run_a/viewer`。默认端口为 8050，可用 `--port 8051` 更换，`--no-browser` 可抑制自动打开浏览器。

### 批次怎样关联

批次目录包含 `models/`、`traits/`、`classes/` 和 `index/`。单独传入 `--models-root`、`--traits-csv`、`--phenotypes-dir`、`--classification-csv`、`--index-dir`、`--root` 或 `--output` 会覆盖相应路径。只指定 `visualize.py --root outputs/run_a/models` 时，查看器在同级查找 `classes/` 和 `index/`。

重建开始时 `models/model_manifest.json` 标记为 `running`，完成后标为 `complete` 并保存模型文件的 SHA-256 摘要。后续各阶段在报告中记录输入和输出摘要。若重建中断，先用原来的命令重跑重建，或换一个新批次目录。若遇到 `Batch mismatch`，从发生变化的阶段重新生成下游表格。旧版目录缺少摘要时只能核验现有记录。

首次标定整批叶形先验时，程序在同一次运行里复用去噪后的点、候选中脉和局部坐标系。后续运行从 `.cache/maize_leaf/priors/` 读取先验参数。原始文件、标定实现或 NumPy、SciPy 版本发生变化后会重新标定。`--no-prior-cache` 关闭磁盘缓存，`--no-prior-calibration` 直接跳过标定。模型文件仍由本次命令生成。

在 `models/model_manifest.json` 中，`prior_cache` 记录本轮是读取缓存（`hit`）、首次计算（`miss`）、关闭缓存（`disabled`）还是跳过标定（`skipped`）。`prepared_leaves` 是本轮标定阶段为后续拟合保留的几何记录数，`calibrated_from_intact_leaves` 是实际用于估计先验的完整叶片数。后者为 0 时沿用默认叶形参数。

### 省略路径参数时

| 默认目录 | 主要文件 | 怎样核对 |
|---|---|---|
| `outputs/maize_v2/` | `species_prior.json`、`traits.csv`、`plant_*/leaves/*_model.npz` | 重建叶数与预期的正整数标签数一致 |
| `outputs/phenotypes_v2/` | `leaf_traits.csv`、`plant_traits.csv`、`plant_envelopes.csv`、`traits_metadata.json` | 一叶一行、一株一行、默认每株 25 行包络 |
| `outputs/classification_v2/` | `leaf_classifications.csv`、`plant_class_fractions.csv`、`classification_report.json`、`classification_analysis.html` | 逐叶键与表型表完全对应 |
| `outputs/index_v2/` | `leaf_ideotype_index.csv`、`plant_ideotype_index.csv`、`leaf_review.csv`、`index_report.json`、`index_analysis.html` | 逐株排名覆盖所有输入植株 |

`traits.csv` 是重建阶段的几何汇总。分类器读取的是表型阶段的 `leaf_traits.csv`，其中才有相对着生高度、俯仰熵等分类所需字段。

## 修改参数后从哪一步重跑

| 目的 | 参数与默认值 | 需要更新 |
|---|---|---|
| 改变建模网格密度 | `run.py --nu 90 --nv 25`，TPS 初始代表点上限 `--max-tps-points 700` | 从模型开始，重跑后续各步 |
| 对照基部取样窗口 | `extract_traits.py --basal-span-frac 0.15`，输入比例，15% 写成 `0.15` | 表型、分类、评分和展示 |
| 调整曲率计算区域 | `--margin-trim 0.05` 表示左右各裁去宽度的 5% | 至少重算表型。若要保留完整来源记录，同步更新下游结果 |
| 调整光栅精度 | 五方向 `--zbuf-resolution 360`，46 方向 `--turtle-resolution 160` | 表型及受影响的下游结果 |
| 改变分类特征权重 | `classify_leaf_pose.py --height-weight 1 --far-height-diff-weight 1 --seed 42` | 分类、评分和展示 |
| 改变株型与叶形的配比 | `compute_index.py --alpha 0.5`，例如 `0.6` 表示株型占 60% | 评分和展示 |
| 改变重复检验次数 | `--n-trials 200 --n-boot 500 --n-dirichlet 100 --seed 2026` | 重新生成指数报告与诊断图 |

默认在读取每片叶时一并计算窗口对照。用 `--skip-sensitivity` 可跳过对照，保留主表型。用 `--skip-turtle46` 可让受光评分使用五方向结果。两项开关和光栅分辨率记录在 `traits_metadata.json` 中。`--no-entropy` 会缺少默认分类所需的有效俯仰熵，适合单独检查几何量。

### 从旧模型修正支撑域

已有全量模型时，可用下列命令按扫描支撑重新限定左右叶缘，沿用原有曲面拟合。目标目录必须尚不存在。完成后把 `extract_traits.py --models-root` 指向新目录。

```bash
python scripts/refine_surface_support.py --source outputs/maize_v2 --output outputs/maize_supported
```

先读 `support_audit.json` 中的修正前后面积和支撑距离。可重复使用 `--leaf-key 1-1-2:1` 筛选个别叶片做诊断。默认重建已启用保守支撑域，常规运行无需再做一次修正。

### 按株训练和复用分类模型

默认命令只运行五因素 K-means。提供人工标签后可同时保存两种预测，评分采用 `--classifier` 选定的方法。标签表需要 `plant_id`、`leaf_id`、`manual_label` 三列，植株编号可带 `plant_` 前缀，类别 0、1、2 分别代表紧缩、舒展、下垂。每片叶恰好一行。两层留株要求每一类覆盖至少 3 株，任一训练折都要有 3 类且样本数大于 3。

将自己的人工标注保存为 UTF-8 CSV。以下两行节选自本批标签，用来说明列名和编号。实际运行时，标签表要覆盖 `traits/leaf_traits.csv` 中的全部叶片，行序可以不同。

```csv
plant_id,leaf_id,manual_label
plant_2-4-2,1,1
plant_2-4-2,5,1
```

下面在同一批模型和表型上比较两种方法。示例把人工标签放在 `outputs/manual_labels/leaf_pose_manual_labels_template.csv`。第一组命令更新 `run_a` 的分类表、K-means 评分和查看器，增加 LDA 对照。第二组复用同一份表型，把采用 LDA 类别的结果另存到 `run_a/lda/`。

```bash
python scripts/classify_leaf_pose.py --run-dir outputs/run_a --manual-labels outputs/manual_labels/leaf_pose_manual_labels_template.csv
python scripts/compute_index.py --run-dir outputs/run_a
python scripts/visualize.py --run-dir outputs/run_a --export-viewer outputs/run_a/viewer

python scripts/classify_leaf_pose.py --run-dir outputs/run_a/lda --traits-csv outputs/run_a/traits/leaf_traits.csv --classifier lda --manual-labels outputs/manual_labels/leaf_pose_manual_labels_template.csv
python scripts/compute_index.py --run-dir outputs/run_a/lda --phenotypes-dir outputs/run_a/traits --manual-labels outputs/manual_labels/leaf_pose_manual_labels_template.csv
python scripts/visualize.py --run-dir outputs/run_a/lda --root outputs/run_a/models --export-viewer outputs/run_a/lda/viewer
```

打开两个目录里的 `viewer/index.html`，先看标题所示的分类方法，再比较同一株的综合分和排名。单株页面的“着色”菜单用于在同一张曲面上看两种分类，切换颜色时排名保持不变。

| 要核对什么 | 文件与字段 |
|---|---|
| 两种分类与人工判断的一致程度 | `classes/classification_report.json` 中的 `manual_comparison` 和 `paired_holdout` |
| 哪一列类别实际参与评分 | `classes/leaf_classifications.csv` 中的 `pose_method` 和 `pose_class` |
| 是哪些叶片改变了两套排名 | 比较两份 `index/leaf_ideotype_index.csv` 的 `pose_class`，再看整株表的 `s_composition` |
| 扰动后排名是否稳定 | `index/index_report.json` 中的 `validations.perturbation.rank_scenarios`，见[各情景的计算方法](../docs/method-basis.md#重新判类会怎样影响排名) |

LDA 对已标注植株使用外层留出预测。训练报告同时保存各折参数和全量参数。评分阶段提供原训练标签文件时，还会按各折原来的收缩系数重拟合 LDA。省略标签仍可运行固定标签和固定模型两组扰动。原型重新拟合只适用于在当前批次学习的 K-means。

### 用已有模型预测新植株

给另一批或单株预测时，先把新批次重建和表型提取到 `outputs/run_b`。使用下列命令复用已经保存的缩放参数、原型和判别系数。新植株使用全量拟合的 LDA，若编号与训练株相同则沿用相应留出折。请为不同植株使用不同编号。

```bash
python scripts/classify_leaf_pose.py --run-dir outputs/run_b --classifier lda --model-report outputs/run_a/classes/classification_report.json
python scripts/compute_index.py --run-dir outputs/run_b
python scripts/visualize.py --run-dir outputs/run_b --export-viewer outputs/run_b/viewer
```

要复用五因素原型，将 `--classifier lda` 改为 `--classifier kmeans`。复用 LDA 需要训练报告中已有 `lda` 字段。`--model-report` 与 `--manual-labels` 二选一。名次只在本轮的植株之间计算，单株批次可比较分项得分，若要比较多株的名次，应把它们放进同一评分批次。

### 用人工标签复算排名

想复现[首页的人工标签排名](../README.md#14-株玉米的完整评分与排名)，需要直接按人工类别统计每株的三类数量。上面的 `--manual-labels` 用于训练和评价模型，评分仍使用模型预测。下面的代码用项目的标签读取函数校验并对齐植株与叶号，再生成独立的三列分类表。

在仓库根目录运行这段 Python 代码。它只读取现有表型和人工标签，并新建 `manual/` 目录。如果该目录已存在，请为这次对照另选目录。

```python
from pathlib import Path
import sys

sys.path.insert(0, "src")
from maize_leaf.classification import CLASS_NAMES
from maize_leaf.io import read_csv, write_csv
from maize_leaf.supervised import load_labels

run = Path("outputs/run_a")
rows = read_csv(run / "traits/leaf_traits.csv")
labels = load_labels(rows, "outputs/manual_labels/leaf_pose_manual_labels_template.csv")
manual = run / "manual"
manual.mkdir()
write_csv(manual / "manual_classes.csv", [
    dict(plant_id=row["plant_id"], leaf_id=row["leaf_id"], cluster_kmeans=CLASS_NAMES[label])
    for row, label in zip(rows, labels, strict=True)
])
```

再用相同表型和权重评分，输出到单独目录。

```bash
python scripts/compute_index.py --run-dir outputs/run_a --classification-csv outputs/run_a/manual/manual_classes.csv --output outputs/run_a/manual/index
```

独立 CSV 沿用兼容列名 `cluster_kmeans`，因此输出中的 `pose_method` 会显示 `kmeans`。核对来源时看 `index_report.json` 的 `input_paths.classification_csv`，本例应指向 `manual_classes.csv`。这份表没有模型参数，扰动检验只计算固定标签情景。对照两份 `plant_ideotype_index.csv` 时，同株叶形指数应保持相同，组成项随类别数量变化。

### 人工标注与监督模型

下面两个研究脚本复现本项目 14 株、90 片叶的实验设计，检查三类数量为 6、74、10。标签表还应包含 `uncertain` 和 `note`。两者都读取本批次表型，规则标定还读取本批次的 K-means 分类。

```bash
python scripts/calibrate_pose_from_manual_labels.py --run-dir outputs/run_a
python scripts/benchmark_supervised_pose_classifiers.py --run-dir outputs/run_a
```

第一个命令把规则标定结果写入 `outputs/run_a/manual_calibration/`，第二个命令把监督模型对比写入其中的 `supervised_benchmark/`。默认标签表为 `outputs/manual_labels/leaf_pose_manual_labels_template.csv`，可用 `--manual-labels` 更换。省略批次目录时沿用 `outputs/manual_calibration_2026-11-27/`。可用 `--output` 另存，避免覆盖已有报告。先看 `summary.md` 和 `model_comparison.csv` 的嵌套留一结果，再看逐叶预测。

## 常见问题

| 现象 | 优先检查 |
|---|---|
| 找不到某株 | 两个文件主名是否相同，TXT 首行能否识别，是否在不同子目录复用了同一名称 |
| 查看器能看网格却没有类别或指数 | `--root`、`--classification-csv`、`--index-dir` 是否指向同一批数据。`--list` 可核对模型编号 |
| 有重复键或缺少分类记录 | 对照两张表中的 `plant_id` 和 `leaf_id`，检查是否混入旧结果或只重跑了部分叶片 |
| 新旧排名差异很大 | 先对照 `index_report.json` 的输入路径、哈希和权重，再分开比较单叶、组分和排名 |
| 需要做遮挡留出或生成论文用图 | 先读[实验操作手册](../src/maize_leaf/experiments/README.md)，按实验指定数据和输出目录 |

主流程脚本的完整选项可用 `--help` 查阅，例如 `python scripts/compute_index.py --help`。
