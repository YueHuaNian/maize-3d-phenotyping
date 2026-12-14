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

下例将一批结果放在 `outputs/run_a/`。换批次时统一替换 `run_a`，这样下游脚本不会读到旧分类或旧排名。各条命令可以单独执行。

```bash
python scripts/run.py --input-root dataset --output outputs/run_a/models
python scripts/extract_traits.py --models-root outputs/run_a/models --output outputs/run_a/traits
python scripts/classify_leaf_pose.py --traits-csv outputs/run_a/traits/leaf_traits.csv --output outputs/run_a/classes
python scripts/compute_index.py --phenotypes-dir outputs/run_a/traits --classification-csv outputs/run_a/classes/leaf_classifications.csv --output outputs/run_a/index
python scripts/visualize.py --root outputs/run_a/models --classification-csv outputs/run_a/classes/leaf_classifications.csv --index-dir outputs/run_a/index --export-viewer outputs/run_a/viewer
```

打开 `outputs/run_a/viewer/index.html`。导出时会将逐叶分类表、已有的分类报告和指数网页复制到 `viewer/`。离线查看或分享时保留整个目录。旧版评分表缺少 `theta_target_deg` 时，散点图只绘制估计角。

要启动本地网页服务，去掉最后一条命令的 `--export-viewer outputs/run_a/viewer`。默认端口为 8050，可用 `--port 8051` 更换，`--no-browser` 可抑制自动打开浏览器。

### 省略路径参数时

| 默认目录 | 主要文件 | 怎样核对 |
|---|---|---|
| `outputs/maize_v2/` | `species_prior.json`、`traits.csv`、`plant_*/leaves/*_model.npz` | 重建叶数与预期的正整数标签数一致 |
| `outputs/phenotypes_v2/` | `leaf_traits.csv`、`plant_traits.csv`、`plant_envelopes.csv`、`traits_metadata.json` | 一叶一行、一株一行、默认每株 25 行包络 |
| `outputs/classification_v2/` | `leaf_classifications.csv`、`plant_class_fractions.csv`、`classification_report.json`、`classification_analysis.html` | 逐叶键与表型表完全对应 |
| `outputs/index_v2/` | `leaf_ideotype_index.csv`、`plant_ideotype_index.csv`、`index_report.json`、`index_analysis.html` | 逐株排名覆盖所有输入植株 |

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

### 人工标注与监督模型

两个研究脚本按本项目 14 株、90 片叶的实验设计编写，使用固定路径并检查输入数量。人工表为 `outputs/manual_labels/leaf_pose_manual_labels_template.csv`，含 `plant_id`、`leaf_id`、`manual_label` 等字段，类别 0、1、2 依次为紧缩、舒展、下垂。两者都读取默认表型表，规则标定还读取默认分类表。

```bash
python scripts/calibrate_pose_from_manual_labels.py
python scripts/benchmark_supervised_pose_classifiers.py
```

结果分别写入 `outputs/manual_calibration_2026-11-27/` 和其中的 `supervised_benchmark/`。重复运行会写入同名报告，先留存要保留的实验。先看 `summary.md` 和 `model_comparison.csv` 的嵌套留一结果，再看逐叶预测。这两个脚本不改写默认分类表。

## 常见问题

| 现象 | 优先检查 |
|---|---|
| 找不到某株 | 两个文件主名是否相同，TXT 首行能否识别，是否在不同子目录复用了同一名称 |
| 查看器能看网格却没有类别或指数 | `--root`、`--classification-csv`、`--index-dir` 是否指向同一批数据。`--list` 可核对模型编号 |
| 有重复键或缺少分类记录 | 对照两张表中的 `plant_id` 和 `leaf_id`，检查是否混入旧结果或只重跑了部分叶片 |
| 新旧排名差异很大 | 先对照 `index_report.json` 的输入路径、哈希和权重，再分开比较单叶、组分和排名 |
| 需要做遮挡留出或生成论文用图 | 先读[实验操作手册](../src/maize_leaf/experiments/README.md)，按实验指定数据和输出目录 |

主流程脚本的完整选项可用 `--help` 查阅，例如 `python scripts/compute_index.py --help`。
