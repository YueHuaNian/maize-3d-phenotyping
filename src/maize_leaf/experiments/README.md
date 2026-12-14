# 研究验证与诊断图操作手册

[项目首页](../../../README.md) · [主流程命令](../../../scripts/README.md) · [计算方法与参数](../../../docs/method-basis.md) · [历史验证快照](../../../docs/validation/)

所有命令从仓库根目录执行。`scripts/validate.py` 运行验证，`scripts/plot_validation.py` 读取已有结果绘图。运行前先确定要回答的问题，这决定了需要保留哪些输入以及可以比较哪些结果。

| 想知道什么 | 验证任务 | 主要判据 |
|---|---|---|
| 两版曲面哪一版更贴近已有扫描点 | [fit](validate_fit.py) | 点到曲面的距离、曲面到点云的支撑距离、质量通过数 |
| 少扫一块叶面后还能恢复多少 | [holdout](validate_holdout.py) | 隐藏点到重建网格的距离、叶长和面积变化 |
| 一次改动究竟改善了哪些叶片 | [compare](compare_holdout.py) | 同株、同叶、同遮挡的配对差异 |
| 改变叶尖估计策略会怎样 | [tip-ablation](experiment_tip_policy.py) | 固定遮挡区域后比较叶尖相关误差 |
| 去噪是否误删叶尖或保留毛刺 | [clustering](validate_euclidean_clustering.py)、[sor](validate_sor_sensitivity.py) | 原始点保留、注入噪声识别、重建误差 |
| 角度和曲率对取样范围有多敏感 | [trait-windows](calibrate_trait_windows.py) | 合成曲面的偏差和真实叶片在遮挡前后的稳定性 |

仓库历史记录中出现的 `validate_holdout.py`、`plot_holdout.py` 等名称是实现模块。当前任务名和模块的完整对应关系见[任务注册表](__init__.py)。例如 `python scripts/validate.py holdout --help` 可查看留出任务的参数。

## 先分清贴合与留出

**贴合试验**使用建模时已经见过的扫描点。如果曲面始终经过这些点，贴合误差可能很小。**留出试验**先遮去一块区域，再用剩余点重新拟合，最后拿隐藏点检查重建结果。想判断缺边、缺尖处的估计质量，应同时看两组结果。

[常规建模入口](../cli.py)默认按保守支撑域限制叶缘和叶尖。留出任务直接构造 `ModelConfig()`，其中 `conservative_support` 默认为 `False`。比较两组留出结果时，先核对各自 `manifest.json` 的配置及隐藏点划分。要复核主流程导出的网格与扫描点的贴合情况，直接用下面的 `fit`。

下面的示例将结果写到 `outputs/check_a/`。新一轮实验请换一个目录名，尤其要保留基线中的参考曲面和划分文件。

### 比较两个已有模型目录

假设 `outputs/maize_v2` 和 `outputs/maize_supported` 中有同批植株与单叶模型。先检查一片叶，再去掉 `--plant` 和 `--leaf` 比较整批。

```bash
python scripts/validate.py fit --input-root dataset --baseline outputs/maize_v2 --candidate outputs/maize_supported --plant 1-1-2 --leaf 1 --output outputs/check_a/fit.json
```

这里的 `--output` 指向 **JSON 文件**。`--nu 220 --nv 61` 是默认的曲面采样网格。报告同时记录原始点和清洗后点的距离、质量检查、版本、输入与源码哈希。候选模型未全部通过检查时，脚本可在写出报告后返回退出码 2，先看 `summary` 和 `records`。

读叶尖统计时，`open_terminal_cross_section` 计数因观测支撑不足而保留开放截面的叶片。`apex_closure_failed` 只计入应当收尖且末端离散距离达到或超过 `max(1e-8, 活动域长度 × 1e-7)` 的叶片，与建模时的网格质量判定一致。

### 用一片叶跑通配对试验

下面三条命令依次生成基线、复用相同的隐藏区域测试叶尖策略、比较两次结果。将 `1-1-2` 换成实际植株编号。`--max-leaves 1` 取筛选后的第一片叶，并非指定叶号。

```bash
python scripts/validate.py holdout --input-root dataset --plant 1-1-2 --max-leaves 1 --workers 1 --output outputs/check_a/baseline
python scripts/validate.py tip-ablation --input-root dataset --plant 1-1-2 --max-leaves 1 --workers 1 --split-root outputs/check_a/baseline --output outputs/check_a/tip
python scripts/validate.py compare --before outputs/check_a/baseline --after outputs/check_a/tip
```

`tip-ablation` 复现一种历史策略。叶尖长度估计触及边界时，工作进程关闭该叶的长度补全并重新拟合。它要求输出目录尚不存在，策略记录在 `policy_override.json`。主流程的默认拟合器保持原样。

要比较另一个代码版本，在候选版本下运行 `holdout`，用 `--split-root` 指向已完成的基线，将 `--output` 指向新的候选目录。两轮使用相同的输入、植株和叶片范围。全量验证时，两轮都去掉 `--plant` 与 `--max-leaves`，可按机器内存调整 `--workers`。

## 遮挡留出怎样工作

1. 用完整扫描拟合参考叶面，关闭参考叶的叶尖长度补全。留出实验使用固定形状先验。
2. 将点投影到参考中脉，得到归一化纵向位置 `u` 和相对半宽的横向位置 `v`。按下表生成遮挡掩码。
3. 拟合时删除掩码内的全部原始点。检验时只取其中通过完整扫描清洗的可靠点。因此删除点数 `removed_raw_points` 可能大于检验点数 `withheld_points`。
4. 用剩余点、对应法向量及茎秆重新拟合。计算隐藏点到三角网格的距离，并将重建叶长、面积与参考值比较。

| 场景 | 遮去的部分 | 重点观察 |
|---|---|---|
| `hole` | 叶片中部以 `u=0.50`、`v=0` 为中心的椭圆区 | 内部插值是否平滑 |
| `margin` | `0.30 < u < 0.52` 且 `v > 0.30` 的一侧叶缘 | 单侧宽度是否收缩或过度扩张 |
| `tip_10pct` | `u > 0.90` | 少量截尖对长度估计的影响 |
| `tip_20pct` | `u > 0.80` | 叶尖走向和宽度的恢复 |
| `tip_30pct` | `u > 0.70` | 大段缺失时的尾部误差 |

### 读懂状态和告警

[判定规则](../validation.py)对每个案例分别记录以下状态。

| 状态 | 含义 | 下一步 |
|---|---|---|
| `ok` | 拟合成功，三项误差均未触发告警 | 结合误差分布检查典型样本 |
| `alert` | 拟合成功，至少一项误差越线 | 查看 `alerts` 和对应诊断图 |
| `skipped` | 可靠隐藏点少于 20 或剩余原始点少于 200 | 单列样本数，计算告警比例时排除 |
| `failed` | 遮挡后拟合或计算失败 | 读取 `error` 和场景文件 |
| `reference_failed` | 参考拟合或参考数据读取失败 | 先排查完整扫描、冻结文件与点序 |

告警线为以下三项中的任意一项。

- `held_p95` 超过 `max(6 × 清洗后点间距, 0.15 × 参考最大叶宽)`。
- 叶长绝对相对变化超过 15%。
- 叶面积绝对相对变化超过 25%。

`length_signed_change_pct` 与 `area_signed_change_pct` 保留方向，负值表示缩短或缩小。`observed_quality_passed` 描述可见部分的质量，可能与隐藏区的告警状态不同。

[2026 年 11 月 25 日留出记录](../../../docs/validation/holdout_2026-11-25.json)中，90 片叶各有 5 种场景，合计 450 个案例。25 个跳过，425 个完成拟合，326 个触发告警。核查某一片叶时，先查[逐叶表](../../../docs/validation/holdout_per_leaf_2026-11-25.csv)，再按场景查看同一片叶的结果。

### 哪些文件必须一起保留

| 路径，相对本轮输出目录 | 内容 |
|---|---|
| `manifest.json` | 输入、源码、配置、先验和实验范围的指纹 |
| `cases/<植株>/leaf_XX/reference_model.npz`、`reference_traits.json` | 完整点云的参考曲面与性状 |
| `cases/<植株>/leaf_XX/*_split.npz` | 原始点、观测掩码、可靠隐藏掩码及参考网格 |
| `*_record.json`、`*_model.npz`、`*_mesh.npz` | 每个场景的结果和成功拟合的模型，位于对应单叶目录 |
| `cases/<植株>/leaf_XX/records.json` | 单叶汇总，供缓存和冻结划分复用 |
| `per_leaf_errors.csv`、`holdout_benchmark.json` | 本轮逐例误差和总体汇总 |

同配置重启时，`holdout` 会检查指纹并复用已完成的单叶记录。输入、源码或配置发生变化时改用新目录。`--split-root` 指向含 `manifest.json` 的整轮目录，`trait-windows --cases-root` 则要进入它的 `cases/` 子目录。

`compare` 先核对案例键，再对有划分文件的案例检查点、掩码、参考网格和观测集与隐藏集的互斥性。它把 `paired_leaf_errors.csv`、`per_plant_errors.csv`、`failure_cases.csv` 和 `comparison.json` 写入 **`--after` 指向的目录**。报告改善幅度时同时给出参与配对的案例数、跳过数和失败数。

## 去噪参数与表型窗口

先在原始扫描和人工加噪点上筛选参数，再对候选参数做端到端重建，可以区分“噪声识别更好”和“叶面恢复更准”。

```bash
python scripts/validate.py clustering --input-root dataset --ref-models outputs/maize_v2 --output outputs/check_a/clustering --workers 2 --skip-l3
python scripts/validate.py sor --input-root dataset --ref-models outputs/maize_v2 --output outputs/check_a/sor --workers 2 --skip-l3
```

| 层次 | 样本和指标 |
|---|---|
| L1 | 原始扫描，检查整体删除比例以及对叶尖、可靠点的影响 |
| L2 | 加入可追踪的噪声，检查精确率、召回率、F1 和 Matthews 相关系数（MCC） |
| L3A | 每株选代表叶，在加噪后重建，比较贴合、支撑、长度、宽度和面积 |
| L3B | 在整批原始叶片上比较入选配置，记录失败样本和重建误差 |

`--skip-l3` 只运行前两层。换新目录并改用 `--skip-l3b` 可运行到 L3A。去掉两者运行全部层次。两项任务的默认随机种子均为 2026。参数表分别为 `euclidean_cluster_grid.csv` 和 `sor_grid_results.csv`，配套报告为 `euclidean_cluster_report.json` 和 `sor_sensitivity_report.json`。

解读 SOR 参数表时留意前置聚类。实验中的 `extract_clusters_once` 用全包围盒对角线的 3% 与 5 倍点间距取较大值。主流程用分位数包围盒对角线的 2% 与 5 倍点间距取较大值。比较参数组合与 `current_impl` 时，两者的差异可能从聚类阶段就已经出现。

表型窗口实验同时使用 16 组合成叶片和真实遮挡案例。下面假设全量留出结果在 `outputs/check_full/baseline/`。

```bash
python scripts/validate.py trait-windows --models-root outputs/maize_v2 --cases-root outputs/check_full/baseline/cases --output outputs/check_full/windows --workers 2
```

结果为 `window_calibration_report.json` 与 `window_calibration_analysis.png`。先看合成叶片相对已知几何的误差，再看真实叶片在遮挡前后的角度和曲率变化。两项分别检验测量偏差和数据缺失带来的波动。

## 生成诊断图

下列命令读取已完成的验证。绘图不会自动创建前置实验数据。`holdout` 可重复指定 `--case 植株:叶号:场景`。`index` 读取评分报告，`support` 比较两个模型目录。

```bash
python scripts/plot_validation.py holdout --root outputs/check_a/baseline --top-per-scenario 2
python scripts/plot_validation.py clustering --root outputs/check_a/clustering
python scripts/plot_validation.py sor --root outputs/check_a/sor
python scripts/plot_validation.py support --before outputs/maize_v2 --after outputs/maize_supported --output outputs/check_a/support.png
python scripts/plot_validation.py index --report outputs/index_v2/index_report.json --output outputs/check_a/index.png
```

历史报告保留当时的路径和源码哈希。若只有仓库中的 JSON、CSV 和示例图，可以核查统计结果。复画单叶场景或做冻结划分对照还需要本地的 `cases/` 文件。
