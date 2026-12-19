# 怎样读懂一片叶和一株玉米的结果

[项目首页](../README.md) · [从原始点到排名](路线.md) · [数学依据与参数来源](method-basis.md) · [命令手册](../scripts/README.md)

拿到结果后，先确定观察尺度。想知道一片叶从茎秆上怎样伸出，查基部叶面角。想判断整片叶有没有下垂，结合远端高差、叶尖位置和曲率。想解释两株玉米的名次，先拆开株型与叶形两个指数，再追踪贡献最大的分项。

## 从哪个文件开始

下表以[快速开始](../README.md#快速开始)中的 `outputs/run_a/` 为起点。使用旧目录时可查[默认路径对照表](../scripts/README.md#省略路径参数时)。

| 要回答的问题 | 批次内的文件 | 用什么定位 |
|---|---|---|
| 这片叶的几何测量是多少 | `traits/leaf_traits.csv` | `plant_id` 和 `leaf_id` |
| 它为什么被划到这个类别 | `classes/leaf_classifications.csv` | 植株号、叶号和分类方法 |
| 它离当前叶位的目标有多远 | `index/leaf_ideotype_index.csv` | 同一植株号和叶号 |
| 这株玉米的叶面积和遮挡如何 | `traits/plant_traits.csv` | `plant_id` |
| 冠层在哪个高度最宽 | `traits/plant_envelopes.csv` | `plant_id` 和 `bin_index` |
| 最终名次由哪些分项决定 | `index/plant_ideotype_index.csv` | `plant_id`，按 `rank` 升序查看 |
| 哪些叶片优先查看 | `index/leaf_review.csv` | 看换类频率和 `review_reasons`，再打开查看器中的对应叶片 |
| 两种模型与人工标注是否一致 | `classes/classification_report.json` | 提供标签后查看 `manual_comparison` 和 `paired_holdout` |

用同批结果做关联。叶号从每株内部独立编号，`1-1-2` 的第 1 片叶和 `1-2-1` 的第 1 片叶是两个样本。长度沿用输入单位，面积用其平方，角度用度，覆盖率和类别占比以 0–1 存储。

比较两次评分时先确认 `pose_method`。按[两种分类的运行示例](../scripts/README.md#按株训练和复用分类模型)，`run_a/index/` 使用 K-means，`run_a/lda/index/` 使用 LDA。两组共用 `run_a/traits/`。查看器切换着色时，评分仍采用该批次记录的分类。

## 先读单叶

### 四个角度为什么不同

以 `1-1-2` 的第 1 片叶为例，`stem_leaf_angle_deg` 为 **27.36°**，`midrib_base_angle_deg` 为 **51.48°**。两项都以叶基附近的茎秆为参照，取叶片方向的方法不同。前者在一块叶面上平均，后者在平滑中脉的起点求切向。叶基弯曲时，两者可能相差很大。

| 字段 | 取哪一段方向 | 与谁比较 |
|---|---|---|
| `stem_leaf_angle_deg` | 观测叶片前 15% 的叶面纵向单位切向，面积加权 | 局部茎秆向上切向。默认分类与评分使用此项 |
| `midrib_base_angle_deg` | 平滑中脉在基部的切向 | 局部茎秆向上切向 |
| `basal_surface_z_inclination_deg` | 与首行相同的基部叶面方向 | 全局 Z 轴正向 |
| `base_z_inclination_deg` | 中脉在基部的切向 | 全局 Z 轴正向 |

若茎秆弯曲，局部向上方向可能偏离全局竖直轴。若前两项差别很大，先看基部点云是否完整，再看中脉起点是否贴近叶基。切换 `--basal-span-frac` 可以检查曲面测角对窗口大小的敏感性。

### 两种相对高度

- `stem_rel_height` 按扫描茎秆的最低点和最高点归一化。分类表中的 `relative_height` 取这个值。
- `norm_base_height` 按整株高度范围归一化，叶片超过茎顶或低于茎底也会改变分母。冠层包络沿整株高度分层。

示例叶的两个值分别为 0.7386 和 0.6481。计算参考茎叶角时使用 0.7386，得到约 30.46°。如果把它换成 0.6481，参考角会变成约 34.08°。

### 远端、叶尖和中脉

| 字段 | 含义 | 解读方法 |
|---|---|---|
| `far_end_stem_dist` | 先求每个顶点到最近茎秆采样点的距离，再取最大值 | 衡量叶片向外伸出的距离。叶尖回弯时，最远点可能在叶尖之前 |
| `far_end_height_diff` | 最远点高度减去叶基高度 | 正值为上举，负值为低于叶基 |
| `far_dz_norm` | 上述高差除以观测叶长，截断到 [−1, 1] | 默认分类与评分使用的无量纲特征 |
| `tip_gain` | 叶尖相对叶基的高差除以中心曲线长度 | 描述末端相对起点的位置 |
| `droop_ratio` | 中心曲线最高点到叶尖的垂直落差除以中心曲线长度 | 描述越过最高点后下降的程度 |
| `straightness` | 基尖直线距离除以中心曲线长度 | 接近 1 时，路径接近直线 |
| `midrib_curvature_total`、`midrib_curvature_mean` | 中脉沿程累计的弯曲量及单位长度平均弯曲量 | 比较不同叶长时同时查看两者 |

`tip_gain_observed`、`droop_ratio_observed` 和 `midrib_curvature_total_observed` 使用观测段。模型含延伸部分时，与完整模型对应字段并排看，可以判断补出的叶尖是否主导了差异。

### 叶面积、投影和遮挡

示例叶的三维面积约为 0.10998，水平面元投影和约为 0.05398。相除得到 `projection_ratio ≈ 0.491`。同株其他叶的投影也会影响 `rel_projected_area`，这片叶该值约为 0.950。前一个比值描述这片叶自身的朝向，后一个比值描述它在同株中展开的相对规模。

| 字段 | 累计方式 | 能解释什么 |
|---|---|---|
| `surface_area` | 三角面元实际面积相加 | 叶面有多大 |
| `projected_area_element` | 每个面元的水平投影取绝对值后相加 | 多层重叠的部分会重复计入 |
| `projected_area_union` | 把这片叶单独从上方投影，同一像素计一次 | 单叶展开后的水平覆盖范围 |
| `self_overlap_ratio` | 1 减去单叶投影并集与面元投影和的比值，负值归零 | 叶片自身折叠或回弯造成的重叠 |
| `canopy_visible_nadir_area` | 放回整株后从顶部仍可见的这片叶面积 | 其他叶片对它的遮挡 |
| `canopy_shading_ratio` | 1 减去整株中该叶顶视可见面积与其单独投影并集的比值，负值归零 | 这片叶被同株其他叶片遮住的程度 |

投影并集和可见面积由光栅估算，受像素大小影响。相近数值做比较时，应固定分辨率和输入网格密度。

### 曲率与方向熵

中脉曲率描述一条线。`mean_curvature_abs`、`gaussian_curvature_abs` 和 `willmore_bending_functional` 使用整片叶面内部的局部弯曲。默认裁去两侧各 5% 的横向边缘，减少边界差分对结果的影响。

`pitch_entropy_b12` 汇总叶面纵向俯仰角在 12 个区间中的面积分布。`normal_entropy_b24` 汇总三维面元法向在 24 个半球区域中的面积分布。卷叶可能明显改变法向分布，同时保持近似相同的纵向走向。熵值只描述方向分散程度，要判断向上或向下，另看 `mean_pitch_deg` 和远端高差。

## 怎样判断一片叶是否需要复核

先分清区域、距离和审核状态。它们各自回答不同的问题。

| 结果 | 读法 |
|---|---|
| `coverage_observed` | 参数范围内且附近有扫描点支撑的三角面面积比例 |
| `coverage_interpolated` | 位于观测点的二维凸包内部，但距离支撑点较远的面积比例 |
| `coverage_extrapolated` | 凸包以外或超过观测末端的面积比例 |
| `scan_distance_p95` | 从清洗后的扫描点到密集采样叶面的距离第 95 百分位数 |
| `surface_support_mean` | 从观测长度内的三角形中心到扫描点的面积加权平均距离 |
| `support_far_area_fraction` | 在全部叶面上，离扫描点超过复核距离的面积比例 |
| `quality_passed` | 局部方向、网格和扫描贴合检查是否同时通过 |
| `support_review_required` | 远离扫描点的面积比例是否超过 5% |
| `midrib_gap_fraction` | 中脉连续缺少扫描支撑的最长一段占观测段弧长的比例 |
| `midrib_review_required` | 上述比例是否超过 5%，旧记录的空值表示缺少这项测量 |

前三项使用同一套区域标记，正常情况下相加约为 1。`support_far_area_fraction` 使用另一条距离阈值和三角形中心，不能直接拿插值比例加外推比例替代。具体算法见[质量判定](method-basis.md#四边界和质量怎样判定)。

本批 90 片叶都通过几何检查，其中 22 片触发叶面支撑标记，18 片触发中脉标记，15 片两项都触发。中脉检查补出了 `2-1-2` 叶 10、`2-2-2` 叶 4、`2-4-2` 叶 5。**默认评分保留全部 90 片叶。** 在查看器按“中脉缺口”筛选，勾选点云和中脉，检查红线经过的区段。旧模型若只保存了缺口比例，可读到数值，缺少区段坐标时不会画红线。

如果中脉在叶尖附近突然折返，在查看器里同时显示点云和中脉，再打开单叶目录中的两个文件。

- `leaf_01_quality.json` 的 `support.midrib_gap_fraction` 记录中脉连续远离点云的最长一段占观测弧长的比例。这个值按长度计算，表中的 `support_far_area_fraction` 按面积计算。
- `leaf_01_traits.json` 的 `geometry_candidates` 列出各条候选路径。程序发现主轴排序可能错置叶尖时，额外记录候选末端到远端点群的距离 `distal_distance`，以及末端和沿程支撑是否同时满足要求的 `midrib_supported`。文件名中的 `01` 换成要检查的叶片编号。

## 为什么结果是紧缩、舒展或下垂

[默认流程](../src/maize_leaf/classification.py)先在全批样本中拟合三个原型，再按中心茎叶角从小到大赋予类别名称。最后结合原型距离、同株最高叶位和相对投影面积判定。逐叶查看时按以下顺序读列。

1. `cluster_raw_kmeans` 给出最近原型的类别。
2. `cluster_kmeans` 给出规则判定后的最终类别。`semantic_reassigned` 为真表示两者不同。例如顶部叶片面积过大，即使靠近紧缩原型，也会落入舒展型。
3. `distance_ratio_r` 为最近距离与第二近距离之比。超过 0.80 时 `ambiguous_r080` 为真，适合优先查看。这个复核标记和最终类别判定用的 2/3 阈值用途不同。
4. `cluster_kmeans_lopo_oof` 给出整株被留出时的预测，`lopo_switched` 标明其与全量判定是否不同。`endpoint_sensitive` 检查紧缩和下垂候选所需的距离优势。保持原型不变，把判定阈值分别设为 0.5、0.6、2/3、0.7 和 0.8，任一次与默认判定不同就标记该叶。
5. `changed_by_height_weight` 只把高度距离权重置零，保留同株顶部规则和远端高差。本批有 6 片换类。旧列 `cluster_without_height` 和 `changed_by_height` 比较的是角度、投影面积、熵三因素的原型聚类，还同时去掉了远端高差和端点规则。

`classification_report.json` 的 `primary_metrics` 反映 K-means 聚类表现和留株稳定性。提供人工标注后，`manual_comparison` 汇总两种方法各自的整株留出预测与人工标签的[对照结果](../README.md#监督学习与按株留一验证)。

想知道两种方法在哪些叶片上都与人工标注不同，可查 `paired_holdout.unmatched_leaves`，或打开离线总览里的“人工标注对照”。这里将同一片叶的 `cluster_kmeans_lopo_oof` 和 `cluster_lda` 分别与人工标注比较，两个预测都来自留出这株玉米的模型。当前有 7 片叶两法均与人工标注不同，其中 4 片未触发默认评分的自动复核条件。

分类表用 `pose_method` 和 `pose_class` 标明实际选择的方法和类别。四因素收缩 LDA 的结果在 `cluster_lda`。已标注株使用留出预测（`lda_prediction=held_out`），新编号植株使用全量模型（`full`）。`lda_lopo_switched` 比较留出预测与全量回代。`classifier_disagreement` 比较默认 K-means 判定和 LDA 预测，当前数据共 20 片不同。

### 怎样排出复核顺序

先用 `leaf_review.csv` 看自动复核原因，再看人工标注对照。同一片叶可以有多个原因，在自动清单里只占一行。下面是[本批数据](validation/pose_2026-12-18.json)在不同步骤得到的数量。

| 复核范围 | 标记条件 | 本批叶片数 |
|---|---|---:|
| 几何支撑 | 叶面远离扫描点的面积比例或中脉最长缺口比例超过对应阈值 | 25 |
| 分类对照 | 原型距离接近、端点判定阈值敏感、留株换类或两法分歧，见 `classification_review_required` | 34 |
| 自动清单 | 几何或分类触发复核，或在 200 组扰动中至少有一次因重新判类或重拟合而改变类别 | K-means 评分 52，LDA 评分 55 |
| 人工标注对照 | 两种整株留出预测均与人工标注不同，单独列在查看器总览 | 7 |

表中两套评分都提供了人工标签。若按快速开始只运行 K-means，缺少两法分歧与 LDA 留株换类两项，本批分类标记 24 片，自动清单 48 片。评分依然使用全部 90 片叶。

复核时可先看排名靠前植株的 `most_influential_leaf`。再按 `class_switch_rate` 查看固定模型下经常换类的叶片，用 `refit_switch_rate` 对照重新拟合后的结果。0 表示本轮未发生换类，空值表示没有运行这一组试验。

以 `2-4-2` 叶 5 为例，最长中脉缺口占 5.76%，叶面远离扫描点的面积占 3.18%。K-means 整批拟合和整株留出都将它判为下垂，LDA 留出预测和人工标注均为舒展。默认评分的 200 次扰动中，固定模型换类频率为 46.0%，重拟合后为 31.5%。复核时可先看中脉走向和扫描支撑，再比较换类前后的类别组成。各项自动复核标记和数值保存在 `leaf_ideotype_index.csv`。

## 怎样解释整株排名

先看 `plant_ideotype_index.csv`。`arch_index_ia` 是株型指数，`leaf_index_il` 是同株各叶得分汇总，`composite_index_i` 是综合指数。三个指数均按 0–100 表示，各分项以 0–1 表示。排名使用未舍入的综合分。

| 若这个分项偏低 | 先看这些列 | 在图上看哪里 |
|---|---|---|
| 冠层包络 `s_envelope` | `envelope_valid_bins`、`envelope_l1_error`、包络表的 `h_mid` 与 `radius_q95` | 最宽层偏高还是偏低，有无缺层 |
| 几何受光 `s_light` | `light_non_overlap`、`light_slant_retention` | 顶视重叠与斜视下能看到的叶面 |
| 叶姿组成 `s_composition` | `frac_convergent`、`frac_expanded`、`frac_drooping` | 逐叶核查类别，尤其是单株叶数少时 |
| 平均角度得分 `mean_s_angle` | 单叶表中的 `relative_height`、`theta_target_deg`、`stem_leaf_angle_deg`、`s_angle` | 角度与着生高度散点及叶片基部 |
| 叶形指数 `leaf_index_il` | 单叶的 `s_angle`、`s_proj`、`s_entropy`、`s_far_dz` | 找出分项偏低的叶片，检查其几何形态和观测覆盖 |

整株表型中的 `canopy_overlap_index` 是面元投影总和除以顶视并集面积，可能大于 1。评分使用的 `light_non_overlap` 默认来自 46 方向加权结果。两者方向范围不同，不能简单取倒数。

### 一个分数变化的实例

植株 `2-4-2` 有 5 片叶。默认类别数为紧缩 1、舒展 3、下垂 1，刚好得到满分的组成项。换用人工标签后 5 片都为舒展，组成项变成 0.60。叶形指数保持 86.26，综合分由 82.83 变为 76.16。差额约 6.67 分，来自组成项 0.40 的差异乘以它在总分中的权重 1/6。

要判断这类变化是否普遍，查看[完整排名对照](../README.md#14-株玉米的完整评分与排名)。要判断分数对不同假设是否稳定，打开 `index_report.json` 的 `validations` 部分。

| 键 | 可以回答的问题 |
|---|---|
| `monotonicity` | 按设定的合成轨迹靠近目标时，分数是否按预期变化 |
| `perturbation` | 测量扰动、改变聚合方式或剔除待复核叶后，名次变化多大 |
| `bootstrap` | 重抽植株、株内重抽叶片或逐片删去时，哪些名次较稳定 |
| `sensitivity` | 株型权重、子项权重、参考类别比例和分项消融对排名有什么影响 |

`perturbation.rank_scenarios` 分开记录固定标签（`fixed`）、固定模型重判（`reclassify`）和重新拟合（`refit`）。旧字段 `monte_carlo` 沿用固定标签口径。只有独立分类表而缺少模型报告时，程序只计算固定标签对照。

逐株评分表的 `rank_scenario` 指出名次统计采用哪组试验，优先使用 `reclassify`。`rank_p025` 和 `rank_p975` 是每株名次的 2.5% 与 97.5% 分位数，取最近的实际名次。`top1_frequency` 和 `top3_frequency` 给出本次模拟中排名第一、进入前三的频率。它们和植株重抽样的入选频率分别保存在不同的结果中。

`most_influential_leaf` 是逐叶留一时引起本株综合分绝对变化最大的叶号。`score_delta_without_leaf` 等于移去这片叶后的分数减去原分数，`rank_without_leaf` 为对应名次。这个对照固定包络和几何受光，只重算剩余叶片的平均分和类别组成。只有一片叶的植株不做逐叶留一。

用这些表做跨批比较时，先核对输入单位、叶片覆盖、分类原型、评分参数和采样分辨率。单株相对面积依赖同株的最大值，分类边界依赖拟合所用的全批样本。若只改变一项设置，要让其余输入保持一致，并保存对应报告。
