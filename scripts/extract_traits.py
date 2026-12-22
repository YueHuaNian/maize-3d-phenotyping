"""阶段 2（主入口）：提取单叶与整株三维几何表型、方向信息熵及冠层径向包络。

功能说明：
    只读加载阶段 1 产出的连续叶片模型（outputs/maize_v2/plant_*/leaves/leaf_*_model.npz）
    与茎秆样条中心线，计算并导出：
    - leaf_traits.csv       ：逐叶表型表（叶长、叶宽、表面积、投影面积与同株相对投影面积、
                              基部茎叶角、叶尖抬升/下垂比、中脉与曲面曲率、俯仰/法向熵、
                              相对着生高度、遮挡比及质量权重）；
    - plant_traits.csv      ：逐株汇总表（株高、茎高、总叶面积、冠层并集投影、重叠指数、
                              五方向可见面积、46 方向受光指标与质量加权平均茎叶角）；
    - plant_envelopes.csv   ：逐株按高度分箱的 95% 分位冠层径向包络 R(h)；
    - traits_metadata.json  ：参数口径、源码哈希、质量权重尺度 tau。

常用命令：
    python scripts/extract_traits.py
"""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
# 将运行生成的字节码集中到缓存区，源码目录保持整洁。
sys.pycache_prefix = str(ROOT / ".cache" / "python")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".vendor")]

import numpy as np

from maize_leaf.batch import hash_files, model_signature, stage_path
from maize_leaf.io import sha256_file, write_csv, write_json
from maize_leaf.traits import (
    AREA_MAX_REFINEMENTS, AREA_TOLERANCE, TRAIT_GRID,
    LIGHT_DIRECTIONS,
    attach_quality_weights,
    extract_plant_phenotypes,
)


def main():
    # 解析命令行参数（默认只读 outputs/maize_v2，写入 outputs/phenotypes_v2）
    """读取冻结模型并导出逐叶表型、整株表型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="批次目录，从 models 读取并写入 traits")
    parser.add_argument("--models-root", type=Path, help="阶段 1 重建模型根目录")
    parser.add_argument("--output", type=Path, help="表型 CSV 与元数据输出目录")
    parser.add_argument("--no-entropy", action="store_true", help="关闭俯仰角与法向信息熵计算")
    parser.add_argument("--area-tolerance", type=float, default=AREA_TOLERANCE,
                        help="相邻网格的面积与面元投影合计变化限值，按细网格面积归一（默认 0.01）")
    parser.add_argument("--margin-trim", type=float, default=0.05, help="曲率积分时单侧剔除的横向边缘比例")
    parser.add_argument("--basal-span-frac", type=float, default=0.15, help="计算茎叶角的叶基纵向跨度占观测长度的比例（默认 0.15）")
    parser.add_argument("--zbuf-resolution", type=int, default=360, help="五方向光遮挡 Z-buffer 光栅化主轴分辨率")
    parser.add_argument("--turtle-resolution", type=int, default=160, help="46 方向 Turtle Sky 光栅化分辨率（默认 160）")
    parser.add_argument("--skip-turtle46", action="store_true", help="跳过 46 方向 Turtle Sky 旋转不变受光计算")
    parser.add_argument("--envelope-bins", type=int, default=25, help="冠层径向包络 R(h) 的高度分箱数")
    args = parser.parse_args()
    args.models_root = stage_path(args.run_dir, args.models_root, "models", ROOT / "outputs/maize_v2")
    args.output = stage_path(args.run_dir, args.output, "traits", ROOT / "outputs/phenotypes_v2")
    if not 0.0 < args.area_tolerance < 1.0:
        parser.error("--area-tolerance must be in (0, 1)")
    if not 0.0 < args.basal_span_frac <= 1.0:
        parser.error("--basal-span-frac must be in (0, 1]")
    if not 0.0 <= args.margin_trim < 0.5:
        parser.error("--margin-trim must be in [0, 0.5)")
    if min(args.envelope_bins, args.zbuf_resolution, args.turtle_resolution) < 1:
        parser.error("Envelope bin count and raster resolutions must be positive")

    t0 = time.time()
    models_hash = model_signature(args.models_root)
    plant_dirs = sorted(p for p in args.models_root.glob("plant_*") if p.is_dir())
    if not plant_dirs:
        raise FileNotFoundError(f"No plant_* folders found under {args.models_root}")

    all_leaves = []
    all_plants = []
    all_envelopes = []
    include_entropy = not args.no_entropy

    # 1. 逐株提取单叶表型、整株光遮挡指标与高度分箱径向包络
    for pdir in plant_dirs:
        t_p = time.time()
        leaves, plant_rec, env_rows = extract_plant_phenotypes(
            pdir,
            include_entropy=include_entropy,
            area_tolerance=args.area_tolerance,
            margin_trim_frac=args.margin_trim,
            basal_span_frac=args.basal_span_frac,
            zbuf_resolution=args.zbuf_resolution,
            envelope_bins=args.envelope_bins,
            include_turtle46=not args.skip_turtle46,
            turtle_resolution=args.turtle_resolution,
        )
        all_leaves.extend(leaves)
        all_plants.append(plant_rec)
        all_envelopes.extend(env_rows)
        print(
            f"  {plant_rec['plant_id']:8s} | leaves={plant_rec['leaf_count']:2d} "
            f"| area_review={plant_rec['area_review_leaf_count']} "
            f"| H={plant_rec['plant_height']:.3f} | A_tot={plant_rec['total_leaf_area']:.4f} "
            f"| A_union={plant_rec['canopy_union_area']:.4f} | overlap={plant_rec['canopy_overlap_index']:.2f} "
            f"| theta={plant_rec['mean_stem_leaf_angle_deg']:.1f}deg [{time.time() - t_p:.1f}s]",
            flush=True,
        )

    tau = attach_quality_weights(all_leaves)

    # Plant-level quality-weighted averages
    by_plant = {}
    for r in all_leaves:
        by_plant.setdefault(r["plant_id"], []).append(r)
    for pr in all_plants:
        lrs = by_plant[pr["plant_id"]]
        qw = np.array([max(r["quality_weight"], 0.0) for r in lrs], dtype=float)
        wsum = float(np.sum(qw))
        pr["mean_quality_weight"] = float(np.mean(qw))
        pr["qw_stem_leaf_angle_deg"] = (
            float(np.sum(qw * np.array([r["stem_leaf_angle_deg"] for r in lrs])) / wsum)
            if wsum > 0 else pr["mean_stem_leaf_angle_deg"]
        )

    args.output.mkdir(parents=True, exist_ok=True)

    write_csv(args.output / "leaf_traits.csv", all_leaves)
    write_csv(args.output / "plant_traits.csv", all_plants)
    write_csv(args.output / "plant_envelopes.csv", all_envelopes)

    meta = {
        "models_root": str(args.models_root),
        "models_sha256": models_hash,
        "output_sha256": hash_files(args.output, ("leaf_traits.csv", "plant_traits.csv", "plant_envelopes.csv")),
        "n_plants": len(all_plants),
        "n_leaves": len(all_leaves),
        "area_review_leaf_count": sum(p["area_review_leaf_count"] for p in all_plants),
        "distance_units": "input coordinate units (dimensionless ratios/angles/K_mid/Willmore/entropy are scale-invariant)",
        "parameters": {
            "area_method": "dyadic_triangle_parent_cell_l1_v1",
            "area_initial_grid": list(TRAIT_GRID),
            "area_tolerance": args.area_tolerance,
            "area_max_refinements": AREA_MAX_REFINEMENTS,
            "area_stop_rule": "sum_cells(abs(dA) + abs(dP_horizontal)) / A_fine <= area_tolerance",
            "include_entropy": include_entropy,
            "margin_trim_frac": args.margin_trim,
            "basal_span_frac": args.basal_span_frac,
            "stem_leaf_angle_definition": "arccos(clip(t_s . normalize(int_basal hat(S_s) dA), -1, 1))",
            "zbuf_resolution": args.zbuf_resolution,
            "include_turtle46": not args.skip_turtle46,
            "turtle_resolution": args.turtle_resolution,
            "envelope_bins": args.envelope_bins,
            "light_directions": [
                {"name": n, "zenith_deg": z, "azimuth_deg": a} for n, z, a in LIGHT_DIRECTIONS
            ],
            "quality_weight_formula": "q_i = coverage_observed * exp(-scan_distance_p95 / tau)",
            "quality_weight_tau_median_p95": tau,
        },
        "source_sha256": {
            "src/maize_leaf/traits.py": sha256_file(ROOT / "src/maize_leaf/traits.py"),
            "src/maize_leaf/surface.py": sha256_file(ROOT / "src/maize_leaf/surface.py"),
            "src/maize_leaf/entropy.py": sha256_file(ROOT / "src/maize_leaf/entropy.py"),
            "scripts/extract_traits.py": sha256_file(ROOT / "scripts/extract_traits.py"),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    write_json(args.output / "traits_metadata.json", meta)
    print(f"\nDONE {args.output.resolve()} | plants={len(all_plants)}, leaves={len(all_leaves)}, tau={tau:.6f} [{meta['elapsed_s']}s]", flush=True)


if __name__ == "__main__":
    main()
