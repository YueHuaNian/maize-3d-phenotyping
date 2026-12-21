"""从手册示例批次导出单株展示网格。运行 python docs/viewer/export.py outputs/doc_example。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from maize_leaf.batch import verify_viewer_inputs
from maize_leaf.io import read_csv
from maize_leaf.surface import MaizeLeafModel
from maize_leaf.traits import load_stem_spline


def export(run):
    plant = "1-1-2"
    models = run / "models"
    classes = run / "classes/leaf_classifications.csv"
    verify_viewer_inputs(models, classes, run / "index")
    folder = models / f"plant_{plant}"
    rows = sorted((r for r in read_csv(classes) if r["plant_id"] == plant),
                  key=lambda r: int(r["leaf_id"]))
    if [int(r["leaf_id"]) for r in rows] != list(range(1, 7)):
        raise ValueError("Expected the six leaves of the guide specimen")
    stem = load_stem_spline(folder / "stem_centerline.json")[3]
    nu, nv = 65, 17
    grids = []
    for i in range(1, 7):
        model = MaizeLeafModel.load(folder / f"leaves/leaf_{i:02d}_model.npz")
        uv, _ = model.mesh_grid(nu, nv)
        xyz = model.evaluate(uv)
        # 将闭合尖端的单顶点复制成一行，保留开放末端的原始横截面。
        if not model.open_tip:
            xyz = np.vstack((xyz, np.repeat(xyz[-1:], nv-1, axis=0)))
        grids.append(xyz.reshape(nu, nv, 3))

    # 整株共用同一中心和等比缩放，移除扫描坐标原点与绝对尺度。
    points = np.vstack([stem, *(grid.reshape(-1, 3) for grid in grids)])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    scale = np.ptp(points, axis=0).max() / 20000
    if not np.isfinite(points).all() or scale <= 0:
        raise ValueError("Invalid specimen geometry")

    def quantize(xyz):
        return np.rint((xyz - center) / scale).astype(int).tolist()

    leaves = []
    for row, grid in zip(rows, grids):
        pose = row["pose_class"]
        if pose not in ("convergent", "expanded", "drooping"):
            raise ValueError("Unknown pose class")
        leaves.append({"pose": pose, "grid": quantize(grid)})
    scene = {"plant": plant, "stem": quantize(stem), "leaves": leaves}
    dest = Path(__file__).with_name("plant.json")
    dest.write_text(json.dumps(scene, separators=(",", ":")) + "\n", encoding="utf8")
    print(f"{dest.name}: {len(leaves)} leaves, {dest.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    export(parser.parse_args().run)
