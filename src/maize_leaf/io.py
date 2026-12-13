"""带标签点云读入及模型、网格和报告的文件读写。

Point cloud (with normals) and 3D mesh I/O."""
from dataclasses import dataclass
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def sha256_file(path):
    """分块读取文件并计算 SHA-256，记录输入来源。"""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    """Read a UTF-8 table with or without a byte order mark."""
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, fieldnames=None, *, encoding="utf-8-sig", extrasaction="raise"):
    """Write a table in the given column order, defaulting to the first row."""
    if fieldnames is None:
        fieldnames = list(rows[0])
    with Path(path).open("w", encoding=encoding, newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction=extrasaction)
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Plant:
    """保存单株点坐标、语义标签与可选扫描法向。"""
    name: str
    xyz: np.ndarray
    labels: np.ndarray
    rgb: np.ndarray
    normals: np.ndarray | None = None


def discover(root):
    """按输入目录约定配对发现点云 TXT 与语义标签 CSV。"""
    root = Path(root)
    txts = {}
    for p in sorted(root.rglob("*.txt")):
        with p.open(encoding="utf-8-sig") as f:
            if f.readline().strip().startswith("//X Y Z"):
                txts[p.stem] = p
    csvs = {p.stem: p for p in sorted(root.rglob("*.csv"))}
    return [(n, txts[n], csvs[n]) for n in sorted(set(txts) & set(csvs))]


def load_pair(name, txt, csv):
    """读取配对文件，组装单株带标签点云。"""
    with open(txt, encoding="utf-8-sig") as f:
        cols = f.readline().strip().removeprefix("//").split()
    raw = np.loadtxt(txt, skiprows=2)
    tab = np.genfromtxt(csv, delimiter=",", names=True, encoding="utf-8-sig")
    xyz = np.column_stack([tab["X"], tab["Y"], tab["Z"]])
    labels = np.asarray(tab["semantic"], dtype=int)
    rgb = np.clip(raw[:, 3:6], 0, 255).astype(np.uint8)
    normals = None
    if all(c in cols for c in ("Nx", "Ny", "Nz")):
        normals = raw[:, [cols.index("Nx"), cols.index("Ny"), cols.index("Nz")]]
        nrm = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(nrm, 1e-12)
    return Plant(name, xyz, labels, rgb, normals)


def write_json(path, data):
    """以 UTF-8 保存结构化 JSON；调用方负责创建父目录。"""
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_ply(path, points, faces=None, colors=None, regions=None, face_regions=None, leaf_ids=None):
    """导出带坐标及可选面片、颜色的 PLY 文件。"""
    points = np.asarray(points)
    if colors is None:
        colors = np.tile([140, 155, 148], (len(points), 1))
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if regions is not None:
            f.write("property uchar region\n")
        if leaf_ids is not None:
            f.write("property int leaf_id\n")
        if faces is not None:
            f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\n")
            if face_regions is not None:
                f.write("property uchar region\n")
        f.write("end_header\n")
        for i, (p, c) in enumerate(zip(points, colors)):
            tail = f" {int(regions[i])}" if regions is not None else ""
            tail += f" {int(leaf_ids[i])}" if leaf_ids is not None else ""
            f.write(" ".join(f"{x:.9g}" for x in p) + " " + " ".join(str(int(x)) for x in c) + tail + "\n")
        if faces is not None:
            for i, face in enumerate(faces):
                tail = f" {int(face_regions[i])}" if face_regions is not None else ""
                f.write("3 " + " ".join(str(int(x)) for x in face) + tail + "\n")


def read_ply(path):
    """读取本项目导出的 PLY 几何及附加属性。"""
    with open(path, encoding="ascii") as f:
        nv, nf = 0, 0
        for line in f:
            s = line.strip()
            if s.startswith("element vertex"):
                nv = int(s.split()[-1])
            elif s.startswith("element face"):
                nf = int(s.split()[-1])
            elif s == "end_header":
                break
        verts = np.loadtxt(f, max_rows=nv) if nv else np.empty((0, 6))
        faces = np.loadtxt(f, max_rows=nf, dtype=int) if nf else np.empty((0, 4), dtype=int)
    return np.atleast_2d(verts), (np.atleast_2d(faces) if nf else np.empty((0, 4), dtype=int))


def write_obj(path, vertices, faces, face_regions, regions, colors):
    """将顶点及三角面索引写为 OBJ 网格。"""
    mtl = Path(path).with_suffix(".mtl")
    with mtl.open("w", encoding="ascii") as f:
        for k, name in regions.items():
            f.write(f"newmtl {name}\nKd " + " ".join(f"{x / 255:.5f}" for x in colors[k]) + "\nd 1\n\n")
    with open(path, "w", encoding="ascii") as f:
        f.write(f"mtllib {mtl.name}\n")
        for p in vertices:
            f.write("v " + " ".join(f"{x:.9g}" for x in p) + "\n")
        for k, name in regions.items():
            f.write(f"usemtl {name}\n")
            for face in faces[face_regions == k] + 1:
                f.write("f " + " ".join(str(x) for x in face) + "\n")
