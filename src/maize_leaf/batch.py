"""把同一轮重建、表型、分类和评分关联起来，兼容旧目录和独立 CSV。"""
import hashlib
import json
import os
from pathlib import Path

from .io import sha256_file


def stage_path(run_dir, explicit, relative, default):
    """显式路径优先，其次按批次取文件，最后才用旧版默认值。"""
    if explicit is not None:
        return Path(explicit)
    return Path(run_dir) / relative if run_dir is not None else default


def read_report(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.is_file() else {}


def recorded_path(path, root):
    """同盘使用仓库相对路径，跨盘保留可回读的输入位置。"""
    path, root = Path(path).resolve(), Path(root).resolve()
    if path.drive.lower() != root.drive.lower():
        return path.as_posix()
    return Path(os.path.relpath(path, root)).as_posix()


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def hash_files(folder, filenames):
    return {f: sha256_file(Path(folder) / f) for f in filenames}


def model_signature(folder, *, check=True):
    """只对表型和查看器使用的模型文件取摘要，移动整个批次不影响校验。"""
    folder = Path(folder)
    manifest = read_report(folder / "model_manifest.json") if check else {}
    if manifest and manifest.get("state") != "complete":
        raise ValueError(f"Reconstruction is incomplete: {folder}")
    files = {}
    for plant in sorted(folder.glob("plant_*")):
        stem = plant / "stem_centerline.json"
        if stem.is_file():
            files[stem.relative_to(folder).as_posix()] = sha256_file(stem)
        for p in (plant / "leaves").glob("leaf_*"):
            if p.name.endswith(("_model.npz", "_traits.json", "_quality.json", "_midrib.json",
                                "_points.ply", "_surface.ply")):
                files[p.relative_to(folder).as_posix()] = sha256_file(p)
    signature = digest(files)
    if manifest and manifest.get("models_sha256") != signature:
        raise ValueError(f"Model files changed since reconstruction: {folder}")
    return signature


def check_digest(expected, actual, label):
    if expected and expected != actual:
        raise ValueError(f"Batch mismatch for {label}. Use matching files from one --run-dir.")


def traits_metadata(csv_path):
    path = Path(csv_path)
    if path.name != "leaf_traits.csv":
        return {}
    meta = read_report(path.with_name("traits_metadata.json"))
    for name, expected in meta.get("output_sha256", {}).items():
        if name in ("leaf_traits.csv", "plant_traits.csv", "plant_envelopes.csv"):
            check_digest(expected, sha256_file(path.with_name(name)), name)
    return meta


def classification_metadata(csv_path):
    if csv_path is None or Path(csv_path).name != "leaf_classifications.csv":
        return {}
    path = Path(csv_path)
    report = read_report(path.with_name("classification_report.json"))
    if report.get("classification_sha256"):
        check_digest(report["classification_sha256"], sha256_file(path), path.name)
    return report


def experiment_paths(root, run_dir, manual_labels, *, baseline):
    """两项人工标注实验使用同一批表型和标签，按需核验 K-means 基线。"""
    legacy = Path(root) / "outputs"
    labels = Path(manual_labels) if manual_labels else legacy / "manual_labels/leaf_pose_manual_labels_template.csv"
    traits = stage_path(run_dir, None, "traits/leaf_traits.csv", legacy / "phenotypes_v2/leaf_traits.csv")
    traits_metadata(traits)
    paths = [labels, traits]
    if baseline:
        cls = stage_path(run_dir, None, "classes/leaf_classifications.csv",
                         legacy / "classification_v2/leaf_classifications.csv")
        check_digest(classification_metadata(cls).get("traits_sha256"), sha256_file(traits), "experiment baseline")
        paths.append(cls)
    folder = stage_path(run_dir, None, "manual_calibration", legacy / "manual_calibration_2026-11-27")
    return paths, folder if baseline else folder / "supervised_benchmark"


def viewer_paths(root, run_dir=None, classification_csv=None, index_dir=None, *, default_root):
    """自定义模型目录只自动关联同批相邻的 classes 和 index。"""
    folder = stage_path(run_dir, root, "models", default_root)
    if run_dir is None and folder.resolve() == default_root.resolve():
        cls_default = default_root.parent / "classification_v2/leaf_classifications.csv"
        idx_default = default_root.parent / "index_v2"
    else:
        base = Path(run_dir) if run_dir is not None else (
            folder.parent if folder.name == "models" else folder)
        cls_default = base / "classes/leaf_classifications.csv"
        idx_default = base / "index"
    cls = Path(classification_csv) if classification_csv else cls_default
    idx = Path(index_dir) if index_dir else idx_default
    if classification_csv and not cls.is_file():
        raise FileNotFoundError(cls)
    if index_dir and not (idx / "plant_ideotype_index.csv").is_file():
        raise FileNotFoundError(idx)
    return folder, cls, idx


def verify_viewer_inputs(folder, classification_csv, index_dir):
    """已有来源摘要必须一致。旧版报告仍可通过分类文件与指数输入交叉核对。"""
    models = model_signature(folder)
    cls = Path(classification_csv) if classification_csv else None
    info = classification_metadata(cls) if cls and cls.is_file() else {}
    check_digest(info.get("models_sha256"), models, "models and classification")
    idx = Path(index_dir) if index_dir else None
    index = read_report(idx / "index_report.json") if idx else {}
    check_digest(index.get("models_sha256"), models, "models and scores")
    inputs = index.get("input_sha256", {})
    folder = Path(folder)
    legacy = folder.name == "maize_v2"
    sibling = folder.parent / ("phenotypes_v2" if legacy else "traits")
    local = sibling / "leaf_traits.csv"
    if local.is_file() and (legacy or folder.name == "models"):
        # 同目录可能只重跑了表型提取，此时分类和指数仍相互匹配，却都已经过期。
        actual = sha256_file(local)
        if info and (not info.get("models_sha256") or cls.parent.parent.resolve() == folder.parent.resolve()):
            check_digest(info.get("traits_sha256"), actual, "local traits and classification")
        if index and (not index.get("models_sha256") or idx.parent.resolve() == folder.parent.resolve()):
            check_digest(inputs.get("leaf_traits.csv"), actual, "local traits and scores")
    if cls and cls.is_file():
        check_digest(inputs.get("leaf_classifications.csv"), sha256_file(cls), "classification and scores")
        if info.get("traits_sha256"):
            check_digest(inputs.get("leaf_traits.csv"), info["traits_sha256"], "traits and classification")
    for name in ("plant_ideotype_index.csv", "leaf_ideotype_index.csv", "leaf_review.csv"):
        expected = index.get("output_sha256", {}).get(name)
        if expected:
            check_digest(expected, sha256_file(idx / name), name)
