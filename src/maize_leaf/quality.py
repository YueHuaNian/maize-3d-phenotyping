"""网格拓扑、扫描贴合与反向观测支撑质量审计。

Reproducible topology, seam-continuity and scan-fit checks for leaf models."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from .geometry import MIDRIB_SAMPLES, midrib_support
from .surface import surface_orientation_diagnostics, triangle_areas


def _sample_mesh(model, nu, nv):
    sv, faces = model.mesh_grid(nu, nv)
    return sv, faces, model.evaluate(sv)


def surface_support_diagnostics(model, points, nu=90, nv=25, *, grid=None):
    """按面积统计观测叶面到扫描点云的反向支撑距离。

    Area-weighted distance from the observed part of the blade to its scan."""
    sv, faces, vertices = _sample_mesh(model, nu, nv) if grid is None else grid
    areas = triangle_areas(vertices, faces)
    face_s = sv[faces, 0].mean(axis=1)
    observed = face_s <= model.length_obs
    centers = vertices[faces].mean(axis=1)
    tree = cKDTree(points)
    all_distances = tree.query(centers)[0]
    distances = all_distances[observed]
    weights = areas[observed]
    spacing = float(np.median(tree.query(points, k=2)[0][:, 1]))
    threshold = max(5 * spacing, .1 * model.blade.w_max)
    # 检查最终叶面的中心轨迹，只计观测段，避免把先验延伸段算成缺口。
    s = np.linspace(0., min(model.length, model.length_obs), MIDRIB_SAMPLES)
    center = model.evaluate(np.column_stack([s, np.zeros_like(s)]))
    return {"mean": float(np.average(distances, weights=weights)),
            **midrib_support(center, tree, spacing),
            "area": float(weights.sum()), "nu": nu, "nv": nv,
            "max_distance": float(np.max(all_distances)),
            "far_area_threshold": threshold,
            "far_area_fraction": float(np.sum(areas[all_distances > threshold]) / np.sum(areas)),
            "observed_far_area_fraction": float(np.sum(weights[distances > threshold]) / np.sum(weights))}


def terminal_section_passed(model, apex_spread):
    """按观测域截断的叶片允许开放，收尖模型按长度相关容差检查闭合。"""
    return bool(model.open_tip or apex_spread < max(1e-8, model.length * 1e-7))


def mesh_diagnostics(model, nu=90, nv=25, *, grid=None):
    """检查网格连通、边界、退化面及叶尖闭合。"""
    _, faces, vertices = _sample_mesh(model, nu, nv) if grid is None else grid
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(len(vertices), len(vertices)))
    components, _ = connected_components(graph, directed=False)
    boundary = edges[counts == 1]
    ids, inverse = np.unique(boundary, return_inverse=True)
    be = inverse.reshape(-1, 2)
    bg = coo_matrix((np.ones(len(be)), (be[:, 0], be[:, 1])), shape=(len(ids), len(ids)))
    boundary_components, _ = connected_components(bg, directed=False)
    v = np.linspace(-1.0, 1.0, 41)
    tip = model.evaluate(np.column_stack([np.full(len(v), model.length), v]))
    apex_spread = float(np.max(np.linalg.norm(tip - tip[len(v) // 2], axis=1)))

    # 当 epsilon 缩小时，跳跃仍保持有限；连续接缝位移则按比例缩小。
    # 检查曲线、标架、宽度及外推拼接位置。
    breaks = np.unique(np.r_[model.midrib.t, model.frame.s_grid, model.width_s, model.support_s, model.length_obs])
    eps = model.length * 1e-6
    breaks = breaks[(breaks > eps) & (breaks < model.length - eps)]
    ss, vv = np.meshgrid(breaks, np.linspace(-1.0, 1.0, 5), indexing="ij")
    jumps = []
    for step in (eps, eps * 0.01):
        left = model.evaluate(np.column_stack([(ss - step).ravel(), vv.ravel()]))
        right = model.evaluate(np.column_stack([(ss + step).ravel(), vv.ravel()]))
        jumps.append(np.linalg.norm(right - left, axis=1))
    seam_ratio = float(np.max(jumps[1] / np.maximum(jumps[0], 1e-12))) if len(breaks) else 0.0
    areas = triangle_areas(vertices, faces)
    result = {"finite_vertices": bool(np.isfinite(vertices).all()), "mesh_components": int(components),
              "boundary_components": int(boundary_components), "nonmanifold_edges": int(np.sum(counts > 2)),
              "degenerate_faces": int(np.sum(areas <= 0.0)), "apex_spread": apex_spread, "open_terminal_cross_section": model.open_tip,
              "seam_shrink_ratio": seam_ratio, "nu": nu, "nv": nv}
    result["passed"] = bool(result["finite_vertices"] and components == 1 and boundary_components == 1
                            and result["nonmanifold_edges"] == 0 and result["degenerate_faces"] == 0
                            and terminal_section_passed(model, apex_spread) and seam_ratio < 0.1)
    return result


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _triangle_d2(points, triangles):
    """逐对计算点到闭三角形的距离平方。退化三角形按边处理。"""
    a, b, c = triangles.transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    norm2 = _dot(normal, normal)
    inside = norm2 > 0.
    d2 = np.full(len(points), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge, rel = end - start, points - start
        inside &= _dot(np.cross(edge, rel), normal) >= 0.
        size = _dot(edge, edge)
        t = np.divide(_dot(rel, edge), size, out=np.zeros_like(size), where=size > 0.)
        residual = rel - np.clip(t, 0., 1.)[:, None] * edge
        d2 = np.minimum(d2, _dot(residual, residual))
    height = _dot(points - a, normal)
    d2[inside] = height[inside] ** 2 / norm2[inside]
    return d2


def point_mesh_distances(points, vertices, faces):
    """最近顶点给出上界 U。仅当距面心不超过 U + 面元半径时才可能改善。"""
    if not len(faces):
        raise ValueError("A distance surface needs at least one triangle")
    points = np.asarray(points, dtype=float)
    triangles = np.asarray(vertices, dtype=float)[faces]
    centers = triangles.mean(axis=1)
    radii = np.linalg.norm(triangles - centers[:, None], axis=2).max(axis=1)
    upper = cKDTree(vertices[np.unique(faces)]).query(points)[0]
    best = upper ** 2
    # 分组避免少数拉长的三角面扩大整棵树的检索半径。
    groups = np.frexp(radii)[1]
    for group in np.unique(groups):
        ids = np.flatnonzero(groups == group)
        tree = cKDTree(centers[ids])
        limit = radii[ids].max()
        for first in range(0, len(points), 512):
            block = slice(first, first + 512)
            neighbors = tree.query_ball_point(points[block], np.sqrt(best[block]) + limit,
                                               return_sorted=False)
            counts = np.fromiter(map(len, neighbors), dtype=int)
            if not counts.sum():
                continue
            i = first + np.repeat(np.arange(len(counts)), counts)
            j = ids[np.concatenate(neighbors).astype(np.intp)]
            # 球筛选后再用包围盒距离下界减少面内投影次数。
            tri = triangles[j]
            excess = np.maximum(0., np.maximum(tri.min(axis=1) - points[i], points[i] - tri.max(axis=1)))
            keep = _dot(excess, excess) < best[i]
            i = i[keep]
            np.minimum.at(best, i, _triangle_d2(points[i], tri[keep]))
    return np.sqrt(best)


def scan_fit_diagnostics(model, points, nu=179, nv=49, *, grid=None):
    """计算扫描点到三角网格的距离。连续样条仍有离散化误差。"""
    _, faces, vertices = _sample_mesh(model, nu, nv) if grid is None else grid
    distances = point_mesh_distances(points, vertices, faces)
    spacing = float(np.median(cKDTree(points).query(points, k=2)[0][:, 1]))
    width = float(np.max(model.width(np.linspace(0.0, model.length, 500))))
    # 工程告警采用扫描自身长度单位；此阈值并非
    # 统计置信区间，也不能证明缺失区域恢复准确。
    threshold = max(6.0 * spacing, 0.15 * width)
    p95 = float(np.quantile(distances, 0.95))
    return {"distance_method": "point_triangle", "median": float(np.median(distances)), "p95": p95,
            "rmse": float(np.sqrt(np.mean(distances ** 2))), "spacing": spacing,
            "coverage_3_spacing": float(np.mean(distances <= 3.0 * spacing)),
            "p95_alert_threshold": threshold, "passed": bool(p95 <= threshold), "nu": nu, "nv": nv}


def distance_checks(model, points):
    """正反向损失都用同一细网格，独立于展示网格和拓扑检查。"""
    grid = _sample_mesh(model, 179, 49)
    return (scan_fit_diagnostics(model, points, grid=grid),
            surface_support_diagnostics(model, points, 179, 49, grid=grid))


def distance_loss(fit, support):
    """保留原有长度量纲的损失偏好，不解释成概率。"""
    return float(fit["p95"] + .5 * fit["median"] + support["mean"])


def assemble_audit(orientation, mesh, fit, support):
    """汇总同一曲面的诊断结果，选模和独立复核共用同一通过条件。"""
    return {"orientation": orientation, "mesh": mesh, "fit": fit, "support": support,
            "passed": bool(orientation["reversed_fraction"] == 0.0 and mesh["passed"] and fit["passed"])}


def audit_model(model, retained_points):
    """从模型和保留点重新计算全部质量指标。"""
    grid = _sample_mesh(model, 90, 25)
    return assemble_audit(
        surface_orientation_diagnostics(model, 241, 61),
        mesh_diagnostics(model, grid=grid),
        *distance_checks(model, retained_points),
    )
