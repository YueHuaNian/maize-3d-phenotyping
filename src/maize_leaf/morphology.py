"""玉米叶形先验、左右半宽提取与受约束的叶尖估计。

Maize leaf blade morphology priors and analytical completion models.

References:
- Dornbusch et al. (2011) Annals of Botany 107(5): 865-873:
  Empirical piecewise power-law cereal leaf shape model (distal + basal segments).
- Stewart & Dwyer (1999) Crop Science 39: 422-427; Montgomery (1911):
  Maize leaf area form factor alpha = A / (L * W_max) ~= 0.734 - 0.75.
- Prévot, Aries & Monestiez (1991) Agronomie 11(6): 491-503;
  Fournier & Andrieu (1998) ADEL-Maize: Vertical-plane midrib inclination trajectory.
"""
from dataclasses import dataclass, asdict
import numpy as np
from scipy.optimize import least_squares
from .geometry import MovingFrame, double_reflection_rmf, fit_pspline_gcv, unit


@dataclass
class MaizeShapePrior:
    """保存无量纲 Dornbusch 玉米叶形先验及其离散程度。

    Species prior on dimensionless Dornbusch (2011) maize leaf shape parameters.

    Defaults are a fallback, not literature measurements. Batch estimates require
    lower leave-one-plant-out predictive loss on eligible unpenalized fits.
    """
    xm_mean: float = 0.36
    xm_std: float = 0.10
    klig_mean: float = 0.62
    klig_std: float = 0.16
    c1_mean: float = 1.85
    c1_std: float = 0.45
    c2_mean: float = 2.00
    c2_std: float = 0.55


@dataclass
class DornbuschBlade:
    """用连续分段幂函数表示叶片的纵向宽度轮廓。

    C1 piecewise power-law leaf width model (Dornbusch et al. 2011)."""
    length: float
    w_max: float
    xm: float
    k_lig: float
    c1: float
    c2: float

    def width(self, s):
        """在物理弧长位置计算分段幂函数叶宽。

        Blade width w(s) at physical arc length s in [0, length]."""
        s = np.asarray(s, dtype=float)
        u = np.clip(s / self.length, 0.0, 1.0)
        basal = self.w_max * (1.0 - (1.0 - self.k_lig) * ((self.xm - np.minimum(u, self.xm)) / self.xm) ** self.c2)
        distal = self.w_max * (1.0 - ((np.maximum(u, self.xm) - self.xm) / (1.0 - self.xm)) ** self.c1)
        return np.where(u <= self.xm, basal, distal)

    @property
    def form_factor(self):
        """积分宽度函数，返回相对叶长与最大叶宽的形状系数。

        Exact integral form factor alpha = integral(w(s) ds) / (L * w_max)."""
        a_basal = self.xm * (1.0 - (1.0 - self.k_lig) / (self.c2 + 1.0))
        a_distal = (1.0 - self.xm) * (self.c1 / (self.c1 + 1.0))
        return float(a_basal + a_distal)

    def to_dict(self):
        """将叶形参数和补全状态转为可序列化字典。"""
        d = asdict(self)
        d["form_factor_alpha"] = self.form_factor
        return d


WIDTH_BINS = 32
MIN_SECTION_POINTS = 6
EDGE_QUANTILE = 0.02


def extract_width_profile(s_proj, lateral, length_obs, n_bins=WIDTH_BINS):
    """分段记录扫描跨度和左右支撑。单侧分位区间只提供宽度下界。"""
    s, y = np.asarray(s_proj, float), np.asarray(lateral, float)
    if (s.ndim != 1 or y.shape != s.shape or not np.all(np.isfinite(s)) or
            not np.all(np.isfinite(y)) or not np.isfinite(length_obs) or length_obs <= 0 or n_bins < 1):
        raise ValueError("Invalid width coordinates or bin count")
    valid = (s >= 0) & (s <= length_obs)
    # 即使均匀分布，每段也要有足够点。真实缺口仍然跳过，不能跨越缺口拼点。
    bins = min(n_bins, max(1, int(valid.sum()) // MIN_SECTION_POINTS))
    edges = np.linspace(0., length_obs, bins + 1)
    index = np.searchsorted(edges[1:-1], s[valid], side="right")
    counts = np.bincount(index, minlength=bins)
    used = np.flatnonzero(counts >= MIN_SECTION_POINTS)
    vals = y[valid]
    lo, hi = np.array([np.quantile(vals[index == i], [EDGE_QUANTILE, 1 - EDGE_QUANTILE])
                       for i in used]).reshape(-1, 2).T
    left, right = np.maximum(-lo, 0.), np.maximum(hi, 0.)
    return dict(s=(edges[used] + edges[used + 1]) / 2, counts=counts[used],
                bin_index=used, bin_counts=counts, q_low=lo, q_high=hi,
                w_left=left, w_right=right, w_obs=hi - lo, center_shift=(lo + hi) / 2,
                one_sided=(lo >= 0) | (hi <= 0),
                uses_extreme=(counts[used] - 1) * EDGE_QUANTILE < 1)


def _width_residual(prediction, span, one_sided):
    """单侧区间 [span, +∞) 的有符号距离。双侧用点残差。"""
    delta = prediction - span
    return np.where(one_sided, np.minimum(delta, 0.), delta)


def fit_dornbusch_blade(s_obs, w_obs, length_obs, prior=None, allow_tip_completion=True,
                        *, one_sided=None, regularize=True):
    """用带边界的稳健回归估计叶宽；仅用残差准则比较长度假设。"""
    s_obs, w_obs = np.asarray(s_obs, float), np.asarray(w_obs, float)
    one_sided = np.zeros_like(w_obs, dtype=bool) if one_sided is None else np.asarray(one_sided, bool)
    if (s_obs.ndim != 1 or not s_obs.size or w_obs.shape != s_obs.shape or one_sided.shape != w_obs.shape
            or not np.isfinite(length_obs) or length_obs <= 0 or not np.all(np.isfinite(s_obs))
            or not np.all(np.isfinite(w_obs)) or np.any(w_obs < 0) or np.quantile(w_obs, .95) <= 0):
        raise ValueError("Invalid or empty width profile")
    prior = prior or MaizeShapePrior()
    n = len(s_obs)
    w_max0 = float(np.quantile(w_obs, 0.95))
    scale = max(w_max0, 1e-6)
    xm_obs = float(s_obs[int(np.argmax(w_obs))] / max(length_obs, 1e-9))
    tip_ratio = float(np.median(w_obs[-min(3, n):]) / scale)

    # 按观测叶尖宽比和 Dornbusch 远端幂律推导缺失叶尖长度上界：
    # 叶宽关系 w(u_obs)/w_max = 1 - ((u_obs-xm)/(1-xm))^c1，据此反求 u_obs。
    u_obs_est = prior.xm_mean + (1.0 - prior.xm_mean) * (max(1.0 - min(tip_ratio, 0.85), 0.05) ** (1.0 / prior.c1_mean))
    L_prior = float(np.clip(length_obs / max(u_obs_est, 0.65), length_obs, length_obs * 1.45))

    def _fit(free_length):
        """对给定叶尖范围拟合受约束的叶形参数。"""
        if free_length:
            L_hi = min(length_obs * 1.45, L_prior * 1.15)
            x0 = np.array([L_prior, w_max0, prior.xm_mean, np.clip(float(w_obs[0] / scale), 0.25, 0.95),
                           prior.c1_mean, prior.c2_mean])
            lb = np.array([length_obs, w_max0 * 0.85, max(0.20, prior.xm_mean - 0.12), 0.15,
                           max(1.25, prior.c1_mean - 0.45), max(1.25, prior.c2_mean - 0.55)])
            ub = np.array([L_hi, w_max0 * 1.20, min(0.55, prior.xm_mean + 0.12), 0.98,
                           min(3.0, prior.c1_mean + 0.45), min(3.5, prior.c2_mean + 0.55)])
            prior_w = 0.45
        else:
            x0 = np.array([w_max0, np.clip(xm_obs, 0.18, 0.58),
                           np.clip(float(w_obs[0] / scale), 0.25, 0.95), prior.c1_mean, prior.c2_mean])
            lb = np.array([w_max0 * 0.80, 0.14, 0.15, 1.05, 1.05])
            ub = np.array([w_max0 * 1.25, 0.65, 0.98, 3.8, 4.5])
            prior_w = 0.08
        x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

        def residuals(params):
            """组装观测误差、平滑项及先验项的最小二乘残差。"""
            if free_length:
                L, w_max, xm, k_lig, c1, c2 = params
            else:
                L = length_obs
                w_max, xm, k_lig, c1, c2 = params
            pred = DornbuschBlade(L, w_max, xm, k_lig, c1, c2).width(s_obs)
            data_res = _width_residual(pred, w_obs, one_sided) / scale
            if not regularize:
                return data_res
            reg = prior_w * np.array([
                (xm - prior.xm_mean) / prior.xm_std,
                (k_lig - prior.klig_mean) / prior.klig_std,
                (c1 - prior.c1_mean) / prior.c1_std,
                (c2 - prior.c2_mean) / prior.c2_std,
            ])
            return np.r_[data_res, reg]

        options = dict(bounds=(lb, ub), loss="soft_l1", f_scale=0.12)
        sol = least_squares(residuals, x0, max_nfev=400, **options)
        retry = sol.status == 0
        if retry:
            sol = least_squares(residuals, sol.x, max_nfev=3600, **options)
        if free_length:
            blade = DornbuschBlade(*[float(v) for v in sol.x])
            k_params = 6
        else:
            blade = DornbuschBlade(float(length_obs), *[float(v) for v in sol.x])
            k_params = 5
        names = ("length", "w_max", "xm", "k_lig", "c1", "c2")[-k_params:]
        blade.fit_info = dict(success=bool(sol.success), status=int(sol.status), retried=retry,
                              evaluations=int(sol.nfev) + (400 if retry else 0),
                              bounds=[key for key, flag in zip(names, sol.active_mask) if flag],
                              data_rank=int(np.linalg.matrix_rank(sol.jac[:n])))
        err = _width_residual(blade.width(s_obs), w_obs, one_sided) / scale
        rss = max(float(np.sum(err ** 2)), 1e-12)
        bic = n * np.log(rss / n) + k_params * np.log(n)
        # 最优值触及人为长度上界，并不能辨识实际缺失叶尖。
        # 将此上界当成测得叶长，可能在仅去除内部叶缘时产生
        # 较大且不稳定的延长，因此需显式标记边界受限状态。
        blade.completion_at_length_bound = bool(free_length and
            (L_hi - blade.length) <= 1e-3 * (L_hi - length_obs))
        return blade, bic

    blade_intact, bic_intact = _fit(free_length=False)
    blade_intact.completion_status = "disabled" if not allow_tip_completion else "not_supported"
    blade_intact.fits = {"fixed": blade_intact.fit_info}
    if not allow_tip_completion or tip_ratio <= 0.22 or n <= 6:
        return blade_intact

    blade_ext, bic_ext = _fit(free_length=True)
    blade_ext.fits = blade_intact.fits
    blade_ext.fits["free"] = blade_ext.fit_info
    # 单侧下界与稳健惩罚破坏经典 BIC 的似然解释。只用作候选排序。
    if all(f["success"] for f in blade_ext.fits.values()) and bic_ext + 4.0 < bic_intact:
        blade_ext.completion_status = "boundary_limited" if blade_ext.completion_at_length_bound else "estimated"
        return blade_ext
    return blade_intact


def _shape_vector(blade):
    return np.array([blade.xm, blade.k_lig, blade.c1, blade.c2])


def _plant_prior(vectors):
    """各株等权，以株内中位数估计株间中心和离散程度。"""
    center = np.median(vectors, axis=0)
    scale = np.median(np.abs(vectors - center), axis=0) / 0.6744897501960817
    if np.any(scale <= np.finfo(float).eps):
        return None
    return MaizeShapePrior(*map(float, np.column_stack((center, scale)).ravel()))


def _prior_loss(prior, vector):
    """对角正态预测损失（略去常量），用于同时比较中心与尺度。"""
    mu = np.array([prior.xm_mean, prior.klig_mean, prior.c1_mean, prior.c2_mean])
    sd = np.array([prior.xm_std, prior.klig_std, prior.c1_std, prior.c2_std])
    return float(np.sum(np.log(sd) + .5 * ((vector - mu) / sd) ** 2))


def calibrate_prior_from_leaves(by_plant, base_prior=None):
    """只接收独立筛选过的无正则拟合。每次留整株，防止同株重复计权。"""
    base = base_prior or MaizeShapePrior()
    vectors = {plant: np.median([_shape_vector(b) for b in leaves], axis=0)
               for plant, leaves in by_plant.items() if leaves}
    report = dict(eligible_plants=len(vectors), eligible_leaves=sum(map(len, by_plant.values())),
                  source="fallback", folds=[])
    # 留出一株后至少三株，才有非平凡的中位数与中位绝对偏差。
    if len(vectors) < 4:
        report["reason"] = "insufficient_plants"
        return base, report
    candidate = _plant_prior(list(vectors.values()))
    for plant, target in vectors.items():
        train = [v for p, v in vectors.items() if p != plant]
        estimate = _plant_prior(train)
        if estimate is None or candidate is None:
            report["reason"] = "zero_dispersion"
            return base, report
        report["folds"].append(dict(plant=plant, candidate=_prior_loss(estimate, target),
                                    fallback=_prior_loss(base, target)))
    if sum(f["candidate"] - f["fallback"] for f in report["folds"]) >= 0:
        report["reason"] = "no_predictive_gain"
        return base, report
    report.update(source="plant_median_mad", reason="lower_held_plant_loss")
    return candidate, report


def extrapolate_midrib_and_frame(curve, frame, length_obs, length_total, n_grid=240):
    """以阻尼倾角延长参考中脉和标架，供历史补全策略使用。

    Engineering damped-inclination extension from L_obs to L_total.

    Fit the distal 25% inclination slope, limit upward bending, and integrate
    unit tangents. This is not a verbatim implementation of Prevot or ADEL-Maize.
    """
    if length_total <= length_obs + 1e-6:
        return curve, frame

    s_obs_grid = np.linspace(0.0, length_obs, 200)
    p_obs = curve(s_obs_grid)
    t_obs = unit(curve(s_obs_grid, nu=1))

    # 在观测弧长最后 25% 范围估计远端倾角和曲率变化率。
    tail_mask = s_obs_grid >= 0.75 * length_obs
    s_tail = s_obs_grid[tail_mask] - length_obs
    t_tail = t_obs[tail_mask]
    theta_tail = np.arcsin(np.clip(t_tail[:, 2], -1.0, 1.0))
    horiz_tail = t_tail[:, :2]
    az_vec = unit(np.mean(horiz_tail, axis=0))

    # 线性拟合末端倾角，最多延长到垂直下垂角 -pi/2。
    kappa = float(np.polyfit(s_tail, theta_tail, 1)[0]) if len(s_tail) >= 3 else 0.0
    # 按重力下垂的工程假设限制不合理的向上卷曲。
    kappa = min(kappa, 0.0)
    theta_end = float(theta_tail[-1])

    ext_len = length_total - length_obs
    n_ext = max(12, int(np.ceil(ext_len / max(length_obs / 200.0, 1e-6))))
    ds = ext_len / n_ext
    s_ext = length_obs + np.arange(1, n_ext + 1) * ds

    p_ext = []
    t_ext = []
    p_curr = p_obs[-1].copy()
    for s_val in s_ext:
        delta = s_val - length_obs
        # 将向下曲率指数衰减，平滑趋向垂直下垂。
        theta = max(-0.48 * np.pi, theta_end + kappa * delta * np.exp(-0.5 * delta / max(length_obs, 1e-6)))
        t_vec = unit(np.array([np.cos(theta) * az_vec[0], np.cos(theta) * az_vec[1], np.sin(theta)]))
        p_curr = p_curr + ds * t_vec
        p_ext.append(p_curr.copy())
        t_ext.append(t_vec)

    s_all = np.r_[s_obs_grid, s_ext]
    p_all = np.vstack([p_obs, np.asarray(p_ext)])
    ext_curve, _ = fit_pspline_gcv(s_all, p_all, n_basis=min(22, len(curve.c) + 6), lam_bounds=(1e-8, 1e-2))

    # 从观测端点标架出发，用双反射 RMF 平滑延长无扭转标架。
    t_end, _, n_end = frame.evaluate(length_obs)
    p_ext_full = np.vstack([p_obs[-1:], np.asarray(p_ext)])
    t_ext_full = np.vstack([t_end, np.asarray(t_ext)])
    T_e, B_e, N_e = double_reflection_rmf(p_ext_full, t_ext_full, n0=n_end[0])

    s_f_all = np.r_[frame.s_grid, s_ext]
    T_all = np.vstack([frame.T_grid, T_e[1:]])
    B_all = np.vstack([frame.B_grid, B_e[1:]])
    N_all = np.vstack([frame.N_grid, N_e[1:]])
    return ext_curve, MovingFrame(s_f_all, T_all, B_all, N_all)
