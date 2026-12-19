"""Read-only manual-label calibration, with plant-grouped nested validation.

Run with the project's .venv Python. Only NumPy, SciPy and the standard
library are used. All output paths are relative to the repository root.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.spatial.distance import cdist
from scipy.stats import f_oneway, kruskal

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".vendor")]
from maize_leaf.batch import experiment_paths, recorded_path  # noqa: E402
from maize_leaf.io import read_csv, sha256_file  # noqa: E402
from maize_leaf.classification import (  # noqa: E402
    DEFAULT_POSE_POLICY, PRIMARY_FEATURES, KMeansModel, RobustScaler,
    adjusted_rand_index, contextual_predict, fit_and_anchor,
    normalized_mutual_info, semantic_anchor_order,
)

SEED = 2026
GAMMAS = (0, .25, .5, .75, 1., 1.5, 2., 3.)
LEVELS = (0., .25, .5, 1., 2., 4.)
CS = (.05, .1, .25, .5, 1., 2., 5., 10.)
LAMBDAS = (0., .1, .25, .5, .75, 1.)
GATES = (.2, .25, .3, .35, .4, 1.)
DEFAULT = dict(compact_max_relative_area=DEFAULT_POSE_POLICY["compact_max_relative_area"],
               apical_height_span=DEFAULT_POSE_POLICY["apical_height_span"],
               compact_distance_ratio=DEFAULT_POSE_POLICY["endpoint_distance_ratio"],
               droop_distance_ratio=DEFAULT_POSE_POLICY["endpoint_distance_ratio"],
               droop_max_relative_height=1.)
CANDIDATES = ["projection_ratio", "droop_ratio", "tip_gain", "norm_base_height",
              "far_end_height_diff", "far_end_stem_dist"]


def key(row):
    return row["plant_id"].removeprefix("plant_"), int(row["leaf_id"])


def load_data(inputs):
    manual, traits, baseline = [read_csv(p) for p in inputs]
    for rows in (manual, traits, baseline):
        assert len(rows) == len({key(r) for r in rows}) == 90
    tm, bm = {key(r): r for r in traits}, {key(r): r for r in baseline}
    assert set(tm) == set(bm) == {key(r) for r in manual}
    rows = []
    for label in manual:
        r = dict(tm[key(label)])
        r["relative_height"] = r["stem_rel_height"]
        if not r.get("far_dz_norm"):
            r["far_dz_norm"] = np.clip(float(r["far_end_height_diff"]) /
                                       max(float(r["observed_length"]), 1e-6), -1, 1)
        r.update(manual_label=int(label["manual_label"]),
                 uncertain=int(label["uncertain"]), manual_note=label["note"],
                 baseline=int(bm[key(label)]["cluster_kmeans_id"]),
                 baseline_stored_oof=("convergent", "expanded", "drooping").index(
                     bm[key(label)]["cluster_kmeans_lopo_oof"]))
        rows.append(r)
    x = np.array([[float(r[f]) for f in PRIMARY_FEATURES] for r in rows])
    y = np.array([r["manual_label"] for r in rows], dtype=int)
    plants = np.array([key(r)[0] for r in rows])
    assert len(set(plants)) == 14 and np.bincount(y, minlength=3).tolist() == [6, 74, 10]
    assert np.isfinite(x).all()
    return rows, x, y, plants


def cmatrix(y, pred):
    pred = np.atleast_2d(pred).astype(int)
    result = np.empty((len(pred), 3, 3), dtype=int)
    for a in range(3):
        for b in range(3):
            result[:, a, b] = np.sum((y == a)[None, :] & (pred == b), axis=1)
    return result


def score_many(y, pred):
    cm = cmatrix(y, pred).astype(float)
    actual, guessed = cm.sum(axis=2), cm.sum(axis=1)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * tp, actual + guessed, out=np.zeros_like(tp), where=actual + guessed > 0)
    n = cm.sum(axis=(1, 2))
    po = tp.sum(axis=1) / n
    pe = np.sum(actual * guessed, axis=1) / n**2
    kappa = np.divide(po - pe, 1 - pe, out=np.ones_like(po), where=1-pe > 1e-15)
    return np.column_stack((f1.mean(axis=1), recall.mean(axis=1), kappa))


def metrics(y, pred):
    cm = cmatrix(y, pred)[0]
    actual, guessed = cm.sum(axis=1), cm.sum(axis=0)
    tp = np.diag(cm)
    precision = np.divide(tp, guessed, out=np.zeros(3), where=guessed > 0)
    recall = np.divide(tp, actual, out=np.zeros(3), where=actual > 0)
    f1 = np.divide(2 * tp, actual + guessed, out=np.zeros(3), where=actual+guessed > 0)
    weights = (np.arange(3)[:, None] - np.arange(3)[None, :])**2 / 4
    expected = np.outer(actual, guessed) / len(y)
    qden = np.sum(weights * expected)
    return dict(accuracy=float(tp.sum()/len(y)), balanced_accuracy=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(f1 @ actual / len(y)),
                per_class_precision=precision.tolist(), per_class_recall=recall.tolist(),
                per_class_f1=f1.tolist(), cohen_kappa=float(score_many(y, pred)[0, 2]),
                quadratic_weighted_kappa=float(1-np.sum(weights*cm)/qden) if qden else 1.,
                ari=adjusted_rand_index(y, pred), nmi=normalized_mutual_info(y, pred),
                confusion_matrix=cm.tolist())


def normalize(w):
    w = np.maximum(np.asarray(w, dtype=float), 0)
    if w.sum() <= 1e-14:
        return np.ones(5)
    return 5 * w / w.sum()


def separation(x, y, statistic):
    groups = [x[y == c] for c in range(3)]
    assert all(len(g) > 0 for g in groups), "A training class is absent"
    if statistic == "F":
        values = f_oneway(*groups, axis=0).statistic
    else:
        values = kruskal(*groups, axis=0).statistic
    assert np.isfinite(values).all()
    return np.maximum(values, 0)


def power_weights(x, y, statistic, gamma):
    return normalize(separation(x, y, statistic)**gamma)


def policy_grid(shared=False):
    areas, spans = (.25, .30, .35, .40, .45, .50), (.05, .10, .15, .20)
    ratios = (.30, .35, .40, .45, .50, .55, .60, 2/3, .75)
    compact, droop = (.35, .45, .55, 2/3, .80, 1.), (.25, .30, .35, .40, .45, .50, .55, .60, 2/3)
    pairs = [(r, r) for r in ratios] if shared else list(itertools.product(compact, droop))
    policies = [dict(compact_max_relative_area=a, apical_height_span=h,
                     compact_distance_ratio=c, droop_distance_ratio=d,
                     droop_max_relative_height=1.)
                for a, h, (c, d) in itertools.product(areas, spans, pairs)]
    # Prefer the existing rule on exact metric ties, then the declared grid order.
    return sorted(policies, key=lambda p: sum(abs(p[k]-DEFAULT[k]) for k in DEFAULT))


def decision_parts(model, z, x, plants):
    d = cdist(z, model.centers_)
    height = x[:, 3]
    top = np.empty(len(x))
    for p in np.unique(plants):
        mask = plants == p
        top[mask] = height[mask].max()
    return np.column_stack((d.argmin(axis=1), x[:, 1], top-height, height,
                            d[:, 0]/np.maximum(d[:, 1:].min(axis=1), 1e-12),
                            d[:, 2]/np.maximum(d[:, 1], 1e-12)))


def apply_policies(parts, policies):
    q = np.array([[p[k] for k in DEFAULT] for p in policies])
    raw, area, gap, height, cm, dm = parts.T
    compact = ((raw == 0)[None, :] & (area[None, :] <= q[:, 0, None]) &
               (gap[None, :] <= q[:, 1, None]) & (cm[None, :] <= q[:, 2, None]))
    droop = ((raw == 2)[None, :] & (dm[None, :] <= q[:, 3, None]) &
             (height[None, :] <= q[:, 4, None]))
    return np.where(compact, 0, np.where(droop, 2, 1))


def contextual_predict_ext(model, z, x_raw, plant_ids, policy):
    """Separate compact/droop margins; height gate defaults to no restriction."""
    if policy is None:
        return model.predict(z)
    return apply_policies(decision_parts(model, z, x_raw, plant_ids), [policy])[0]


def softmax_fit(x, y, c):
    counts = np.bincount(y, minlength=3)
    sample_weight = len(y) / (3 * counts[y])
    sample_weight /= sample_weight.sum()
    design = np.column_stack((x, np.ones(len(x))))
    target = np.eye(3)[y]

    def loss_grad(flat):
        beta = flat.reshape(3, 6)
        logits = design @ beta.T
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -np.sum(sample_weight[:, None] * target * logp)
        # Explicit convention: average balanced CE + ||W||^2/(2*C*n).
        loss += np.sum(beta[:, :5]**2)/(2*c*len(y))
        grad = ((np.exp(logp)-target)*sample_weight[:, None]).T @ design
        grad[:, :5] += beta[:, :5]/(c*len(y))
        return float(loss), grad.ravel()

    result = minimize(loss_grad, np.zeros(18), jac=True, method="L-BFGS-B",
                      options={"maxiter": 500, "gtol": 1e-8, "ftol": 1e-12})
    if not result.success:
        raise RuntimeError(f"Softmax did not converge: {result.message}")
    return result.x.reshape(3, 6), loss_grad


class SearchContext:
    """All data-dependent search happens within these explicit plant subsets."""

    def __init__(self, x, y, plants, ids, cross_validate):
        self.x, self.y, self.plants = x, y, plants
        self.ids = np.asarray(ids, dtype=int)
        self.cross_validate = cross_validate
        self.folds = []
        if cross_validate:
            for p in sorted(set(plants[self.ids])):
                te = self.ids[plants[self.ids] == p]
                tr = self.ids[plants[self.ids] != p]
                assert not set(plants[tr]) & set(plants[te])
                self.folds.append((tr, te))
        else:
            self.folds = [(self.ids, self.ids)]
        self.eval_ids = np.concatenate([te for _, te in self.folds])
        self.truth = y[self.eval_ids]
        self.cluster_cache = {}
        self.part_cache = {}
        self.linear_cache = {}
        self.search_evaluations = Counter()

    def parts(self, specification):
        spec_key = json.dumps(specification, sort_keys=True)
        if spec_key in self.part_cache:
            return self.part_cache[spec_key]
        all_parts = []
        for tr, te in self.folds:
            w = (power_weights(self.x[tr], self.y[tr], specification["statistic"], specification["gamma"])
                 if specification["kind"] == "power" else specification["weights"])
            cache_key = (tuple(tr), tuple(np.round(w, 11)))
            if cache_key not in self.cluster_cache:
                scaler = RobustScaler(w).fit(self.x[tr])
                model = KMeansModel(n_init=15, seed=SEED).fit(scaler.transform(self.x[tr]))
                remap, _ = semantic_anchor_order(model.centers_, PRIMARY_FEATURES)
                model.centers_ = model.centers_[np.argsort(remap)]
                self.cluster_cache[cache_key] = decision_parts(
                    model, scaler.transform(self.x[te]), self.x[te], self.plants[te])
                self.search_evaluations["kmeans_fits_n_init_15"] += 1
            all_parts.append(self.cluster_cache[cache_key])
        result = np.concatenate(all_parts)
        self.part_cache[spec_key] = result
        return result

    def best_policy(self, spec, policies):
        pred = apply_policies(self.parts(spec), policies)
        scores = score_many(self.truth, pred)
        best = max(range(len(scores)), key=lambda j: tuple(scores[j]))
        self.search_evaluations["policy_candidates_scored"] += len(policies)
        return tuple(scores[best]), policies[best]

    def evaluate(self, spec, policy):
        parts = self.parts(spec)
        pred = parts[:, 0].astype(int) if policy is None else apply_policies(parts, [policy])[0]
        return tuple(score_many(self.truth, pred)[0])

    def linear_predictions(self, spec):
        cache_key = json.dumps(spec, sort_keys=True)
        if cache_key not in self.linear_cache:
            self.linear_cache[cache_key] = np.concatenate([
                linear_predict(self.x[tr], self.y[tr], self.x[te], spec)[0]
                for tr, te in self.folds])
        return self.linear_cache[cache_key]

    def linear_search(self, specs):
        return max(specs, key=lambda spec: tuple(score_many(self.truth, self.linear_predictions(spec))[0]))


def fixed_spec(w):
    return dict(kind="fixed", weights=normalize(w).tolist())


def free_search(ctx, policy, joint=False, extra_starts=()):
    """Bounded multi-start coordinate ascent, then two continuous step sizes.

    A heuristic optimum is reported, never a proof of a global upper bound.
    Each candidate's objective is resubstitution for full fitting, or pooled
    inner-LOPO predictions for nested selection. No outer labels are consulted.
    """
    rng = np.random.default_rng(SEED)
    starts = [np.ones(5), power_weights(ctx.x[ctx.ids], ctx.y[ctx.ids], "F", 1.)]
    starts += [normalize(np.eye(5)[j]*3.75 + .25) for j in range(5)]
    starts += [normalize(rng.dirichlet(np.ones(5)))]
    starts += [normalize(w) for w in extra_starts]
    grid = policy_grid()
    candidates = []
    evaluated = {}

    def objective(w, p):
        spec = fixed_spec(w)
        ck = (tuple(np.round(spec["weights"], 11)), json.dumps(p, sort_keys=True))
        if ck not in evaluated:
            evaluated[ck] = ctx.evaluate(spec, p)
        return evaluated[ck]

    for start in starts:
        w, p = normalize(start), policy
        if joint:
            score, p = ctx.best_policy(fixed_spec(w), grid)
        else:
            score = objective(w, p)
        for _ in range(2):
            old = score
            for j in range(5):
                trials = [w.copy()]
                for value in LEVELS:
                    v = w.copy()
                    v[j] = value
                    if v.sum() > 0:
                        trials.append(normalize(v))
                best = max(trials, key=lambda v: objective(v, p))
                s = objective(best, p)
                if s > score:
                    w, score = best, s
            if joint:
                score, p = ctx.best_policy(fixed_spec(w), grid)
            if score <= old:
                break
        candidates.append((score, w.copy(), p))
    candidates.sort(key=lambda item: item[0], reverse=True)
    refined = []
    for score, w, p in candidates[:5]:
        for step in (.10, .03):
            for j in range(5):
                trials = [w.copy()]
                for sign in (-1, 1):
                    v = w.copy()
                    v[j] = max(0., v[j] + sign*step)
                    trials.append(normalize(v))
                best = max(trials, key=lambda v: objective(v, p))
                s = objective(best, p)
                if s > score:
                    w, score = best, s
            if joint:
                score, p = ctx.best_policy(fixed_spec(w), grid)
        refined.append((score, w, p))
    score, w, p = max(candidates + refined, key=lambda item: item[0])
    return dict(family="cluster", specification=fixed_spec(w), policy=p,
                selection_score=list(score), search_unique_weight_policy_pairs=len(evaluated))


def linear_predict(train_x, train_y, test_x, spec):
    scaler = RobustScaler().fit(train_x)
    z, v = scaler.transform(train_x), scaler.transform(test_x)
    if spec["kind"] == "centroid":
        reducer = np.mean if spec["prototype"] == "mean" else np.median
        centers = np.array([reducer(z[train_y == c], axis=0) for c in range(3)])
        return cdist(v, centers).argmin(axis=1), None
    if spec["kind"] == "logreg":
        beta, _ = softmax_fit(z, train_y, spec["C"])
        return (v @ beta[:, :5].T + beta[:, 5]).argmax(axis=1), beta
    centers = np.array([z[train_y == c].mean(axis=0) for c in range(3)])
    residual = z - centers[train_y]
    cov = residual.T @ residual / (len(z)-3)
    lam = spec["lambda"]
    cov = (1-lam)*cov + lam*np.diag(np.diag(cov))
    # A fixed numerical ridge is not a searched parameter.
    inv = np.linalg.pinv(cov + np.eye(5)*1e-10)
    priors = (np.bincount(train_y, minlength=3)/len(train_y)
              if spec["prior"] == "empirical" else np.ones(3)/3)
    scores = v @ inv @ centers.T - .5*np.sum((centers @ inv)*centers, axis=1) + np.log(priors)
    return scores.argmax(axis=1), None


def select_all(ctx):
    result = {"C0_baseline": dict(family="cluster", specification=fixed_spec(np.ones(5)), policy=DEFAULT)}
    for statistic in ("F", "H"):
        options = [dict(kind="power", statistic=statistic, gamma=g) for g in GAMMAS]
        spec = max(options, key=lambda s: ctx.evaluate(s, DEFAULT))
        result[f"C1_power_weights_default_policy_{statistic}"] = dict(
            family="cluster", specification=spec, policy=DEFAULT,
            selection_score=list(ctx.evaluate(spec, DEFAULT)))
    result["C2_free_weights_default_policy"] = free_search(ctx, DEFAULT)
    result["C2_raw_kmeans"] = free_search(ctx, None)
    for shared, name in ((True, "C3a_default_weights_shared_policy"),
                         (False, "C3b_default_weights_split_policy")):
        score, p = ctx.best_policy(fixed_spec(np.ones(5)), policy_grid(shared))
        result[name] = dict(family="cluster", specification=fixed_spec(np.ones(5)),
                            policy=p, selection_score=list(score))
    options = []
    for g in GAMMAS:
        spec = dict(kind="power", statistic="F", gamma=g)
        score, p = ctx.best_policy(spec, policy_grid())
        options.append((score, spec, p))
    score, spec, p = max(options, key=lambda item: item[0])
    result["C4_joint_power_weights_and_policy"] = dict(
        family="cluster", specification=spec, policy=p, selection_score=list(score))
    result["C5_joint_free_weights_and_policy"] = free_search(
        ctx, p, joint=True,
        extra_starts=(result["C2_free_weights_default_policy"]["specification"]["weights"],))
    for base in ("C3b_default_weights_split_policy", "C4_joint_power_weights_and_policy",
                 "C5_joint_free_weights_and_policy"):
        chosen = result[base]
        policies = [dict(chosen["policy"], droop_max_relative_height=g) for g in reversed(GATES)]
        score, p = ctx.best_policy(chosen["specification"], policies)
        result["C6_basal_gate_on_" + base.split("_")[0]] = dict(
            family="cluster", specification=chosen["specification"], policy=p,
            base_model=base, extra_degrees_of_freedom=1,
            selection_score=list(score))
    for prototype in ("mean", "median"):
        result[f"S1_nearest_centroid_{prototype}"] = dict(
            family="linear", specification=dict(kind="centroid", prototype=prototype))
    result["S2_l2_logreg_balanced"] = dict(family="linear", specification=ctx.linear_search(
        [dict(kind="logreg", C=c) for c in CS]))
    for prior in ("empirical", "balanced"):
        result[f"S3_shrinkage_lda_{prior}"] = dict(family="linear", specification=ctx.linear_search(
            [dict(kind="lda", **{"lambda": lam}, prior=prior) for lam in LAMBDAS]))
    return result


def resolved(config, x, y):
    config = json.loads(json.dumps(config))
    spec = config["specification"]
    if spec["kind"] == "power":
        config["learned_weights"] = power_weights(x, y, spec["statistic"], spec["gamma"]).tolist()
    elif config["family"] == "cluster":
        config["learned_weights"] = spec["weights"]
    return config


def evaluate_config(config, train_ids, test_ids, x, y, plants, cache, seed=SEED):
    if config["family"] == "linear":
        return linear_predict(x[train_ids], y[train_ids], x[test_ids], config["specification"])[0]
    spec = config["specification"]
    w = (power_weights(x[train_ids], y[train_ids], spec["statistic"], spec["gamma"])
         if spec["kind"] == "power" else np.array(spec["weights"]))
    ck = (tuple(train_ids), tuple(np.round(w, 11)), seed)
    if ck not in cache:
        sc, model, _, _ = fit_and_anchor(x[train_ids], PRIMARY_FEATURES,
                                        seed=seed, feature_weights=w)
        cache[ck] = (sc, model)
    sc, model = cache[ck]
    return contextual_predict_ext(model, sc.transform(x[test_ids]), x[test_ids], plants[test_ids], config["policy"])


def selection_job(args):
    x, y, plants, heldout = args
    ids = np.arange(len(y)) if heldout is None else np.flatnonzero(plants != heldout)
    ctx = SearchContext(x, y, plants, ids, cross_validate=heldout is not None)
    start = time.perf_counter()
    selected = select_all(ctx)
    predictions = {}
    cache = {}
    test = ids if heldout is None else np.flatnonzero(plants == heldout)
    for name, config in selected.items():
        predictions[name] = evaluate_config(config, ids, test, x, y, plants, cache).tolist()
        selected[name] = resolved(config, x[ids], y[ids])
    return dict(heldout_plant=heldout, test_indices=test.tolist(), selected=selected,
                predictions=predictions, seconds=time.perf_counter()-start,
                evaluations=dict(ctx.search_evaluations))


def stability(configs):
    result = dict(n_outer_folds=len(configs))
    parameter_sets = Counter(json.dumps(c["specification"], sort_keys=True) + "|" +
                             json.dumps(c.get("policy"), sort_keys=True) for c in configs)
    result["parameter_set_counts"] = dict(parameter_sets)
    if "learned_weights" in configs[0]:
        values = np.array([c["learned_weights"] for c in configs])
        result["weights"] = dict(mean=values.mean(axis=0).tolist(), median=np.median(values, axis=0).tolist(),
                                 std=values.std(axis=0).tolist(), minimum=values.min(axis=0).tolist(),
                                 maximum=values.max(axis=0).tolist())
    for field in ("gamma", "statistic", "C", "lambda", "prior", "prototype"):
        if field in configs[0]["specification"]:
            result[field + "_counts"] = dict(Counter(str(c["specification"][field]) for c in configs))
    if configs[0].get("policy"):
        result["policy_counts"] = {k: dict(Counter(str(c["policy"][k]) for c in configs)) for k in DEFAULT}
    return result


def write_csv(path, rows):
    assert rows
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def discriminability(rows, y):
    output = []
    for feature in PRIMARY_FEATURES + CANDIDATES:
        vals = np.array([float(r[feature]) for r in rows])
        groups = [vals[y == c] for c in range(3)]
        f, fp = f_oneway(*groups)
        h, hp = kruskal(*groups)
        record = dict(feature=feature, role="primary" if feature in PRIMARY_FEATURES else "candidate",
                      units="degrees" if feature == "stem_leaf_angle_deg" else
                      "input_coordinate_units" if feature in ("far_end_height_diff", "far_end_stem_dist") else "dimensionless",
                      F_stat=float(f), F_p_value=float(fp), H_stat=float(h), H_p_value=float(hp))
        for c, group in enumerate(groups):
            q25, med, q75 = np.quantile(group, [.25, .5, .75])
            record.update({f"class_{c}_n": len(group), f"class_{c}_median": float(med),
                           f"class_{c}_q25": float(q25), f"class_{c}_q75": float(q75),
                           f"class_{c}_IQR": float(q75-q25)})
        output.append(record)
    # Benjamini-Hochberg within each of the two exploratory 11-feature families.
    for prefix in ("F", "H"):
        pv = np.array([r[f"{prefix}_p_value"] for r in output])
        order = np.argsort(pv)
        adjusted = np.minimum.accumulate((pv[order]*len(pv)/np.arange(1, len(pv)+1))[::-1])[::-1]
        for idx, value in zip(order, adjusted):
            output[idx][f"{prefix}_BH_q_value"] = float(min(1., value))
    return output


def gradient_check(x, y):
    z = RobustScaler().fit_transform(x)
    _, objective = softmax_fit(z, y, 1.)
    rng = np.random.default_rng(SEED)
    point = rng.normal(0, .1, 18)
    grad = objective(point)[1]
    numeric = np.zeros(18)
    eps = 1e-6
    for i in range(18):
        delta = np.zeros(18)
        delta[i] = eps
        numeric[i] = (objective(point+delta)[0]-objective(point-delta)[0])/(2*eps)
    error = float(np.max(np.abs(grad-numeric)))
    assert error < 1e-6
    return error


def validate_report(report, y):
    assert report["baseline_audit"]["full_matches_stored_seed_2026"]
    for model in report["models"].values():
        assert len(model["outer_fold_parameters"]) == 14
        for scope in ("full_fit", "fixed_full_parameters_lopo", "nested_lopo"):
            m = model[scope]["metrics"]
            cm = np.array(m["confusion_matrix"])
            assert cm.sum(axis=1).tolist() == [6, 74, 10] and cm.sum() == 90
            np.testing.assert_allclose(m["accuracy"], cm.trace()/90, rtol=0, atol=1e-14)
            reproduced = metrics(y, model[scope]["predictions"])
            assert reproduced == m
        if model["full_fit"]["parameters"]["family"] == "cluster":
            w = model["full_fit"]["parameters"]["learned_weights"]
            assert min(w) >= 0 and abs(sum(w)-5) < 1e-9
    # allow_nan=False recursively rejects NaN and infinity anywhere in the JSON.
    json.dumps(report, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--run-dir", type=Path, help="批次目录，实验结果保存在 manual_calibration 下")
    parser.add_argument("--manual-labels", type=Path, help="90 片叶的人工标签表")
    parser.add_argument("--output", type=Path, help="另存实验结果，不改变批次输入")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    start = time.perf_counter()
    inputs, out = experiment_paths(ROOT, args.run_dir, args.manual_labels, baseline=True)
    out = args.output or out
    hashes = {recorded_path(p, ROOT): sha256_file(p) for p in inputs}
    rows, x, y, plants = load_data(inputs)
    print("90 leaves / 14 plants; label counts [6, 74, 10]; starting grouped searches", flush=True)
    jobs = [(x, y, plants, p) for p in [None] + sorted(set(plants))]
    results = {}
    if args.workers == 1:
        iterator = map(selection_job, jobs)
        for result in iterator:
            results[result["heldout_plant"]] = result
            print(f"Selected {result['heldout_plant'] or 'full'} in {result['seconds']:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(selection_job, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                results[result["heldout_plant"]] = result
                print(f"Selected {result['heldout_plant'] or 'full'} in {result['seconds']:.1f}s", flush=True)
    full, folds = results[None], [results[p] for p in sorted(set(plants))]
    ids = np.arange(len(y))
    models, comparison, cache = {}, [], {}
    for name, config in full["selected"].items():
        # Freeze the actual numerical full-data weights, including power rules.
        fixed = json.loads(json.dumps(config))
        if fixed["family"] == "cluster":
            fixed["specification"] = fixed_spec(config["learned_weights"])
        frozen_oof, nested = np.empty(90, int), np.empty(90, int)
        for fold in folds:
            te = np.array(fold["test_indices"])
            tr = np.flatnonzero(plants != fold["heldout_plant"])
            frozen_oof[te] = evaluate_config(fixed, tr, te, x, y, plants, cache)
            nested[te] = fold["predictions"][name]
        configs = [f["selected"][name] for f in folds]
        model = dict(full_fit=dict(parameters=config, predictions=full["predictions"][name]),
                     fixed_full_parameters_lopo=dict(parameters=fixed, predictions=frozen_oof.tolist()),
                     nested_lopo=dict(predictions=nested.tolist()),
                     outer_fold_parameters=[dict(heldout_plant=f["heldout_plant"],
                                                 n_training_plants=13, n_inner_folds=13,
                                                 parameters=f["selected"][name]) for f in folds],
                     stability=stability(configs))
        for scope in ("full_fit", "fixed_full_parameters_lopo", "nested_lopo"):
            met = metrics(y, model[scope]["predictions"])
            model[scope]["metrics"] = met
            record = dict(model=name, scope=scope, n_leaves=90, n_plants=14)
            for k, value in met.items():
                record[k] = json.dumps(value) if isinstance(value, list) else value
            comparison.append(record)
        models[name] = model
    baseline = np.array([r["baseline"] for r in rows])
    stored_oof = np.array([r["baseline_stored_oof"] for r in rows])
    seed_predictions, seed_oof = {}, {}
    for seed in (42, SEED):
        config = full["selected"]["C0_baseline"]
        seed_predictions[seed] = evaluate_config(config, ids, ids, x, y, plants, cache, seed)
        pred = np.empty(90, int)
        for p in sorted(set(plants)):
            tr, te = np.flatnonzero(plants != p), np.flatnonzero(plants == p)
            pred[te] = evaluate_config(config, tr, te, x, y, plants, cache, seed)
        seed_oof[seed] = pred
    sc, mdl = cache[(tuple(ids), tuple(np.ones(5)), SEED)]
    original, _, _ = contextual_predict(mdl, sc.transform(x), x, plants, PRIMARY_FEATURES, DEFAULT_POSE_POLICY)
    assert np.array_equal(original, seed_predictions[SEED])
    baseline_audit = dict(full_matches_stored_seed_42=bool(np.array_equal(seed_predictions[42], baseline)),
                          full_matches_stored_seed_2026=bool(np.array_equal(seed_predictions[SEED], baseline)),
                          seeds_full_identical=bool(np.array_equal(seed_predictions[42], seed_predictions[SEED])),
                          seeds_oof_identical=bool(np.array_equal(seed_oof[42], seed_oof[SEED])),
                          stored_oof_matches_seed_42=bool(np.array_equal(seed_oof[42], stored_oof)),
                          stored_full_metrics=metrics(y, baseline), stored_oof_metrics=metrics(y, stored_oof),
                          seed_42_full_metrics=metrics(y, seed_predictions[42]),
                          seed_42_oof_metrics=metrics(y, seed_oof[42]),
                          seed_2026_full_predictions=seed_predictions[SEED].tolist(),
                          seed_42_full_predictions=seed_predictions[42].tolist(),
                          seed_42_oof_predictions=seed_oof[42].tolist())
    assert baseline_audit["full_matches_stored_seed_42"] and baseline_audit["full_matches_stored_seed_2026"]
    pure = [n for n in models if n.startswith(("C1_", "C2_free"))]
    joint = [n for n in models if n.startswith(("C4_", "C5_"))]
    linear = [n for n in models if n.startswith(("S2_", "S3_"))]

    def best(names):
        return max(names, key=lambda n: tuple(models[n]["nested_lopo"]["metrics"][k]
                                              for k in ("macro_f1", "balanced_accuracy", "cohen_kappa")))

    winners = dict(pure_weights=best(pure), joint=best(joint), linear=best(linear))
    prediction_rows = []
    for i, r in enumerate(rows):
        record = dict(plant_id=key(r)[0], leaf_id=key(r)[1], manual_label=int(y[i]),
                      uncertain=r["uncertain"], baseline_full=int(baseline[i]),
                      baseline_full_error=int(baseline[i] != y[i]))
        for tag, name in dict(C0="C0_baseline", **winners).items():
            record[tag+"_model"] = name
            for scope in ("full_fit", "fixed_full_parameters_lopo", "nested_lopo"):
                pred = models[name][scope]["predictions"][i]
                record[f"{tag}_{scope}"] = pred
                record[f"{tag}_{scope}_error"] = int(pred != y[i])
        prediction_rows.append(record)
    disagreements = []
    for i, r in enumerate(rows):
        if baseline[i] != y[i]:
            record = dict(plant_id=key(r)[0], leaf_id=key(r)[1], manual_label=int(y[i]),
                          baseline_prediction=int(baseline[i]), uncertain=r["uncertain"],
                          manual_note=r["manual_note"])
            record.update({k: r[k] for k in r if k not in record and k not in
                           ("manual_label", "baseline", "baseline_stored_oof")})
            disagreements.append(record)
    logreg_spec = models["S2_l2_logreg_balanced"]["full_fit"]["parameters"]["specification"]
    _, beta = linear_predict(x, y, x, logreg_spec)
    features = discriminability(rows, y)
    attribution = {}
    for scope in ("full_fit", "fixed_full_parameters_lopo", "nested_lopo"):
        f = lambda n: models[n][scope]["metrics"]["macro_f1"]
        b, w, p, both = (f(n) for n in ("C0_baseline", "C2_free_weights_default_policy",
                                       "C3b_default_weights_split_policy", "C5_joint_free_weights_and_policy"))
        attribution[scope] = dict(C0=b, weights_only=w, policy_only=p, joint=both,
                                  weight_gain=w-b, policy_gain=p-b, joint_gain=both-b,
                                  interaction=both-w-p+b)
    report = dict(seed=SEED, numpy_version=np.__version__, scipy_version=scipy.__version__,
                  input_sha256=hashes, feature_order=PRIMARY_FEATURES, n_plants=14, n_leaves=90,
                  class_counts=[6, 74, 10], class_names=["convergent", "expanded", "drooping"],
                  methods=dict(optimization_target=["macro_f1", "balanced_accuracy", "cohen_kappa"],
                    full_search="Resubstitution objective, n_init=15 search; selected model refitted n_init=50",
                    fixed_lopo="Full-selected numeric weights/hyperparameters frozen; scaler and model refitted per plant fold",
                    nested_lopo="14 outer plant folds; pooled inner 13-fold plant OOF objective; power statistics and scalers recomputed inside each inner training subset",
                    final_kmeans_n_init=50, search_kmeans_n_init=15,
                    free_search=dict(coarse_levels=LEVELS, max_coarse_sweeps=2,
                        starts="ones, training ANOVA-F, five single-feature emphases, one seeded Dirichlet; C5 also C2 solution",
                        continuous_top_k=5, continuous_steps=[.10, .03],
                        joint="Alternate exhaustive split-policy grid with weight-coordinate sweeps",
                        limitation="Bounded heuristic best found, not a certified global optimum or raw-KMeans upper bound"),
                    power_gammas=GAMMAS, C1_statistics=["F", "H"], C4_statistic="F",
                    shared_policy_grid_size=len(policy_grid(True)), split_policy_grid_size=len(policy_grid()),
                    compact_area_grid=[.25, .30, .35, .40, .45, .50], apical_span_grid=[.05, .10, .15, .20],
                    shared_distance_grid=[.30, .35, .40, .45, .50, .55, .60, 2/3, .75],
                    compact_distance_grid=[.35, .45, .55, 2/3, .80, 1.],
                    droop_distance_grid=[.25, .30, .35, .40, .45, .50, .55, .60, 2/3],
                    gate_grid=GATES, C6="One additional gate, conditionally searched after base model selection; other selected parameters held fixed inside that search context",
                    logistic_C_grid=CS, logistic_objective="mean class-balanced cross entropy + ||W||^2/(2*C*n); unpenalized intercept",
                    lda_lambda_grid=LAMBDAS, lda_ridge=1e-10,
                    zero_division=0, metric_aggregation="Pooled 90-leaf OOF, fixed label order 0,1,2; NMI arithmetic normalization",
                    p_values="Exploratory leaf-level F and Kruskal tests ignore within-plant dependence; BH separately across 11 features per test family; not plant-independent inferential evidence",
                    candidates_units="far_end_height_diff and far_end_stem_dist retain input coordinate units; not dimensionless",
                    selection_caution="Selecting a winning model family by these outer OOF scores is descriptive and needs a new independent evaluation",
                    uncertain_labels="Retained without relabeling or exclusion"),
                  baseline_audit=baseline_audit, models=models, feature_discriminability=features,
                  selected_families_by_nested_oof=winners, attribution_2x2_macro_f1=attribution,
                  logreg_standardized_coefficients=beta[:, :5].tolist(), logreg_intercepts=beta[:, 5].tolist(),
                  logistic_gradient_max_absolute_error=gradient_check(x, y),
                  selection_job_seconds={str(p): r["seconds"] for p, r in results.items()},
                  selection_evaluation_counts={str(p): r["evaluations"] for p, r in results.items()},
                  workers=args.workers)
    for p, digest in hashes.items():
        assert sha256_file(ROOT / p) == digest
    report["runtime_seconds"] = time.perf_counter()-start
    report["runtime_target_180_seconds_met"] = report["runtime_seconds"] <= 180
    validate_report(report, y)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"model_comparison.csv", comparison)
    write_csv(out/"feature_discriminability.csv", features)
    write_csv(out/"disagreements_baseline.csv", disagreements)
    write_csv(out/"best_model_predictions.csv", prediction_rows)
    (out/"summary.md").write_text(make_summary(report), encoding="utf-8")
    (out/"calibration_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    # Re-open every artifact, checking row counts and JSON serialization as delivered.
    delivered = json.loads((out/"calibration_report.json").read_text(encoding="utf-8"))
    validate_report(delivered, y)
    assert len(read_csv(out/"best_model_predictions.csv")) == 90
    assert len(read_csv(out/"feature_discriminability.csv")) == 11
    assert len(read_csv(out/"model_comparison.csv")) == len(models)*3
    assert len(read_csv(out/"disagreements_baseline.csv")) == int(np.sum(baseline != y))
    assert (out/"summary.md").read_text(encoding="utf-8").strip()
    print(f"Verified six artifacts; {len(models)} variants; {report['runtime_seconds']:.1f}s wall time", flush=True)


def make_summary(report):
    models = report["models"]
    lines = ["# 90 片人工叶姿标注：五因素权重与端点规则标定", "",
             "独立分组单位为 14 株；90 片叶的类别计数为 6 / 74 / 10。全部保留，包括不确定标记。", "",
             "比较表中的全量拟合使用同批标签搜索参数，属于拟合表现；固定参数 LOPO 仍受全量选参影响。严格 Nested LOPO 在外层训练的 13 株内进行 13 折选参，外层留出株不参与选参。", "",
             "|方案|全量 macro-F1|固定参数 LOPO|Nested LOPO|", "|---|---:|---:|---:|"]
    for name, model in models.items():
        values = [model[s]["metrics"]["macro_f1"] for s in ("full_fit", "fixed_full_parameters_lopo", "nested_lopo")]
        lines.append(f"|{name}|{values[0]:.4f}|{values[1]:.4f}|{values[2]:.4f}|")
    lines += ["", "权重顺序：茎叶角、同株相对投影面积、俯仰熵、相对高度、归一化远端高差。平方距离权重总和为 5。"]
    baseline_score = models["C0_baseline"]["nested_lopo"]["metrics"]["macro_f1"]
    pure_names = [n for n in models if n.startswith(("C1_", "C2_free"))]
    pure_score = max(models[n]["nested_lopo"]["metrics"]["macro_f1"] for n in pure_names)
    if pure_score <= baseline_score + 1e-12:
        lines += ["", "本批数据支持保留 `1:1:1:1:1` 作为当前权重：纯权重标定的严格 Nested LOPO 未超过等权基线。全量拟合选出的非等权向量可作为后续独立验证候选，尚不能据此替换现行权重。"]
    else:
        lines += ["", f"纯权重标定相对等权基线的 Nested macro-F1 提升为 {pure_score-baseline_score:+.4f}；应结合下列逐折稳定性和独立验证决定是否采用。"]
    for tag, name in report["selected_families_by_nested_oof"].items():
        model = models[name]
        params = model["full_fit"]["parameters"]
        lines += ["", f"{tag} 对照中 Nested OOF 分数最高的方案为 `{name}`。"]
        if "learned_weights" in params:
            text = ":".join(f"{v:.4f}" for v in params["learned_weights"])
            consensus = ":".join(f"{v:.4f}" for v in model["stability"]["weights"]["median"])
            lines += [f"全量最优权重为 `{text}`；14 个外层训练折的权重中位数为 `{consensus}`（后者仅为稳定性描述，未另行验证该向量）。",
                      f"全量端点参数：`{json.dumps(params.get('policy'), ensure_ascii=False)}`。"]
        a, b = model["full_fit"]["metrics"]["macro_f1"], model["nested_lopo"]["metrics"]["macro_f1"]
        lines += [f"全量拟合与严格 Nested LOPO 的 macro-F1 差为 {a-b:+.4f}（{a:.4f} → {b:.4f}）。"]
    lines += ["", "2×2 归因使用 C0、C2 自由权重、C3b 分设规则、C5 联合优化，均报告同口径 macro-F1 差值："]
    for scope, a in report["attribution_2x2_macro_f1"].items():
        lines += [f"- {scope}：仅调权重 {a['weight_gain']:+.4f}，仅调规则 {a['policy_gain']:+.4f}，联合 {a['joint_gain']:+.4f}，交互项 {a['interaction']:+.4f}。"]
    lines += ["", "增加一个低位门控自由度后，严格 Nested macro-F1 的条件变化为："]
    for suffix, base_name in (("C3b", "C3b_default_weights_split_policy"),
                              ("C4", "C4_joint_power_weights_and_policy"),
                              ("C5", "C5_joint_free_weights_and_policy")):
        before = models[base_name]["nested_lopo"]["metrics"]["macro_f1"]
        after = models["C6_basal_gate_on_"+suffix]["nested_lopo"]["metrics"]["macro_f1"]
        lines += [f"- {suffix}：{before:.4f} → {after:.4f}（{after-before:+.4f}）。"]
    base = report["baseline_audit"]
    lines += ["", f"现行基线逐叶复现：seed=42 与 seed=2026 全量预测均与原 CSV 完全一致；两种种子的 OOF 是否一致：{base['seeds_oof_identical']}。现行全量误判 {90-round(base['stored_full_metrics']['accuracy']*90)} 片，详见 disagreements_baseline.csv。",
              "", "C6 在各自基方案选定后，仅增加并搜索一个低位高度门控自由度，未重做其他阈值的联合网格。C2_raw_kmeans 为限定多起点搜索找到的最好结果，不是可证明的全局上界。自由权重搜索最多两轮离散坐标下降，前五候选再以 0.10 / 0.03 的连续步长微调；联合方案交替更新完整规则网格和权重。搜索 n_init=15，全部输出评估均重新使用原库 fit_and_anchor 的 n_init=50。",
              "", "单特征 F/Kruskal 检验按任务要求逐叶计算，叶片嵌套于植株，p 值仅作探索性排序；表中同时给出各 11 项检验的 BH 校正值。far_end_height_diff、far_end_stem_dist 保留原坐标单位，并非无量纲量。逻辑回归系数在 JSON 中按类 0/1/2 和五特征顺序提供。",
              "", "这些权重是本批样本的校准候选，不是已确认的生物学常数。按外层 OOF 选出最优模型家族仍有选择偏差；部署前需独立植株验证。小类只有 6 / 10 片，完整混淆矩阵与 14 折参数分布用于判断结论稳定性。",
              "", f"运行环境：NumPy {report['numpy_version']}，SciPy {report['scipy_version']}，seed=2026，{report['workers']} 个本机计算进程；总耗时 {report['runtime_seconds']:.1f} 秒。1–3 分钟目标{'已达到' if report['runtime_target_180_seconds_met'] else '未达到，如实记录；未缩减严格嵌套分组'}。",
              "", "复现命令：`.venv/Scripts/python.exe scripts/calibrate_pose_from_manual_labels.py`。输入 SHA256、所有逐叶预测、全量参数、外层折参数、完整指标与搜索预算均保存在 calibration_report.json。"]
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    main()
