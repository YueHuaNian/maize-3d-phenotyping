"""按植株分组选择监督分类参数，四因素收缩 LDA 与研究基准共用计算。"""
from collections import Counter
import json

import numpy as np
from scipy.special import softmax

from .classification import (
    CLASS_NAMES, PRIMARY_FEATURES, RobustScaler, adjusted_rand_index, feature_matrix, normalized_mutual_info,
)
from .io import read_csv, sha256_file

LDA_FEATURES = PRIMARY_FEATURES[1:]
LDA_GRID = [dict(family="lda", **{"lambda": strength, "tau": 1.})
            for strength in (0., .1, .25, .5, .75, 1.)]


def probability_check(p):
    p = np.asarray(p)
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or (p < 0).any() or (p > 1).any()
            or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError("Expected three finite probabilities summing to one per leaf")


def metrics(y, p):
    probability_check(p)
    pred = p.argmax(axis=1)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (y, pred), 1)
    actual, guessed, tp = cm.sum(axis=1), cm.sum(axis=0), np.diag(cm)
    precision = np.divide(tp, guessed, out=np.zeros(3), where=guessed > 0)
    recall = np.divide(tp, actual, out=np.zeros(3), where=actual > 0)
    f1 = np.divide(2*tp, actual+guessed, out=np.zeros(3), where=actual+guessed > 0)
    n = len(y)
    accuracy = tp.sum()/n
    chance = actual @ guessed / n**2
    distance = (np.arange(3)[:, None] - np.arange(3)[None, :])**2
    qden = np.sum(distance * np.outer(actual, guessed)/n)
    clipped = np.clip(p, 1e-12, 1-1e-12)
    clipped /= clipped.sum(axis=1, keepdims=True)
    return dict(accuracy=float(accuracy), balanced_accuracy=float(recall.mean()),
                macro_f1=float(f1.mean()), weighted_f1=float(f1 @ actual/n),
                per_class_precision=precision.tolist(), per_class_recall=recall.tolist(),
                per_class_f1=f1.tolist(), cohen_kappa=float((accuracy-chance)/(1-chance))
                if chance < 1 else 1.,
                quadratic_weighted_kappa=float(1-np.sum(distance*cm)/qden) if qden else 1.,
                ari=adjusted_rand_index(y, pred), nmi=normalized_mutual_info(y, pred),
                confusion_matrix=cm.tolist(),
                multiclass_log_loss=float(-np.log(clipped[np.arange(n), y]).mean()),
                multiclass_brier_score=float(np.mean(np.sum((p-np.eye(3)[y])**2, axis=1))))


def objective(m):
    return m["macro_f1"], m["balanced_accuracy"], m["cohen_kappa"], -m["multiclass_log_loss"]


def paired_holdout(records, labels):
    """逐叶对照两套整株留出预测，单列两法均与人工标注不符的叶号。"""
    counts = {"both_match": 0, "kmeans_only": 0, "lda_only": 0}
    unmatched = []
    for row, label in zip(records, labels, strict=True):
        kmeans, lda = row["cluster_kmeans_lopo_oof"], row["cluster_lda"]
        if row["lda_prediction"] != "held_out" or kmeans not in CLASS_NAMES or lda not in CLASS_NAMES:
            raise ValueError("Paired comparison requires held-out predictions from both classifiers")
        target = CLASS_NAMES[label]
        if kmeans == target:
            counts["both_match" if lda == target else "kmeans_only"] += 1
        elif lda == target:
            counts["lda_only"] += 1
        else:
            unmatched.append({"plant_id": row["plant_id"], "leaf_id": int(row["leaf_id"])})
    return {**counts, "neither_match": len(unmatched), "unmatched_leaves": unmatched}


def fit_lda(z, y, spec, diagnostics):
    n, d = z.shape
    if n <= 3 or len(np.unique(y)) != 3:
        raise ValueError("LDA training needs observations from all three classes after plant holdout")
    means = np.array([z[y == c].mean(axis=0) for c in range(3)])
    residual = z-means[y]
    pooled = residual.T @ residual/(n-3)
    lam = spec["lambda"]
    covariance = (1-lam)*pooled+lam*np.diag(np.diag(pooled))
    # Fixed numerical ridge only, never selected with labels.
    regularized = covariance + np.eye(d)*1e-10
    inverse = np.linalg.pinv(regularized)
    counts = np.bincount(y, minlength=3)
    priors = counts.astype(float)**spec["tau"]
    priors /= priors.sum()
    coef = means @ inverse
    intercept = -.5*np.sum(coef*means, axis=1)+np.log(priors)
    diagnostics["lda_fits"] += 1
    return dict(family="lda", coefficients_standardized=coef.tolist(),
                intercepts=intercept.tolist(), class_means_standardized=means.tolist(),
                pooled_covariance=pooled.tolist(), shrunk_covariance=covariance.tolist(),
                inverse_regularized_covariance=inverse.tolist(), numerical_ridge=1e-10,
                class_priors=priors.tolist())


def predict_lda(model, z):
    return softmax(z @ np.asarray(model["coefficients_standardized"]).T + model["intercepts"], axis=1)


class FitCache:
    """Reuse identical training subsets; predictions never affect fitting.

    A pair-excluded fit can serve both directions of an inner LOPO pair.
    Predictions for unused rows are discarded before candidate evaluation.
    """

    def __init__(self, x, y, plants, fit=fit_lda, predict=predict_lda):
        self.fit, self.predict = fit, predict
        self.x, self.y, self.plants = x, y, plants
        self.scaled, self.fits = {}, {}
        self.diagnostics = Counter()

    def get(self, ids, spec):
        ids = tuple(sorted(int(i) for i in ids))
        key = (ids, json.dumps(spec, sort_keys=True))
        if ids not in self.scaled:
            scaler = RobustScaler().fit(self.x[list(ids)])
            self.scaled[ids] = scaler, scaler.transform(self.x)
        if key not in self.fits:
            scaler, z = self.scaled[ids]
            model = self.fit(z[list(ids)], self.y[list(ids)], spec, self.diagnostics)
            self.fits[key] = self.predict(model, z), model
        return self.fits[key]

    def select(self, ids, candidates, cross_validate):
        ids = np.asarray(ids, dtype=int)
        if cross_validate:
            folds = [(ids[self.plants[ids] != p], ids[self.plants[ids] == p])
                     for p in sorted(set(self.plants[ids]))]
        else:
            folds = [(ids, ids)]
        scores = []
        for spec in candidates:
            p = np.empty((len(self.y), 3))
            for train, test in folds:
                if cross_validate:
                    assert not set(self.plants[train]) & set(self.plants[test])
                p[test] = self.get(train, spec)[0][test]
            scores.append(objective(metrics(self.y[ids], p[ids])))
        # max chooses the first candidate on exact ties: declared grid order.
        winner = max(range(len(candidates)), key=lambda i: scores[i])
        return candidates[winner], scores[winner]


def _key(row):
    return row["plant_id"].removeprefix("plant_"), int(row["leaf_id"])


def load_labels(rows, path):
    """逐叶对齐人工标签。相同叶号的不同植株不能互相替代。"""
    indexed = {}
    for record in read_csv(path):
        key = _key(record)
        if key in indexed:
            raise ValueError(f"Duplicate manual label for {key}")
        label = (record.get("manual_label") or "").strip()
        if label not in ("0", "1", "2"):
            raise ValueError(f"Expected manual_label 0/1/2 for {key}")
        indexed[key] = int(label)
    keys = [_key(row) for row in rows]
    if len(set(keys)) != len(keys) or set(indexed) != set(keys):
        raise ValueError("Manual labels and traits must cover exactly the same unique plant/leaf keys")
    return np.array([indexed[k] for k in keys], dtype=int)


def train_lda(rows, labels, label_path):
    """外层整株留出用于预测，内层整株留出选择收缩系数。另存全量模型供新植株使用。"""
    x = feature_matrix(rows, LDA_FEATURES)
    plants = np.array([_key(row)[0] for row in rows])
    if not np.isfinite(x).all() or any(len(set(plants[labels == c])) < 3 for c in range(3)):
        raise ValueError("Nested LOPO needs finite features and at least three plants per class")
    cache = FitCache(x, labels, plants)

    def fit(ids):
        spec, _ = cache.select(ids, LDA_GRID, True)
        _, model = cache.get(ids, spec)
        scaler, _ = cache.scaled[tuple(ids)]
        return {"lambda": spec["lambda"], "scaler_median": scaler.median_.tolist(),
                "scaler_iqr": scaler.scale_.tolist(),
                "coefficients_standardized": model["coefficients_standardized"],
                "intercepts": model["intercepts"]}

    folds = {p: fit(np.flatnonzero(plants != p)) for p in sorted(set(plants))}
    models = {"features": LDA_FEATURES, "class_names": list(CLASS_NAMES),
              "labels_sha256": sha256_file(label_path), "n_training_leaves": len(rows),
              "lambda_grid": [s["lambda"] for s in LDA_GRID],
              "full": fit(np.arange(len(rows))), "folds": folds}
    models["oof_metrics"] = metrics(labels, apply_lda(x, plants, models))
    return models


def apply_lda(x, plants, models, *, full=False):
    """已标注的植株只用对应留出折，新植株用全量模型。全量回代仅供比较。"""
    x = np.asarray(x, dtype=float)
    if (models.get("features") != LDA_FEATURES or models.get("class_names") != list(CLASS_NAMES)
            or x.shape != (len(plants), len(LDA_FEATURES)) or not np.isfinite(x).all()):
        raise ValueError("Incompatible LDA features or classes")
    folds = {} if full else models["folds"]
    groups = {}
    for i, plant in enumerate(plants):
        name = str(plant).removeprefix("plant_")
        groups.setdefault(name if name in folds else None, []).append(i)
    p = np.empty((len(x), 3))
    for plant, ids in groups.items():
        model = folds.get(plant, models["full"])
        scaler = RobustScaler.from_parameters(model["scaler_median"], model["scaler_iqr"], np.ones(x.shape[1]))
        if (np.shape(model["coefficients_standardized"]) != (3, x.shape[1])
                or np.shape(model["intercepts"]) != (3,)):
            raise ValueError("Invalid LDA coefficients")
        z = scaler.transform(x[ids])
        p[ids] = predict_lda(model, z)
    probability_check(p)
    return p
