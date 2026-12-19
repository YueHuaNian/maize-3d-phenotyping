"""复用阶段 3 的判类参数，在同一批测量扰动上比较不同判类方式。"""
import numpy as np

from .batch import check_digest
from .classification import CLASS_NAMES, feature_matrix, predict_prototypes
from .io import sha256_file
from .supervised import FitCache, LDA_FEATURES, apply_lda, load_labels


def _refit_lda(x, plants, models, labels):
    """按原外层留出折重拟合。每折的收缩系数由原训练数据确定。"""
    cache = FitCache(x, labels, plants)
    predicted = np.empty(len(plants), dtype=int)
    for plant in sorted(set(plants)):
        test = plants == plant
        spec = models["folds"][plant]
        p, _ = cache.get(np.flatnonzero(~test), {"lambda": spec["lambda"], "tau": 1.})
        predicted[test] = p[test].argmax(axis=1)
    return predicted


def reclassifiers(report, rows, manual_labels=None):
    """旧独立 CSV 无法恢复预测规则时，只运行固定标签对照。"""
    if not report:
        if manual_labels:
            raise ValueError("Refitting requires the original training report")
        return {}
    plants = np.array([str(r["plant_id"]).removeprefix("plant_") for r in rows])
    method = report.get("pose_method", "kmeans")
    models = report.get("lda")
    predictors = {}
    if method == "lda" and models:
        def predict(sample):
            return apply_lda(feature_matrix(sample, LDA_FEATURES), plants, models).argmax(axis=1)
        predictors["reclassify"] = predict
        if manual_labels:
            check_digest(models["labels_sha256"], sha256_file(manual_labels), "manual labels")
            if report.get("model_report_sha256") or set(plants) != set(models["folds"]):
                raise ValueError("LDA refitting requires the original labeled training batch")
            y = load_labels(rows, manual_labels)
            predictors["refit"] = lambda sample: _refit_lda(
                feature_matrix(sample, LDA_FEATURES), plants, models, y)
    elif method == "kmeans" and report.get("primary_model", {}).get("decision_policy"):
        spec = report["primary_model"]

        def predict(sample, seed=None):
            return predict_prototypes(feature_matrix(sample), plants, spec, refit_seed=seed)[0]
        predictors["reclassify"] = predict
        if not report.get("model_report_sha256"):
            predictors["refit"] = lambda sample: predict(sample, report["seed"])
    if predictors:
        expected = [CLASS_NAMES.index(r["pose_class"]) for r in rows]
        if not np.array_equal(predictors["reclassify"](rows), expected):
            raise ValueError("Saved classifier does not reproduce the input labels")
    return predictors


class RankTrials:
    """按输入顺序累计排名和逐叶换类次数，避免保存每次试验的完整表格。"""

    def __init__(self, plants, leaves):
        self.plants = [p["plant_id"] for p in plants]
        self.leaves = [(r["plant_id"], r["leaf_id"]) for r in leaves]
        self.baseline = np.array([p["rank"] for p in plants])
        self.ranks, self.rhos, self.counts = [], [], []
        self.switches = np.zeros(len(leaves), dtype=int)

    def add(self, ranks, rho, changed=None):
        self.ranks.append(ranks)
        self.rhos.append(rho)
        self.counts.append(int(np.count_nonzero(changed)) if changed is not None else 0)
        if changed is not None:
            self.switches += changed

    def summary(self):
        ranks = np.array(self.ranks)
        intervals = np.quantile(ranks, [.025, .975], axis=0, method="nearest")
        stats = {}
        for i, pid in enumerate(self.plants):
            stats[pid] = {
                "rank_p025": int(intervals[0, i]), "rank_p975": int(intervals[1, i]),
                "top1_frequency": float(np.mean(ranks[:, i] == 1)),
                "top3_frequency": float(np.mean(ranks[:, i] <= 3)),
            }
        return {
            "spearman_i_median": float(np.median(self.rhos)),
            "winner_retention": stats[self.plants[int(np.argmin(self.baseline))]]["top1_frequency"],
            "top3_set_retention": float(np.mean(np.all((ranks <= 3) == (self.baseline <= 3), axis=1))),
            "switched_leaves_median": float(np.median(self.counts)),
            "plants": stats,
            "leaf_switch_rates": [
                {"plant_id": pid, "leaf_id": lid, "rate": int(count) / len(ranks)}
                for (pid, lid), count in zip(self.leaves, self.switches)
            ],
        }
