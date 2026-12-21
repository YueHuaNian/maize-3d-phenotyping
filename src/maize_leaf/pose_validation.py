"""评分前核对已保存模型与逐叶分类结果。"""
import numpy as np

from .classification import CLASS_NAMES, feature_matrix, predict_prototypes
from .supervised import LDA_FEATURES, apply_lda


def verify_predictions(report, rows):
    """旧版独立表没有模型参数时，沿用输入表的行键和类别检查。"""
    if not report:
        return
    plants = np.array([str(r["plant_id"]).removeprefix("plant_") for r in rows])
    method = report.get("pose_method", "kmeans")
    models = report.get("lda")
    if method == "lda" and models:
        predicted = apply_lda(feature_matrix(rows, LDA_FEATURES), plants, models).argmax(axis=1)
    elif method == "kmeans" and report.get("primary_model", {}).get("decision_policy"):
        predicted = predict_prototypes(feature_matrix(rows), plants, report["primary_model"])[0]
    else:
        return
    expected = [CLASS_NAMES.index(r["pose_class"]) for r in rows]
    if not np.array_equal(predicted, expected):
        raise ValueError("Saved classifier does not reproduce the input labels")
