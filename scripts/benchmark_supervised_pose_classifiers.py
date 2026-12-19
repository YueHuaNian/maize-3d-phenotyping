"""Sequential NumPy/SciPy benchmark with strictly plant-grouped nested LOPO.

Run: .venv/Scripts/python.exe scripts/benchmark_supervised_pose_classifiers.py
Use --run-dir to compare models against the same batch as the primary pipeline.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.dont_write_bytecode = True
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

from collections import Counter
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / ".vendor")]
from maize_leaf.batch import experiment_paths, recorded_path  # noqa: E402
from maize_leaf.io import read_csv, sha256_file  # noqa: E402
from maize_leaf.supervised import (  # noqa: E402
    FitCache, fit_lda, metrics, objective, probability_check,
)

SEED = 2026
CS = (.05, .1, .25, .5, 1., 2., 5., 10.)
ALPHAS = (0., .25, .5, .75, 1.)
LAMBDAS = (0., .1, .25, .5, .75, 1.)
TAUS = (0., .5, 1.)
F1 = ["stem_leaf_angle_deg", "rel_projected_area", "pitch_entropy_b12",
      "relative_height", "far_dz_norm"]
FEATURES = {"F1_five_factor": F1,
            "F2_extended_dimless": F1 + ["projection_ratio", "tip_gain", "droop_ratio"],
            "F3_compact_4f": F1[1:]}
SCOPES = ("full_fit", "fixed_lopo", "nested_lopo")
OBJECTIVE = ("macro_f1", "balanced_accuracy", "cohen_kappa", "-multiclass_log_loss")


def specs():
    result = {}
    for prefix, family in (("M1", "logreg"), ("M2", "ordinal_logit")):
        for suffix, label, alphas in (("a", "unweighted", (0.,)),
                                       ("b", "sqrt", (.5,)),
                                       ("c", "tuned_alpha", ALPHAS)):
            result[f"{prefix}{suffix}_{family}_{label}"] = [
                dict(family=family, C=c, alpha=a) for c, a in itertools.product(CS, alphas)]
    for suffix, label, taus in (("a", "empirical", (1.,)), ("b", "tempered", TAUS)):
        result[f"M3{suffix}_shrinkage_lda_{label}"] = [
            dict(family="lda", **{"lambda": lam, "tau": tau})
            for lam, tau in itertools.product(LAMBDAS, taus)]
    return result


def leaf_key(row):
    return row["plant_id"].removeprefix("plant_"), int(row["leaf_id"])


def load_data(inputs):
    manual, traits = [read_csv(p) for p in inputs]
    assert len(manual) == len(traits) == 90
    indexed = {leaf_key(r): r for r in traits}
    assert len(indexed) == len({leaf_key(r) for r in manual}) == 90
    assert set(indexed) == {leaf_key(r) for r in manual}
    rows = []
    for label in manual:
        plant, leaf = leaf_key(label)
        row = dict(indexed[(plant, leaf)])
        row["relative_height"] = row["stem_rel_height"]
        if not row.get("far_dz_norm"):
            row["far_dz_norm"] = np.clip(float(row["far_end_height_diff"]) /
                                         max(float(row["observed_length"]), 1e-6), -1., 1.)
        row.update(plant_id=plant, leaf_id=leaf, manual_label=int(label["manual_label"]),
                   uncertain=int(label["uncertain"]), manual_note=label["note"])
        rows.append(row)
    y = np.array([r["manual_label"] for r in rows], dtype=int)
    plants = np.array([r["plant_id"] for r in rows])
    assert len(np.unique(plants)) == 14
    assert np.bincount(y, minlength=3).tolist() == [6, 74, 10]
    matrices = {name: np.array([[float(r[f]) for f in fields] for r in rows])
                for name, fields in FEATURES.items()}
    assert all(np.isfinite(x).all() for x in matrices.values())
    return rows, matrices, y, plants


def sample_weights(y, alpha):
    counts = np.bincount(y, minlength=3)
    assert (counts > 0).all(), "All classes must exist in each training subset"
    weights = (len(y)/counts[y])**alpha
    return weights/weights.mean()


def softmax_loss(theta, z, y, weights, c):
    n, d = z.shape
    beta = theta.reshape(3, d+1)
    design = np.column_stack((z, np.ones(n)))
    logits = design @ beta.T
    logp = logits-logsumexp(logits, axis=1, keepdims=True)
    loss = -(weights*logp[np.arange(n), y]).mean() + np.sum(beta[:, :d]**2)/(2*c*n)
    grad = ((np.exp(logp)-np.eye(3)[y])*weights[:, None]).T @ design/n
    grad[:, :d] += beta[:, :d]/(c*n)
    return float(loss), grad.ravel()


def ordinal_log_probs(theta, z):
    # p1 = sigmoid(b)*sigmoid(-a)*(1-exp(-gap)); avoids subtracting sigmoids.
    gap = np.exp(theta[-1])
    a = theta[-2]-z @ theta[:-2]
    b = a+gap
    return np.column_stack((log_expit(a),
                            log_expit(b)+log_expit(-a)+np.log(-np.expm1(-gap)),
                            log_expit(-b)))


def ordinal_loss(theta, z, y, weights, c):
    n = len(y)
    gap = np.exp(theta[-1])
    a = theta[-2]-z @ theta[:-2]
    sa, sb = expit(a), expit(a+gap)
    # Derivatives of log p(y) with respect to eta, tau0 and delta.
    deta = np.choose(y, (sa-1, sa+sb-1, sb))
    ddelta = np.choose(y, (np.zeros(n), gap*(1-sb+1/np.expm1(gap)), -gap*sb))
    grad = np.r_[-z.T @ (weights*deta)/n + theta[:-2]/(c*n),
                 np.mean(weights*deta), -np.mean(weights*ddelta)]
    loss = -np.mean(weights*ordinal_log_probs(theta, z)[np.arange(n), y])
    loss += theta[:-2] @ theta[:-2]/(2*c*n)
    return float(loss), grad


def fit_model(z, y, spec, diagnostics):
    n, d = z.shape
    family = spec["family"]
    if family == "lda":
        return fit_lda(z, y, spec, diagnostics)
    weights = sample_weights(y, spec["alpha"])
    if family == "logreg":
        fun = softmax_loss
        initial = np.zeros(3*(d+1))
        bounds = None
    else:
        fun = ordinal_loss
        weighted_counts = np.bincount(y, weights=weights, minlength=3)
        cumulative = np.cumsum(weighted_counts)[:2]/weights.sum()
        thresholds = np.log(cumulative/(1-cumulative))
        initial = np.r_[np.zeros(d), thresholds[0], np.log(thresholds[1]-thresholds[0])]
        # Numerical bounds on log-gap keep exp/expm1 finite (not a tuned parameter).
        bounds = [(None, None)]*(d+1)+[(-20., 6.)]
    result = minimize(fun, initial, args=(z, y, weights, spec["C"]), jac=True,
                      method="L-BFGS-B", bounds=bounds,
                      options=dict(maxiter=1000, gtol=1e-8, ftol=1e-12, maxls=50))
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {spec}: {result.message}")
    assert np.isfinite(result.fun) and np.isfinite(result.x).all()
    diagnostics[family+"_fits"] += 1
    diagnostics["optimizer_iterations"] += int(result.nit)
    if family == "logreg":
        beta = result.x.reshape(3, d+1)
        model = dict(family=family, coefficients_standardized=beta[:, :d].tolist(),
                     intercepts=beta[:, d].tolist())
    else:
        t0, delta = result.x[-2:]
        t1 = t0+np.exp(delta)
        assert t0 < t1 and -20 < delta < 6, "Ordinal numerical bound reached"
        model = dict(family=family, coefficients_standardized=result.x[:-2].tolist(),
                     thresholds=[float(t0), float(t1)], delta=float(delta))
    model["optimization"] = dict(success=bool(result.success), message=str(result.message),
                                  iterations=int(result.nit), objective=float(result.fun),
                                  max_abs_gradient=float(np.max(np.abs(result.jac))))
    model["training_class_counts"] = np.bincount(y, minlength=3).tolist()
    model["sample_weight_mean"] = float(weights.mean())
    return model


def predict_model(model, z):
    if model["family"] == "ordinal_logit":
        theta = np.r_[model["coefficients_standardized"], model["thresholds"][0], model["delta"]]
        logp = ordinal_log_probs(theta, z)
    else:
        logits = z @ np.array(model["coefficients_standardized"]).T + model["intercepts"]
        logp = logits-logsumexp(logits, axis=1, keepdims=True)
    p = np.exp(logp-logsumexp(logp, axis=1, keepdims=True))
    probability_check(p)
    return p


def consensus(folds):
    specs_ = [f["selected_hyperparameters"] for f in folds]
    joint = Counter(json.dumps(s, sort_keys=True) for s in specs_)
    marginal = {k: dict(Counter(str(s[k]) for s in specs_)) for k in specs_[0] if k != "family"}
    counts = [dict(hyperparameters=json.loads(k), count=v, fraction=v/14)
              for k, v in joint.most_common()]
    return dict(joint_distribution=counts, joint_modes=[r for r in counts if r["count"] == counts[0]["count"]],
                marginal_counts=marginal, folds=14)


def gradient_checks():
    rng = np.random.default_rng(SEED)
    z, y = rng.normal(size=(12, 4)), np.tile(np.arange(3), 4)
    weights = sample_weights(y, .5)
    errors = {}
    for name, fun, size in (("softmax", softmax_loss, 15), ("ordinal", ordinal_loss, 6)):
        theta = rng.normal(0, .2, size=size)
        value, analytic = fun(theta, z, y, weights, .5)
        finite_diff = np.empty(size)
        for j in range(size):
            plus, minus = theta.copy(), theta.copy()
            plus[j] += 1e-6
            minus[j] -= 1e-6
            finite_diff[j] = (fun(plus, z, y, weights, .5)[0]-fun(minus, z, y, weights, .5)[0])/2e-6
        error = float(np.max(np.abs(analytic-finite_diff)))
        assert error < 1e-7 and np.isfinite(value)
        errors[name+"_max_abs_error"] = error
    return errors


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def winner_parameters(cache, ids, spec, fields):
    p, model = cache.get(ids, spec)
    scaler, _ = cache.scaled[tuple(ids)]
    result = dict(model, features=fields, hyperparameters=spec,
                  scaler=dict(median=scaler.median_.tolist(), scale=scaler.scale_.tolist(),
                              multiplier=scaler.multiplier_.tolist()))
    coef = np.asarray(model["coefficients_standardized"])
    raw_coef = coef/scaler.scale_
    result["coefficients_original_units"] = raw_coef.tolist()
    if model["family"] == "ordinal_logit":
        result["thresholds_original_units"] = (np.array(model["thresholds"])+raw_coef @ scaler.median_).tolist()
    else:
        result["intercepts_original_units"] = (np.array(model["intercepts"])-raw_coef @ scaler.median_).tolist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="批次目录，实验结果保存在 manual_calibration 下")
    parser.add_argument("--manual-labels", type=Path, help="90 片叶的人工标签表")
    parser.add_argument("--output", type=Path, help="另存实验结果，不改变批次输入")
    args = parser.parse_args()
    started = time.perf_counter()
    np.random.seed(SEED)
    inputs, out = experiment_paths(ROOT, args.run_dir, args.manual_labels, baseline=False)
    out = args.output or out
    hashes = {recorded_path(p, ROOT): sha256_file(p) for p in inputs}
    rows, matrices, y, plants = load_data(inputs)
    all_ids = np.arange(len(y))
    checks = gradient_checks()
    results, caches = {}, {}
    outer_folds = []
    for plant in sorted(set(plants)):
        train, test = all_ids[plants != plant], all_ids[plants == plant]
        assert len(set(plants[train])) == 13 and not set(plants[train]) & set(plants[test])
        outer_folds.append((plant, train, test))
    for feature_name, x in matrices.items():
        cache = caches[feature_name] = FitCache(x, y, plants, fit_model, predict_model)
        for model_name, candidates in specs().items():
            name = feature_name+"__"+model_name
            full_spec, full_score = cache.select(all_ids, candidates, False)
            full_p = cache.get(all_ids, full_spec)[0]
            fixed_p, nested_p = np.empty((90, 3)), np.empty((90, 3))
            fold_records = []
            for plant, train, test in outer_folds:
                fixed_p[test] = cache.get(train, full_spec)[0][test]
                selected, score = cache.select(train, candidates, True)
                nested_p[test] = cache.get(train, selected)[0][test]
                inner_folds = []
                for inner_plant in sorted(set(plants[train])):
                    inner_train = train[plants[train] != inner_plant]
                    inner_test = train[plants[train] == inner_plant]
                    assert len(set(plants[inner_train])) == 12
                    inner_folds.append(dict(held_out_plant=inner_plant,
                                            train_indices=inner_train.tolist(),
                                            test_indices=inner_test.tolist()))
                fold_records.append(dict(held_out_plant=plant, train_indices=train.tolist(),
                                         test_indices=test.tolist(), inner_folds=inner_folds,
                                         selected_hyperparameters=selected,
                                         inner_selection_objective=list(score)))
            result = dict(feature_set=feature_name, features=FEATURES[feature_name], model=model_name,
                          candidate_grid=candidates, full_selected_hyperparameters=full_spec,
                          full_selection_objective=list(full_score), outer_folds=fold_records,
                          hyperparameter_consensus=consensus(fold_records))
            for scope, p in zip(SCOPES, (full_p, fixed_p, nested_p)):
                m = metrics(y, p)
                assert np.sum(m["confusion_matrix"], axis=1).tolist() == [6, 74, 10]
                result[scope] = dict(metrics=m, predictions=p.argmax(axis=1).tolist(), probabilities=p.tolist())
            results[name] = result
            print(f"{name}: full={result['full_fit']['metrics']['macro_f1']:.4f} "
                  f"fixed={result['fixed_lopo']['metrics']['macro_f1']:.4f} "
                  f"nested={result['nested_lopo']['metrics']['macro_f1']:.4f}", flush=True)
    ranking = sorted(results, key=lambda n: objective(results[n]["nested_lopo"]["metrics"]), reverse=True)
    full_ranking = sorted(results, key=lambda n: objective(results[n]["full_fit"]["metrics"]), reverse=True)
    winner = ranking[0]
    best_objective = objective(results[winner]["nested_lopo"]["metrics"])
    tied_winners = [n for n in ranking if objective(results[n]["nested_lopo"]["metrics"]) == best_objective]
    runner = next(n for n in ranking if n not in tied_winners)
    w = results[winner]
    parameters = winner_parameters(caches[w["feature_set"]], all_ids,
                                   w["full_selected_hyperparameters"], w["features"])
    # Round-trip prediction from the exported full model.
    exported_z = (matrices[w["feature_set"]]-parameters["scaler"]["median"])/parameters["scaler"]["scale"]
    assert np.allclose(predict_model(parameters, exported_z), w["full_fit"]["probabilities"], atol=1e-12)
    references = dict(C6_on_C4=dict(full_fit=.8156, fixed_lopo=.8156, nested_lopo=.7199),
                      C0=dict(full_fit=.6705, fixed_lopo=.7005))
    report = dict(seed=SEED, environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                           execution="single process, sequential, BLAS threads=1"),
                  inputs_sha256=hashes,
                  data=dict(n_leaves=90, n_plants=14, class_counts=[6, 74, 10],
                            class_names=["convergent", "expanded", "drooping"],
                            row_keys=[dict(plant_id=r["plant_id"], leaf_id=r["leaf_id"],
                                           manual_label=r["manual_label"]) for r in rows]),
                  protocol=dict(selection_objective=list(OBJECTIVE),
                                full_fit="Hyperparameters selected by full-data resubstitution objective, then full fit",
                                fixed_lopo="Freeze full-selected hyperparameters; refit scaler and model on 13 plants",
                                nested_lopo="14 outer plant folds, pooled 13-fold inner plant OOF objective; inner fits use 12 plants",
                                ranking="Nested objective; exact ties retain declared feature/model order; full-fit ranked separately",
                                hyperparameter_ties="First in declared grid order",
                                sample_weights="(N/n_class)^alpha normalized to training sample mean 1; average weighted NLL",
                                penalty="||coefficients||^2/(2*C*n_train); intercepts/thresholds unpenalized",
                                ordinal_log_gap_numerical_bounds=[-20., 6.],
                                lda_covariance="Within-class pooled covariance divided by n_train-3; diagonal shrinkage; ridge=1e-10",
                                probability_metrics="Log loss clips to [1e-12,1-1e-12] then renormalizes; Brier is unscaled sum over classes",
                                features="relative_height aliases stem_rel_height; existing far_dz_norm used; fallback clip(far_end_height_diff/max(observed_length,1e-6),-1,1)",
                                uncertain_labels="All 90 leaves retained, including uncertain manual labels"),
                  models=results, nested_ranking=ranking, full_fit_ranking=full_ranking,
                  winner=winner, tied_nested_winners=tied_winners,
                  runner_up=runner, runner_up_definition="Best strictly lower nested objective, excluding tied winners",
                  winner_full_parameters=parameters,
                  historical_reference_macro_f1=references,
                  historical_reference_source="TASK_BRIEF_SUPERVISED.md; rounded four-decimal prior results, not rerun",
                  verification=dict(gradient_checks=checks, all_72_confusion_row_sums=[6, 74, 10],
                                    all_probabilities_valid=True, winner_parameter_roundtrip=True),
                  computation={f: dict(c.diagnostics, unique_training_subsets=len(c.scaled),
                                       unique_fits=len(c.fits)) for f, c in caches.items()})
    comparison = []
    for rank, name in enumerate(ranking, 1):
        r = results[name]
        for scope in SCOPES:
            m = r[scope]["metrics"]
            record = dict(nested_rank=rank, feature_set=r["feature_set"], model=r["model"], scope=scope)
            record.update({k: json.dumps(v) if isinstance(v, list) else v for k, v in m.items()})
            record["full_selected_hyperparameters"] = json.dumps(r["full_selected_hyperparameters"], sort_keys=True)
            record["nested_hyperparameter_consensus"] = json.dumps(r["hyperparameter_consensus"], sort_keys=True)
            comparison.append(record)
    prediction_rows = []
    for i, row in enumerate(rows):
        record = {k: row[k] for k in ("plant_id", "leaf_id", "manual_label", "uncertain", "manual_note")}
        record.update(winner_model=winner, runner_up_model=runner)
        for prefix, name in (("winner", winner), ("runner_up", runner)):
            for scope in SCOPES:
                result = results[name][scope]
                pred = result["predictions"][i]
                record[f"{prefix}_{scope}_pred"] = pred
                record[f"{prefix}_{scope}_misclassified"] = int(pred != y[i])
                for c in range(3):
                    record[f"{prefix}_{scope}_prob_{c}"] = result["probabilities"][i][c]
        prediction_rows.append(record)
    lines = ["# 有监督三分类叶姿模型比较", "",
             "14 株、90 片叶（紧缩/舒展/下垂 = 6/74/10），seed=2026，单进程顺序运行。",
             "所有 LOPO 按株留出；缩放、类别权重和模型拟合均只使用所在折的训练数据。", "",
             f"严格 Nested LOPO 最优：`{winner}`；次优（排除并列冠军）：`{runner}`。",
             "并列冠军："+"、".join(f"`{n}`" for n in tied_winners)+"；完全同分时按预先声明顺序选择代表。",
             f"全量拟合最优：`{full_ranking[0]}`。",
             "选型以 Nested LOPO 的 macro-F1、balanced accuracy、Cohen kappa、负 log loss 依次比较；全量表现另列。",
             "全量选参采用全量拟合分数；固定参数 LOPO 冻结该组参数，因此仍受全量选参影响。", "",
             "|方案|全量 macro-F1|固定 LOPO|Nested LOPO|", "|---|---:|---:|---:|"]
    for name in ranking:
        r = results[name]
        values = [r[s]["metrics"]["macro_f1"] for s in SCOPES]
        lines.append(f"|{name}|"+"|".join(f"{v:.4f}" for v in values)+"|")
    lines += ["|上轮 C6_on_C4|0.8156|0.8156|0.7199|", "|现行 C0|0.6705|0.7005|未提供于本任务基准|", "",
              "历史值来自任务说明，保留原四位小数口径，本实验未重跑历史模型。"]
    for ref, values in references.items():
        diffs = "；".join(f"{s} {w[s]['metrics']['macro_f1']-v:+.4f}" for s, v in values.items())
        lines.append(f"冠军相对 {ref} 的 macro-F1 差：{diffs}。")
    wm = w["nested_lopo"]["metrics"]
    lines += ["", f"冠军 Nested LOPO：accuracy={wm['accuracy']:.4f}，balanced accuracy={wm['balanced_accuracy']:.4f}，"
              f"macro-F1={wm['macro_f1']:.4f}，log loss={wm['multiclass_log_loss']:.4f}，Brier={wm['multiclass_brier_score']:.4f}。",
              f"混淆矩阵（行=人工标签，列=预测，顺序 0/1/2）：`{wm['confusion_matrix']}`。",
              f"全量超参数：`{json.dumps(w['full_selected_hyperparameters'], sort_keys=True)}`。",
              "14 折超参数分布：`"+json.dumps(w["hyperparameter_consensus"]["joint_distribution"], ensure_ascii=False)+"`。", "",
              "冠军 Nested LOPO 错分叶片如下，概率依次为 0/1/2：", "",
              "|plant_id|leaf_id|manual_label|pred|probs|", "|---|---:|---:|---:|---|"]
    wrong = 0
    for i, row in enumerate(rows):
        pred = w["nested_lopo"]["predictions"][i]
        if pred != y[i]:
            wrong += 1
            probs = ", ".join(f"{p:.6f}" for p in w["nested_lopo"]["probabilities"][i])
            lines.append(f"|{row['plant_id']}|{row['leaf_id']}|{y[i]}|{pred}|{probs}|")
    lines += ["", f"共错分 {wrong}/90 片。",
              "结论适用于本批人工标签。外层 OOF 用于比较 24 组方案，最终冠军仍需独立植株验证；小类仅 6/10 片。",
              "完整指标、72 组预测与概率、训练/验证索引、逐折参数和冠军全量系数见 benchmark_report.json。", "",
              "用同一批次和标签运行 `scripts/benchmark_supervised_pose_classifiers.py` 可复现。"]
    for path, digest in hashes.items():
        assert sha256_file(ROOT / path) == digest
    report["runtime_seconds"] = time.perf_counter()-started
    out.mkdir(parents=True, exist_ok=True)
    (out/"benchmark_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2,
                                                      allow_nan=False, default=serializable)+"\n", encoding="utf-8")
    write_csv(out/"model_comparison.csv", comparison)
    write_csv(out/"winner_predictions.csv", prediction_rows)
    (out/"summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    # Verify actual serialized artifacts, not just in-memory objects.
    saved = json.loads((out/"benchmark_report.json").read_text(encoding="utf-8"))
    assert len(saved["models"]) == 24 and len(read_csv(out/"model_comparison.csv")) == 72
    assert len(read_csv(out/"winner_predictions.csv")) == 90
    for r in saved["models"].values():
        assert len(r["outer_folds"]) == 14 and all(len(f["inner_folds"]) == 13 for f in r["outer_folds"])
        for scope in SCOPES:
            p = np.asarray(r[scope]["probabilities"])
            probability_check(p)
            assert p.shape == (90, 3) and np.array_equal(p.argmax(axis=1), r[scope]["predictions"])
            assert metrics(y, p) == r[scope]["metrics"]
    print(f"Verified 24 models / 72 evaluations / 90 leaves; winner={winner}; "
          f"elapsed={report['runtime_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
