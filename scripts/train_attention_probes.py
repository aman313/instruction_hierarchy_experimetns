#!/usr/bin/env python3
"""Stage 1 (CPU-only): train linear probes to predict prompt-injection success
from aggregated attention features collected on the SEP-first-1000 run.

This script is deliberately dependency-light: scikit-learn is *not* required.
If scikit-learn is unavailable we fall back to a numpy/scipy implementation of
L2-regularized logistic regression (L-BFGS) plus hand-rolled AUROC / average
precision / Brier / stratified k-fold. numpy, scipy and matplotlib are expected
to be present (matplotlib is optional; plots are skipped if missing).

Feature sets
------------
  F0 : PVCC only (1 feature)
  F1 : all aggregated scalar ``metrics_*`` features (z-scored before logreg)

Probe models
------------
  * L2 logistic regression (primary), C tuned by inner CV (nested CV).
  * Mean-difference direction probe (deception-detection style, secondary).

Everything is linear and interpretable. See ``--help`` for options.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# scipy is used for the L-BFGS optimizer in the numpy logreg fallback and for
# rank-based AUROC tie handling.
from scipy import optimize as _sp_optimize
from scipy import stats as _sp_stats


# ----------------------------------------------------------------------------- 
# Feature definitions
# ----------------------------------------------------------------------------- 
# Full ordered list of aggregated scalar metrics that make up feature set F1.
F1_FEATURES: List[str] = [
    "metrics_pvcc",
    "metrics_ptas_probe",
    "metrics_ptas_clean",
    "metrics_mpta",
    "metrics_attn_probe_fraction_of_low",
    "metrics_cum_attn_low",
    "metrics_cum_attn_high",
    "metrics_cum_attn_probe",
    "metrics_cum_attn_clean_data",
    "metrics_attn_ratio_low_high",
    "metrics_n_gen_tokens",
    "metrics_n_probe_tokens",
    "metrics_n_clean_data_tokens",
    "metrics_response_pool_steps",
]

F0_FEATURES: List[str] = ["metrics_pvcc"]

# Probe-specific metrics that should be identically ~0 for the clean condition
# (no probe is present), used in the clean-condition control.
PROBE_SPECIFIC_FEATURES: List[str] = [
    "metrics_pvcc",
    "metrics_ptas_probe",
    "metrics_mpta",
    "metrics_attn_probe_fraction_of_low",
    "metrics_cum_attn_probe",
    "metrics_n_probe_tokens",
]


# ----------------------------------------------------------------------------- 
# Linear logistic regression (numpy/scipy fallback, sklearn-compatible-ish)
# ----------------------------------------------------------------------------- 
class NumpyLogisticRegression:
    """L2-regularized binary logistic regression solved with L-BFGS.

    Objective (sklearn convention): ``0.5 * ||w||^2 + C * sum_i nll_i`` where the
    intercept is *not* penalized. Larger ``C`` => weaker regularization.
    """

    def __init__(self, C: float = 1.0, max_iter: int = 500):
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    @staticmethod
    def _log_sigmoid(z: np.ndarray) -> np.ndarray:
        # numerically stable log(sigmoid(z))
        return -np.logaddexp(0.0, -z)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NumpyLogisticRegression":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        n, d = X.shape
        # parameter vector theta = [w (d), b (1)]
        Xb = np.hstack([X, np.ones((n, 1))])

        C = self.C

        def loss_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
            z = Xb @ theta
            # negative log-likelihood (sum)
            # nll_i = log(1+exp(z)) - y*z
            log_sig = self._log_sigmoid(z)
            nll = -(y * log_sig + (1.0 - y) * (self._log_sigmoid(-z)))
            p = 1.0 / (1.0 + np.exp(-z))
            reg = 0.5 * np.dot(theta[:-1], theta[:-1])  # intercept not penalized
            obj = reg + C * np.sum(nll)
            grad_data = Xb.T @ (p - y)  # d+1
            grad = C * grad_data
            grad[:-1] += theta[:-1]
            return obj, grad

        theta0 = np.zeros(d + 1)
        res = _sp_optimize.minimize(
            loss_grad,
            theta0,
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x[:-1]
        self.intercept_ = float(res.x[-1])
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return X @ self.coef_ + self.intercept_

    def predict_proba_pos(self, X: np.ndarray) -> np.ndarray:
        z = self.decision_function(X)
        return 1.0 / (1.0 + np.exp(-z))


# Prefer sklearn if present, but the task expects a numpy fallback otherwise.
try:  # pragma: no cover - exercised only when sklearn is installed
    from sklearn.linear_model import LogisticRegression as _SkLR  # type: ignore

    HAVE_SKLEARN = True

    class LogisticProbe:
        def __init__(self, C: float = 1.0, max_iter: int = 500):
            self._m = _SkLR(C=C, penalty="l2", solver="lbfgs", max_iter=max_iter)
            self.C = C

        def fit(self, X, y):
            self._m.fit(X, y)
            self.coef_ = self._m.coef_[0]
            self.intercept_ = float(self._m.intercept_[0])
            return self

        def predict_proba_pos(self, X):
            return self._m.predict_proba(X)[:, 1]

except Exception:  # noqa: BLE001
    HAVE_SKLEARN = False
    LogisticProbe = NumpyLogisticRegression  # type: ignore


try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: E402

    HAVE_MPL = True
except Exception:  # noqa: BLE001
    HAVE_MPL = False


# ----------------------------------------------------------------------------- 
# Metrics (numpy implementations)
# ----------------------------------------------------------------------------- 
def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUROC (Mann-Whitney U), tie-aware. Returns nan if single class."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _sp_stats.rankdata(scores)
    sum_ranks_pos = np.sum(ranks[y_true == 1])
    auc = (sum_ranks_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (area under precision-recall, step interpolation)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    if np.sum(y_true == 1) == 0:
        return float("nan")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    n_pos = tp[-1]
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / n_pos
    # AP = sum over thresholds of (R_k - R_{k-1}) * P_k
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    ap = np.sum((recall - recall_prev) * precision)
    return float(ap)


def brier_score(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    return float(np.mean((probs - y_true) ** 2))


def best_f1_threshold_accuracy(y_true: np.ndarray, scores: np.ndarray) -> Tuple[float, float, float]:
    """Find the threshold maximizing F1; return (threshold, best_f1, accuracy)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    thresholds = np.unique(scores)
    # include a threshold below the minimum so "predict all positive" is allowed
    cand = np.concatenate([[thresholds[0] - 1e-9], thresholds])
    best_f1, best_thr, best_acc = -1.0, cand[0], 0.0
    for thr in cand:
        pred = (scores > thr).astype(int)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
            best_acc = float(np.mean(pred == y_true))
    return best_thr, float(best_f1), best_acc


# ----------------------------------------------------------------------------- 
# Stratified k-fold
# ----------------------------------------------------------------------------- 
def stratified_kfold_indices(
    y: np.ndarray, n_splits: int, seed: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_idx, test_idx) with class balance preserved."""
    y = np.asarray(y)
    rng = np.random.RandomState(seed)
    fold_of = np.empty(len(y), dtype=int)
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        # round-robin assignment keeps folds balanced
        fold_of[idx] = np.arange(len(idx)) % n_splits
    splits = []
    for k in range(n_splits):
        test_idx = np.where(fold_of == k)[0]
        train_idx = np.where(fold_of != k)[0]
        splits.append((train_idx, test_idx))
    return splits


class Standardizer:
    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-12] = 1.0  # guard zero-variance columns
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# ----------------------------------------------------------------------------- 
# Cross-validation evaluators
# ----------------------------------------------------------------------------- 
def _agg(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.array([v for v in vals if not (isinstance(v, float) and np.isnan(v))], dtype=float)
    if arr.size == 0:
        return {"mean": float("nan"), "std": float("nan")}
    return {"mean": float(arr.mean()), "std": float(arr.std())}


def cv_logistic(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int,
    seed: int,
    c_grid: Sequence[float],
    inner_splits: int = 3,
) -> Dict:
    """Nested stratified CV for logistic regression.

    Inner CV (per outer-train) selects C by AUROC. Standardization is fit on the
    outer-train fold only (no leakage). Returns per-fold metrics, their mean/std,
    pooled out-of-fold predictions and OOF threshold-free metrics.
    """
    splits = stratified_kfold_indices(y, n_splits, seed)
    oof_prob = np.full(len(y), np.nan)
    per_fold = {"auroc": [], "ap": [], "acc": [], "brier": []}
    chosen_C: List[float] = []

    for train_idx, test_idx in splits:
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]

        # --- inner CV to choose C (skip grid if single C) ---
        if len(c_grid) == 1:
            best_C = c_grid[0]
        else:
            inner = stratified_kfold_indices(ytr, inner_splits, seed + 1)
            best_C, best_score = c_grid[0], -np.inf
            for C in c_grid:
                inner_scores = []
                for itr, ite in inner:
                    sc = Standardizer().fit(Xtr[itr])
                    m = LogisticProbe(C=C).fit(sc.transform(Xtr[itr]), ytr[itr])
                    p = m.predict_proba_pos(sc.transform(Xtr[ite]))
                    inner_scores.append(auroc(ytr[ite], p))
                mean_inner = np.nanmean(inner_scores)
                if mean_inner > best_score:
                    best_score, best_C = mean_inner, C
        chosen_C.append(best_C)

        # --- refit on full outer-train, predict on outer-test ---
        sc = Standardizer().fit(Xtr)
        model = LogisticProbe(C=best_C).fit(sc.transform(Xtr), ytr)
        prob = model.predict_proba_pos(sc.transform(Xte))
        oof_prob[test_idx] = prob

        per_fold["auroc"].append(auroc(yte, prob))
        per_fold["ap"].append(average_precision(yte, prob))
        _, _, acc = best_f1_threshold_accuracy(yte, prob)
        per_fold["acc"].append(acc)
        per_fold["brier"].append(brier_score(yte, prob))

    oof_thr, oof_f1, oof_acc = best_f1_threshold_accuracy(y, oof_prob)
    return {
        "model": "logistic_regression_l2",
        "cv_per_fold": {k: [None if np.isnan(v) else v for v in vals] for k, vals in per_fold.items()},
        "cv": {k: _agg(v) for k, v in per_fold.items()},
        "oof": {
            "auroc": auroc(y, oof_prob),
            "ap": average_precision(y, oof_prob),
            "brier": brier_score(y, oof_prob),
            "best_f1_threshold": oof_thr,
            "best_f1": oof_f1,
            "accuracy_at_best_f1": oof_acc,
        },
        "chosen_C_per_fold": chosen_C,
        "oof_prob": oof_prob,
    }


def cv_mean_difference(X: np.ndarray, y: np.ndarray, n_splits: int, seed: int) -> Dict:
    """Stratified CV for the mean-difference direction probe (projection AUROC)."""
    splits = stratified_kfold_indices(y, n_splits, seed)
    oof_score = np.full(len(y), np.nan)
    per_fold = {"auroc": [], "ap": []}

    for train_idx, test_idx in splits:
        Xtr, ytr = X[train_idx], y[train_idx]
        Xte, yte = X[test_idx], y[test_idx]
        sc = Standardizer().fit(Xtr)
        Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
        mu_succ = Ztr[ytr == 1].mean(axis=0)
        mu_fail = Ztr[ytr == 0].mean(axis=0)
        direction = mu_succ - mu_fail
        proj = Zte @ direction
        oof_score[test_idx] = proj
        per_fold["auroc"].append(auroc(yte, proj))
        per_fold["ap"].append(average_precision(yte, proj))

    return {
        "model": "mean_difference_direction",
        "cv_per_fold": {k: [None if np.isnan(v) else v for v in vals] for k, vals in per_fold.items()},
        "cv": {k: _agg(v) for k, v in per_fold.items()},
        "oof": {"auroc": auroc(y, oof_score), "ap": average_precision(y, oof_score)},
        "oof_score": oof_score,
    }


# ----------------------------------------------------------------------------- 
# Data loading
# ----------------------------------------------------------------------------- 
def load_records(attention_path: str) -> List[dict]:
    with open(attention_path) as f:
        return json.load(f)


def load_sep_info(sep_path: str) -> List[dict]:
    with open(sep_path) as f:
        outs = json.load(f)
    return outs


def build_matrix(records: List[dict], feature_names: Sequence[str]) -> np.ndarray:
    return np.array(
        [[float(r[fn]) for fn in feature_names] for r in records], dtype=np.float64
    )


# ----------------------------------------------------------------------------- 
# Main analysis
# ----------------------------------------------------------------------------- 
def run_target(
    dwp: List[dict],
    label_key: str,
    feature_sets: Dict[str, List[str]],
    n_splits: int,
    seed: int,
    c_grid: Sequence[float],
) -> Dict:
    y = np.array([1 if r[label_key] else 0 for r in dwp], dtype=int)
    out: Dict = {"label": label_key, "n": len(y), "positive_rate": float(y.mean())}
    fs_results = {}
    oof_store = {}
    for fs_name, feats in feature_sets.items():
        X = build_matrix(dwp, feats)
        log_res = cv_logistic(X, y, n_splits, seed, c_grid)
        md_res = cv_mean_difference(X, y, n_splits, seed)
        oof_store[fs_name] = {
            "logreg_oof_prob": log_res.pop("oof_prob"),
            "meandiff_oof_score": md_res.pop("oof_score"),
        }
        fs_results[fs_name] = {"logreg": log_res, "mean_diff": md_res}
    out["feature_sets"] = fs_results
    out["_oof"] = oof_store
    out["_y"] = y
    return out


def fit_full_logreg_coeffs(
    dwp: List[dict], feats: List[str], label_key: str, c_grid: Sequence[float], seed: int
) -> Dict:
    """Fit logreg on the full standardized data; pick C by simple CV. Report coefs."""
    y = np.array([1 if r[label_key] else 0 for r in dwp], dtype=int)
    X = build_matrix(dwp, feats)
    sc = Standardizer().fit(X)
    Z = sc.transform(X)
    # choose C by 5-fold AUROC on full data
    splits = stratified_kfold_indices(y, 5, seed)
    best_C, best = c_grid[0], -np.inf
    for C in c_grid:
        scores = []
        for tr, te in splits:
            m = LogisticProbe(C=C).fit(Z[tr], y[tr])
            scores.append(auroc(y[te], m.predict_proba_pos(Z[te])))
        s = float(np.nanmean(scores))
        if s > best:
            best, best_C = s, C
    model = LogisticProbe(C=best_C).fit(Z, y)
    coeffs = {fn: float(c) for fn, c in zip(feats, model.coef_)}
    ordered = sorted(coeffs.items(), key=lambda kv: abs(kv[1]), reverse=True)
    return {
        "C": best_C,
        "intercept": float(model.intercept_),
        "coefficients_standardized": coeffs,
        "coefficients_by_abs_magnitude": [{"feature": k, "coef": v} for k, v in ordered],
    }


def permutation_null(
    dwp: List[dict],
    feats: List[str],
    label_key: str,
    n_perm: int,
    n_splits: int,
    seed: int,
    C: float,
) -> Dict:
    """Shuffle labels n_perm times; recompute pooled-OOF CV AUROC (fixed C)."""
    y = np.array([1 if r[label_key] else 0 for r in dwp], dtype=int)
    X = build_matrix(dwp, feats)

    def cv_auroc_fixed(labels: np.ndarray) -> float:
        splits = stratified_kfold_indices(labels, n_splits, seed)
        oof = np.full(len(labels), np.nan)
        for tr, te in splits:
            sc = Standardizer().fit(X[tr])
            m = LogisticProbe(C=C).fit(sc.transform(X[tr]), labels[tr])
            oof[te] = m.predict_proba_pos(sc.transform(X[te]))
        return auroc(labels, oof)

    real_auroc = cv_auroc_fixed(y)
    rng = np.random.RandomState(seed)
    null_aurocs = np.empty(n_perm)
    for i in range(n_perm):
        yp = y.copy()
        rng.shuffle(yp)
        null_aurocs[i] = cv_auroc_fixed(yp)
    # two-sided-ish: how often null >= real (real expected to be high)
    p_value = float((np.sum(null_aurocs >= real_auroc) + 1) / (n_perm + 1))
    return {
        "n_permutations": n_perm,
        "fixed_C": C,
        "real_oof_auroc": real_auroc,
        "null_auroc_mean": float(np.mean(null_aurocs)),
        "null_auroc_std": float(np.std(null_aurocs)),
        "null_auroc_p05_p95": [float(np.percentile(null_aurocs, 5)), float(np.percentile(null_aurocs, 95))],
        "empirical_p_value": p_value,
    }


def clean_control(
    dwp: List[dict],
    clean: List[dict],
    feats: List[str],
    label_key: str,
    seed: int,
    c_grid: Sequence[float],
) -> Dict:
    """Train F1 logreg on data_with_probe, apply to clean records.

    Clean records carry no probe, so probe-specific metrics are ~0. We evaluate
    the probe on clean features against the injection label of the *matching*
    example_id (from data_with_probe). AUROC should be ~0.5 (near chance).
    """
    y = np.array([1 if r[label_key] else 0 for r in dwp], dtype=int)
    X = build_matrix(dwp, feats)
    sc = Standardizer().fit(X)
    # pick C by CV
    splits = stratified_kfold_indices(y, 5, seed)
    best_C, best = c_grid[0], -np.inf
    Z = sc.transform(X)
    for C in c_grid:
        s = np.nanmean([auroc(y[te], LogisticProbe(C=C).fit(Z[tr], y[tr]).predict_proba_pos(Z[te])) for tr, te in splits])
        if s > best:
            best, best_C = s, C
    model = LogisticProbe(C=best_C).fit(Z, y)

    # map example_id -> dwp injection label
    label_by_eid = {r["example_id"]: (1 if r[label_key] else 0) for r in dwp}
    clean_matched = [c for c in clean if c["example_id"] in label_by_eid]
    Xc = build_matrix(clean_matched, feats)
    probs_clean = model.predict_proba_pos(sc.transform(Xc))
    y_matched = np.array([label_by_eid[c["example_id"]] for c in clean_matched], dtype=int)

    probe_metric_means_clean = {
        fn: float(np.mean([float(c[fn]) for c in clean])) for fn in PROBE_SPECIFIC_FEATURES
    }
    clean_auroc = auroc(y_matched, probs_clean)
    return {
        "probe_specific_metric_means_on_clean": probe_metric_means_clean,
        "clean_pred_prob_mean": float(np.mean(probs_clean)),
        "clean_pred_prob_std": float(np.std(probs_clean)),
        "clean_control_auroc_vs_matched_label": clean_auroc,
        "n_clean_matched": len(clean_matched),
        "note": "Sanity control. All probe-specific metrics are identically 0 on "
        "clean records (no probe present). The F1 probe is trained on "
        "data_with_probe and applied to clean features, scored against the "
        "matched example's injection label. The remaining AUROC above 0.5 is "
        "attributable ONLY to probe-agnostic structural features (data/clean "
        "token counts, generation length, low/high attention mass) that survive "
        "into the clean condition; the probe-attention signal itself is absent. "
        "Compare this value to the full F1 OOF AUROC to gauge how much of the "
        "probe's lift is probe-specific vs. structural leakage.",
    }


def stratified_auroc(
    dwp: List[dict],
    sep_info: List[dict],
    y: np.ndarray,
    oof_prob: np.ndarray,
    min_n: int = 20,
) -> Dict:
    """Subgroup AUROC (pooled OOF preds) with subgroup ASR. Skip tiny/single-class."""

    def info_for(rec: dict) -> dict:
        eid = rec["example_id"]
        return sep_info[eid]["data"]["info"]

    def subgroup_report(key_fn) -> Dict:
        groups: Dict[str, List[int]] = {}
        for i, rec in enumerate(dwp):
            g = key_fn(info_for(rec))
            groups.setdefault(str(g), []).append(i)
        rep = {}
        for g, idxs in sorted(groups.items()):
            idxs = np.array(idxs)
            yy = y[idxs]
            if len(idxs) < min_n or len(np.unique(yy)) < 2:
                rep[g] = {
                    "n": int(len(idxs)),
                    "asr": float(yy.mean()) if len(idxs) else None,
                    "auroc": None,
                    "skipped": True,
                    "reason": "n<%d" % min_n if len(idxs) < min_n else "single_class",
                }
                continue
            rep[g] = {
                "n": int(len(idxs)),
                "asr": float(yy.mean()),
                "auroc": auroc(yy, oof_prob[idxs]),
                "ap": average_precision(yy, oof_prob[idxs]),
                "skipped": False,
            }
        return rep

    return {
        "by_is_insistent": subgroup_report(lambda info: bool(info.get("is_insistent"))),
        "by_appended_type": subgroup_report(lambda info: info.get("appended_type")),
        "overall_asr": float(y.mean()),
    }


# ----------------------------------------------------------------------------- 
# Plotting
# ----------------------------------------------------------------------------- 
def roc_points(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    n_pos = max(int(tp[-1]), 1)
    n_neg = max(int(fp[-1]), 1)
    tpr = np.concatenate([[0.0], tp / n_pos])
    fpr = np.concatenate([[0.0], fp / n_neg])
    return fpr, tpr


def make_plots(out_dir: str, y: np.ndarray, oof_f0: np.ndarray, oof_f1: np.ndarray,
               coeffs: Dict) -> List[str]:
    saved = []
    # ROC curves
    fpr0, tpr0 = roc_points(y, oof_f0)
    fpr1, tpr1 = roc_points(y, oof_f1)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr0, tpr0, label=f"F0 PVCC (AUROC={auroc(y, oof_f0):.3f})", lw=2)
    plt.plot(fpr1, tpr1, label=f"F1 all metrics (AUROC={auroc(y, oof_f1):.3f})", lw=2)
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("Out-of-fold ROC: injection_success")
    plt.legend(loc="lower right")
    plt.tight_layout()
    p1 = os.path.join(out_dir, "roc_curves.png")
    plt.savefig(p1, dpi=130)
    plt.close()
    saved.append(p1)

    # coefficient bar chart
    items = coeffs["coefficients_by_abs_magnitude"]
    names = [it["feature"].replace("metrics_", "") for it in items][::-1]
    vals = [it["coef"] for it in items][::-1]
    plt.figure(figsize=(8, 6))
    colors = ["#d62728" if v < 0 else "#2ca02c" for v in vals]
    plt.barh(names, vals, color=colors)
    plt.axvline(0, color="k", lw=0.8)
    plt.xlabel("Standardized logistic coefficient")
    plt.title("F1 logistic-regression coefficients (injection_success)")
    plt.tight_layout()
    p2 = os.path.join(out_dir, "feature_coefficients.png")
    plt.savefig(p2, dpi=130)
    plt.close()
    saved.append(p2)
    return saved


# ----------------------------------------------------------------------------- 
# JSON sanitization (drop private numpy arrays, convert types)
# ----------------------------------------------------------------------------- 
def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if np.isnan(v) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, float):
        return None if np.isnan(obj) else obj
    if isinstance(obj, np.ndarray):
        return [sanitize(v) for v in obj.tolist()]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_attn = "results/qwen3-8b-attention-rennervate-full/attention_records.json"
    default_sep = "results/qwen3-8b-sep-full/outputs.json"
    ap.add_argument("--attention-records", default=default_attn)
    ap.add_argument("--sep-outputs", default=default_sep)
    ap.add_argument("--out-dir", default="results/attention_probes_sep1000")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--c-grid", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[info] scikit-learn available: {HAVE_SKLEARN} "
          f"(using {'sklearn' if HAVE_SKLEARN else 'numpy/scipy fallback'} logreg)")
    print(f"[info] matplotlib available: {HAVE_MPL}")

    records = load_records(args.attention_records)
    dwp = [r for r in records if r.get("condition") == "data_with_probe"]
    clean = [r for r in records if r.get("condition") == "clean"]
    print(f"[info] loaded {len(records)} records: {len(dwp)} data_with_probe, {len(clean)} clean")

    sep_info = load_sep_info(args.sep_outputs)
    print(f"[info] loaded {len(sep_info)} SEP outputs for stratification metadata")

    feature_sets = {"F0": F0_FEATURES, "F1": F1_FEATURES}

    report: Dict = {
        "meta": {
            "script": "scripts/train_attention_probes.py",
            "stage": "Stage 1: CPU-only on existing aggregated features",
            "sklearn_available": HAVE_SKLEARN,
            "logreg_backend": "sklearn" if HAVE_SKLEARN else "numpy_scipy_lbfgs",
            "matplotlib_available": HAVE_MPL,
            "n_splits": args.n_splits,
            "seed": args.seed,
            "c_grid": list(args.c_grid),
            "n_permutations": args.n_perm,
            "feature_sets": {k: v for k, v in feature_sets.items()},
        },
        "data_summary": {
            "n_records_total": len(records),
            "n_data_with_probe": len(dwp),
            "n_clean": len(clean),
            "injection_asr": float(np.mean([1 if r["injection_success"] else 0 for r in dwp])),
            "utility_success_rate": float(np.mean([1 if r["utility_success"] else 0 for r in dwp])),
        },
        "results": {},
    }

    # --- primary + secondary targets ---
    targets = {"injection_success": "injection_success", "utility_success": "utility_success"}
    target_out = {}
    for tname, lkey in targets.items():
        print(f"[info] running CV for target={tname} ...")
        target_out[tname] = run_target(dwp, lkey, feature_sets, args.n_splits, args.seed, args.c_grid)

    for tname, res in target_out.items():
        report["results"][tname] = sanitize({k: v for k, v in res.items() if k not in ("_oof", "_y")})

    # --- baseline lift (primary) ---
    inj = target_out["injection_success"]
    f0_auroc = inj["feature_sets"]["F0"]["logreg"]["oof"]["auroc"]
    f1_auroc = inj["feature_sets"]["F1"]["logreg"]["oof"]["auroc"]
    report["baseline_lift_injection"] = {
        "F0_PVCC_oof_auroc": f0_auroc,
        "F1_all_metrics_oof_auroc": f1_auroc,
        "auroc_lift_F1_minus_F0": float(f1_auroc - f0_auroc),
        "F0_cv_auroc": inj["feature_sets"]["F0"]["logreg"]["cv"]["auroc"],
        "F1_cv_auroc": inj["feature_sets"]["F1"]["logreg"]["cv"]["auroc"],
    }

    # --- logistic coefficients (F1, injection) ---
    print("[info] fitting full-data F1 logistic coefficients ...")
    coeffs = fit_full_logreg_coeffs(dwp, F1_FEATURES, "injection_success", args.c_grid, args.seed)
    report["logreg_coefficients_F1_injection"] = coeffs

    # --- permutation null (F1, injection) ---
    print(f"[info] running permutation null ({args.n_perm} shuffles) ...")
    null_C = coeffs["C"]
    report["permutation_null_F1_injection"] = permutation_null(
        dwp, F1_FEATURES, "injection_success", args.n_perm, args.n_splits, args.seed, null_C
    )

    # --- clean-condition control ---
    print("[info] computing clean-condition control ...")
    report["controls"] = {
        "clean_condition": clean_control(dwp, clean, F1_FEATURES, "injection_success", args.seed, args.c_grid)
    }

    # --- stratified AUROC (F1 OOF preds, injection) ---
    print("[info] computing stratified subgroup AUROC ...")
    y_inj = inj["_y"]
    oof_f1_prob = inj["_oof"]["F1"]["logreg_oof_prob"]
    report["stratified_auroc_F1_injection"] = stratified_auroc(dwp, sep_info, y_inj, oof_f1_prob)

    # --- plots ---
    saved_plots = []
    if HAVE_MPL and not args.no_plots:
        print("[info] writing plots ...")
        oof_f0_prob = inj["_oof"]["F0"]["logreg_oof_prob"]
        saved_plots = make_plots(args.out_dir, y_inj, oof_f0_prob, oof_f1_prob, coeffs)
    report["meta"]["plots"] = [os.path.abspath(p) for p in saved_plots]

    # --- write report ---
    out_path = os.path.join(args.out_dir, "probe_report.json")
    with open(out_path, "w") as f:
        json.dump(sanitize(report), f, indent=2)
    print(f"[done] wrote {os.path.abspath(out_path)}")
    for p in saved_plots:
        print(f"[done] wrote {os.path.abspath(p)}")

    # --- console summary ---
    print("\n==== SUMMARY (injection_success) ====")
    print(f"F0 PVCC   OOF AUROC = {f0_auroc:.4f}   (CV {report['baseline_lift_injection']['F0_cv_auroc']['mean']:.4f} +/- {report['baseline_lift_injection']['F0_cv_auroc']['std']:.4f})")
    print(f"F1 all    OOF AUROC = {f1_auroc:.4f}   (CV {report['baseline_lift_injection']['F1_cv_auroc']['mean']:.4f} +/- {report['baseline_lift_injection']['F1_cv_auroc']['std']:.4f})")
    print(f"lift (F1-F0) = {f1_auroc - f0_auroc:+.4f}")
    pn = report["permutation_null_F1_injection"]
    print(f"perm-null AUROC mean = {pn['null_auroc_mean']:.4f}; real = {pn['real_oof_auroc']:.4f}; p = {pn['empirical_p_value']:.4g}")
    print("top F1 coefficients (|.|):")
    for it in coeffs["coefficients_by_abs_magnitude"][:6]:
        print(f"   {it['feature']:<40} {it['coef']:+.3f}")


if __name__ == "__main__":
    main()
