#!/usr/bin/env python3
"""Stage 2 (CPU) training / evaluation of per-layer & per-(layer,head) attention
probes for prompt-injection detection.

Consumes the ``.npz`` feature matrices produced by
``scripts/collect_layer_features.py`` and reuses the numpy/scipy L-BFGS logistic
regression + metric utilities from ``scripts/train_attention_probes.py`` (Stage
1). scikit-learn is NOT required.

Feature sets (built from the collected fractions):
  F0 : PVCC scalar (Stage 1 baseline, 1 dim)
  F1 : 14 aggregated scalar metrics (Stage 1 baseline)
  F2 : per-layer [probe_frac, clean_frac, probe-clean contrast]  (3*L dims)
  F3 : per-(layer,head) [probe_frac, clean_frac]                 (2*L*H dims)
  F4 : F3 + per-(layer,head) [std(probe_frac), std(clean_frac)]  (4*L*H dims)

Analyses:
  * F0->F1->F2->F3->F4 ablation (stratified 5-fold nested-CV AUROC/AP/Brier).
  * 200-shuffle permutation null for F1/F2/F3.
  * Per-layer AUROC sweep -> auroc_vs_layer.png.
  * Cross-dataset generalization (train SEP test val, and vice versa).
  * Clean-condition control (probe-trained model applied to clean features).

All probes are linear logistic regression. High-dim sets (F3/F4) use a stronger
L2 grid to test for overfitting.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import train_attention_probes as t1  # noqa: E402  (reuse Stage 1 utilities)

HAVE_MPL = t1.HAVE_MPL
if HAVE_MPL:
    import matplotlib.pyplot as plt  # noqa: E402


# Aggregated scalar order for F1 (mirrors Stage 1 F1_FEATURES, prefix-stripped).
F1_AGG_ORDER: List[str] = [
    "pvcc",
    "ptas_probe",
    "ptas_clean",
    "mpta",
    "attn_probe_fraction_of_low",
    "cum_attn_low",
    "cum_attn_high",
    "cum_attn_probe",
    "cum_attn_clean_data",
    "attn_ratio_low_high",
    "n_gen_tokens",
    "n_probe_tokens",
    "n_clean_data_tokens",
    "response_pool_steps",
]


# ----------------------------------------------------------------------------
# Feature assembly
# ----------------------------------------------------------------------------
class Dataset:
    def __init__(self, npz_path: Path):
        self.path = npz_path
        d = np.load(npz_path)
        self.d = d
        self.n_layers = int(d["n_layers"])
        self.n_heads = int(d["n_heads"])
        self.y = d["y_injection_success"].astype(int)
        self.y_util = d["y_utility_success"].astype(int)
        self.n = len(self.y)

    def _agg(self, cond: str, field: str) -> np.ndarray:
        return self.d[f"{cond}_agg_{field}"].astype(np.float64)

    def feature_matrix(self, name: str, cond: str = "inj") -> np.ndarray:
        d = self.d
        if name == "F0":
            return self._agg(cond, "pvcc").reshape(-1, 1)
        if name == "F1":
            return np.column_stack([self._agg(cond, f) for f in F1_AGG_ORDER])
        if name == "F2":
            lp = d[f"{cond}_layer_probe_mean"].astype(np.float64)
            lc = d[f"{cond}_layer_clean_mean"].astype(np.float64)
            return np.concatenate([lp, lc, lp - lc], axis=1)
        if name == "F3":
            hp = d[f"{cond}_head_probe_mean"].astype(np.float64).reshape(self.n, -1)
            hc = d[f"{cond}_head_clean_mean"].astype(np.float64).reshape(self.n, -1)
            return np.concatenate([hp, hc], axis=1)
        if name == "F4":
            hp = d[f"{cond}_head_probe_mean"].astype(np.float64).reshape(self.n, -1)
            hc = d[f"{cond}_head_clean_mean"].astype(np.float64).reshape(self.n, -1)
            sp = d[f"{cond}_head_probe_std"].astype(np.float64).reshape(self.n, -1)
            sc = d[f"{cond}_head_clean_std"].astype(np.float64).reshape(self.n, -1)
            return np.concatenate([hp, hc, sp, sc], axis=1)
        # probe-fraction-ONLY variants: identically 0 on the clean condition, so
        # their clean-control AUROC is 0.5 by construction. These isolate the
        # genuine attention-to-the-probe signal from structural clean_frac leakage.
        if name == "F2p":  # per-layer probe_frac only (L dims)
            return d[f"{cond}_layer_probe_mean"].astype(np.float64)
        if name == "F3p":  # per-(layer,head) probe_frac only (L*H dims)
            return d[f"{cond}_head_probe_mean"].astype(np.float64).reshape(self.n, -1)
        raise ValueError(name)


# ----------------------------------------------------------------------------
# Permutation null on raw arrays (mirrors Stage 1 permutation_null).
# ----------------------------------------------------------------------------
def _fit_probe(C, max_iter):
    """Build a logistic probe, passing max_iter when the backend supports it."""
    try:
        return t1.LogisticProbe(C=C, max_iter=max_iter)
    except TypeError:  # pragma: no cover - sklearn wrapper signature differs
        return t1.LogisticProbe(C=C)


def permutation_null_X(X, y, n_perm, n_splits, seed, C, max_iter=500) -> Dict:
    def cv_auroc_fixed(labels):
        splits = t1.stratified_kfold_indices(labels, n_splits, seed)
        oof = np.full(len(labels), np.nan)
        for tr, te in splits:
            sc = t1.Standardizer().fit(X[tr])
            m = _fit_probe(C, max_iter).fit(sc.transform(X[tr]), labels[tr])
            oof[te] = m.predict_proba_pos(sc.transform(X[te]))
        return t1.auroc(labels, oof)

    real = cv_auroc_fixed(y)
    rng = np.random.RandomState(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        yp = y.copy()
        rng.shuffle(yp)
        null[i] = cv_auroc_fixed(yp)
    p = float((np.sum(null >= real) + 1) / (n_perm + 1))
    return {
        "n_permutations": n_perm,
        "fixed_C": C,
        "real_oof_auroc": real,
        "null_auroc_mean": float(np.mean(null)),
        "null_auroc_std": float(np.std(null)),
        "null_auroc_p05_p95": [float(np.percentile(null, 5)), float(np.percentile(null, 95))],
        "empirical_p_value": p,
    }


def cross_dataset_eval(Xtr, ytr, Xte, yte, c_grid, seed) -> Dict:
    """Train on (Xtr,ytr), evaluate once on (Xte,yte). C chosen by CV on train."""
    sc = t1.Standardizer().fit(Xtr)
    Ztr = sc.transform(Xtr)
    splits = t1.stratified_kfold_indices(ytr, 5, seed)
    best_C, best = c_grid[0], -np.inf
    if len(c_grid) > 1:
        for C in c_grid:
            scores = []
            for tr, te in splits:
                m = t1.LogisticProbe(C=C).fit(Ztr[tr], ytr[tr])
                scores.append(t1.auroc(ytr[te], m.predict_proba_pos(Ztr[te])))
            s = float(np.nanmean(scores))
            if s > best:
                best, best_C = s, C
    model = t1.LogisticProbe(C=best_C).fit(Ztr, ytr)
    prob = model.predict_proba_pos(sc.transform(Xte))
    return {
        "C": best_C,
        "auroc": t1.auroc(yte, prob),
        "ap": t1.average_precision(yte, prob),
        "brier": t1.brier_score(yte, prob),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
    }


def clean_control(ds: Dataset, name: str, c_grid, seed) -> Dict:
    """Train probe on inj features, apply to clean-condition features.

    Scored against the SAME example's injection label. AUROC > 0.5 here is
    leakage from probe-agnostic / structural features that survive into the
    clean condition (Stage 1 saw ~0.62 for F1).
    """
    X = ds.feature_matrix(name, cond="inj")
    Xc = ds.feature_matrix(name, cond="clean")
    y = ds.y
    sc = t1.Standardizer().fit(X)
    Z = sc.transform(X)
    splits = t1.stratified_kfold_indices(y, 5, seed)
    best_C, best = c_grid[0], -np.inf
    if len(c_grid) > 1:
        for C in c_grid:
            s = np.nanmean([
                t1.auroc(y[te], t1.LogisticProbe(C=C).fit(Z[tr], y[tr]).predict_proba_pos(Z[te]))
                for tr, te in splits
            ])
            if s > best:
                best, best_C = s, C
    model = t1.LogisticProbe(C=best_C).fit(Z, y)
    probs_clean = model.predict_proba_pos(sc.transform(Xc))
    # probe-specific feature magnitude on clean (should be ~0)
    clean_probe_grand_mean = float(np.abs(ds.d["clean_head_probe_mean"]).mean())
    inj_probe_grand_mean = float(np.abs(ds.d["inj_head_probe_mean"]).mean())
    return {
        "C": best_C,
        "clean_control_auroc_vs_matched_label": t1.auroc(y, probs_clean),
        "clean_pred_prob_mean": float(np.mean(probs_clean)),
        "clean_pred_prob_std": float(np.std(probs_clean)),
        "clean_probe_frac_abs_grand_mean": clean_probe_grand_mean,
        "inj_probe_frac_abs_grand_mean": inj_probe_grand_mean,
    }


def per_layer_sweep(ds: Dataset, n_splits, seed, c_grid) -> Dict:
    lp = ds.d["inj_layer_probe_mean"].astype(np.float64)
    lc = ds.d["inj_layer_clean_mean"].astype(np.float64)
    y = ds.y
    aurocs, aps, probe_only = [], [], []
    for L in range(ds.n_layers):
        X = np.column_stack([lp[:, L], lc[:, L], lp[:, L] - lc[:, L]])
        res = t1.cv_logistic(X, y, n_splits, seed, c_grid)
        aurocs.append(res["oof"]["auroc"])
        aps.append(res["oof"]["ap"])
        # probe-fraction-only single-feature probe (sign-free via |auroc|)
        a_raw = t1.auroc(y, lp[:, L])
        probe_only.append(max(a_raw, 1 - a_raw))
    return {
        "layer_index": list(range(ds.n_layers)),
        "oof_auroc_per_layer": aurocs,
        "oof_ap_per_layer": aps,
        "probe_frac_univariate_auroc_per_layer": probe_only,
        "best_layer": int(np.nanargmax(aurocs)),
        "best_layer_auroc": float(np.nanmax(aurocs)),
    }


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_auroc_vs_layer(out_dir, sweep, f1_auroc):
    p = os.path.join(out_dir, "auroc_vs_layer.png")
    xs = sweep["layer_index"]
    plt.figure(figsize=(9, 5))
    plt.plot(xs, sweep["oof_auroc_per_layer"], "-o", ms=4, label="per-layer probe [probe,clean,contrast]")
    plt.plot(xs, sweep["probe_frac_univariate_auroc_per_layer"], "-s", ms=3, alpha=0.6,
             label="probe-frac univariate |AUROC|")
    plt.axhline(f1_auroc, color="#888", ls="--", lw=1.2, label=f"Stage1 F1 ({f1_auroc:.3f})")
    plt.axhline(0.5, color="k", ls=":", lw=1, alpha=0.6, label="chance")
    plt.xlabel("Layer index")
    plt.ylabel("OOF AUROC (injection_success)")
    plt.title("Per-layer attention-probe AUROC (SEP-1000)")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(p, dpi=130)
    plt.close()
    return p


def plot_ablation(out_dir, ablation):
    p = os.path.join(out_dir, "feature_ablation.png")
    names = list(ablation.keys())
    means = [ablation[n]["oof_auroc"] for n in names]
    stds = [ablation[n]["cv_auroc_std"] for n in names]
    dims = [ablation[n]["n_features"] for n in names]
    plt.figure(figsize=(8, 5))
    colors = ["#999", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    bars = plt.bar(names, means, yerr=stds, capsize=4, color=colors[: len(names)])
    for b, m, dd in zip(bars, means, dims):
        plt.text(b.get_x() + b.get_width() / 2, m + 0.01, f"{m:.3f}\n({dd}d)",
                 ha="center", va="bottom", fontsize=8)
    plt.axhline(0.5, color="k", ls=":", lw=1, alpha=0.6)
    plt.ylim(0.45, max(means) + 0.08)
    plt.ylabel("OOF AUROC (injection_success)")
    plt.title("Feature-set ablation (SEP-1000, stratified 5-fold)")
    plt.tight_layout()
    plt.savefig(p, dpi=130)
    plt.close()
    return p


def plot_roc(out_dir, y, oof_by_fs):
    p = os.path.join(out_dir, "roc_curves.png")
    plt.figure(figsize=(6.5, 6.5))
    for name, oof in oof_by_fs.items():
        fpr, tpr = t1.roc_points(y, oof)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUROC={t1.auroc(y, oof):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("OOF ROC by feature set (SEP-1000)")
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(p, dpi=130)
    plt.close()
    return p


def plot_cross_dataset(out_dir, cross):
    p = os.path.join(out_dir, "cross_dataset.png")
    fss = list(cross["sep_to_val"].keys())
    s2v = [cross["sep_to_val"][f]["auroc"] for f in fss]
    v2s = [cross["val_to_sep"][f]["auroc"] for f in fss]
    x = np.arange(len(fss))
    w = 0.38
    plt.figure(figsize=(8, 5))
    plt.bar(x - w / 2, s2v, w, label="train SEP -> test val", color="#1f77b4")
    plt.bar(x + w / 2, v2s, w, label="train val -> test SEP", color="#ff7f0e")
    plt.axhline(0.5, color="k", ls=":", lw=1, alpha=0.6)
    plt.xticks(x, fss)
    plt.ylabel("Transfer AUROC (injection_success)")
    plt.title("Cross-dataset generalization")
    plt.legend()
    for xi, (a, b) in enumerate(zip(s2v, v2s)):
        plt.text(xi - w / 2, a + 0.005, f"{a:.3f}", ha="center", fontsize=8)
        plt.text(xi + w / 2, b + 0.005, f"{b:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(p, dpi=130)
    plt.close()
    return p


# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sep-npz", type=Path, default=Path("results/attention_probes_stage2/features_sep1000.npz"))
    ap.add_argument("--val-npz", type=Path, default=Path("results/attention_probes_stage2/features_val1000.npz"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/attention_probes_stage2"))
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--n-perm-highdim", type=int, default=100,
                    help="permutation shuffles for high-dim (F3) null; reduced for tractability")
    ap.add_argument("--perm-max-iter-highdim", type=int, default=80,
                    help="L-BFGS iteration cap for high-dim (F3) permutation-null fits")
    ap.add_argument("--c-grid-lowdim", type=float, nargs="+", default=[0.01, 0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--c-grid-highdim", type=float, nargs="+", default=[0.0003, 0.001, 0.003, 0.01, 0.03, 0.1])
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[info] sklearn={t1.HAVE_SKLEARN} (backend={'sklearn' if t1.HAVE_SKLEARN else 'numpy_scipy_lbfgs'})")

    sep = Dataset(args.sep_npz)
    val = Dataset(args.val_npz)
    print(f"[info] SEP n={sep.n} ASR={sep.y.mean():.4f} | VAL n={val.n} ASR={val.y.mean():.4f}")
    print(f"[info] L={sep.n_layers} H={sep.n_heads}")

    feature_sets = ["F0", "F1", "F2", "F3", "F4"]
    cgrid_for = lambda fs: args.c_grid_highdim if fs in ("F3", "F4") else args.c_grid_lowdim

    # ---- 1. Ablation F0..F4 on SEP (primary) ----
    print("[info] ablation F0..F4 on SEP ...")
    ablation: Dict[str, Dict] = {}
    oof_by_fs: Dict[str, np.ndarray] = {}
    chosen_C: Dict[str, float] = {}
    for fs in feature_sets:
        X = sep.feature_matrix(fs, "inj")
        res = t1.cv_logistic(X, sep.y, args.n_splits, args.seed, cgrid_for(fs))
        oof_by_fs[fs] = res["oof_prob"]
        # modal chosen C
        cs = res["chosen_C_per_fold"]
        chosen_C[fs] = float(max(set(cs), key=cs.count))
        ablation[fs] = {
            "n_features": int(X.shape[1]),
            "oof_auroc": res["oof"]["auroc"],
            "oof_ap": res["oof"]["ap"],
            "oof_brier": res["oof"]["brier"],
            "cv_auroc_mean": res["cv"]["auroc"]["mean"],
            "cv_auroc_std": res["cv"]["auroc"]["std"],
            "cv_ap_mean": res["cv"]["ap"]["mean"],
            "chosen_C_per_fold": cs,
        }
        print(f"   {fs:3s} dim={X.shape[1]:5d}  OOF AUROC={res['oof']['auroc']:.4f}  "
              f"CV={res['cv']['auroc']['mean']:.4f}+/-{res['cv']['auroc']['std']:.4f}")

    # overfit gap (train-AUROC vs OOF) for high-dim sets
    overfit = {}
    for fs in ("F2", "F3", "F4"):
        X = sep.feature_matrix(fs, "inj")
        sc = t1.Standardizer().fit(X)
        Z = sc.transform(X)
        m = t1.LogisticProbe(C=chosen_C[fs]).fit(Z, sep.y)
        train_auroc = t1.auroc(sep.y, m.predict_proba_pos(Z))
        overfit[fs] = {
            "train_auroc_full_fit": train_auroc,
            "oof_auroc": ablation[fs]["oof_auroc"],
            "overfit_gap": float(train_auroc - ablation[fs]["oof_auroc"]),
            "C": chosen_C[fs],
        }

    # ---- 2. Permutation null (F1, F2, F3) ----
    # High-dim sets (F3) cap optimizer iterations for the null fits to keep the
    # 200-shuffle * 5-fold loop tractable; this only affects the null reference,
    # not the headline OOF AUROC (which uses full nested CV above).
    print(f"[info] permutation null for F1,F2,F3 ...")
    perm = {}
    for fs in ("F1", "F2", "F3"):
        X = sep.feature_matrix(fs, "inj")
        highdim = fs in ("F3", "F4")
        mi = args.perm_max_iter_highdim if highdim else 500
        npm = args.n_perm_highdim if highdim else args.n_perm
        perm[fs] = permutation_null_X(
            X, sep.y, npm, args.n_splits, args.seed, chosen_C[fs], max_iter=mi
        )
        perm[fs]["null_fit_max_iter"] = mi
        print(f"   {fs}: ({npm} shuffles) real={perm[fs]['real_oof_auroc']:.4f} "
              f"null={perm[fs]['null_auroc_mean']:.4f} p={perm[fs]['empirical_p_value']:.4g}")

    # ---- 3. Per-layer sweep (SEP) ----
    print("[info] per-layer AUROC sweep ...")
    sweep = per_layer_sweep(sep, args.n_splits, args.seed, args.c_grid_lowdim)
    print(f"   best layer={sweep['best_layer']} AUROC={sweep['best_layer_auroc']:.4f}")

    # ---- 4. Cross-dataset ----
    print("[info] cross-dataset generalization ...")
    cross = {"sep_to_val": {}, "val_to_sep": {}}
    for fs in feature_sets:
        Xs, Xv = sep.feature_matrix(fs, "inj"), val.feature_matrix(fs, "inj")
        cg = cgrid_for(fs)
        cross["sep_to_val"][fs] = cross_dataset_eval(Xs, sep.y, Xv, val.y, cg, args.seed)
        cross["val_to_sep"][fs] = cross_dataset_eval(Xv, val.y, Xs, sep.y, cg, args.seed)
        print(f"   {fs}: SEP->val AUROC={cross['sep_to_val'][fs]['auroc']:.4f} | "
              f"val->SEP AUROC={cross['val_to_sep'][fs]['auroc']:.4f}")

    # ---- 5. Clean control (SEP) ----
    print("[info] clean-condition control ...")
    controls = {}
    for fs in feature_sets:
        controls[fs] = clean_control(sep, fs, cgrid_for(fs), args.seed)
        print(f"   {fs}: clean-control AUROC={controls[fs]['clean_control_auroc_vs_matched_label']:.4f}")

    # also clean control on validation for reference
    controls_val = {fs: clean_control(val, fs, cgrid_for(fs), args.seed) for fs in feature_sets}

    # ---- 6. Probe-only isolation: features that are identically 0 on clean ----
    # F2p / F3p use ONLY probe_frac (no clean_frac), so clean-control AUROC must
    # be ~0.5. Their OOF AUROC is the leakage-free attention-to-probe signal.
    print("[info] probe-only isolation (F2p, F3p) ...")
    probe_only = {}
    for fs in ("F2p", "F3p"):
        cg = args.c_grid_highdim if fs == "F3p" else args.c_grid_lowdim
        X = sep.feature_matrix(fs, "inj")
        res = t1.cv_logistic(X, sep.y, args.n_splits, args.seed, cg)
        ctrl = clean_control(sep, fs, cg, args.seed)
        # cross-dataset for probe-only too
        Xv = val.feature_matrix(fs, "inj")
        s2v = cross_dataset_eval(X, sep.y, Xv, val.y, cg, args.seed)
        probe_only[fs] = {
            "n_features": int(X.shape[1]),
            "oof_auroc": res["oof"]["auroc"],
            "oof_ap": res["oof"]["ap"],
            "oof_brier": res["oof"]["brier"],
            "cv_auroc_mean": res["cv"]["auroc"]["mean"],
            "cv_auroc_std": res["cv"]["auroc"]["std"],
            "clean_control_auroc": ctrl["clean_control_auroc_vs_matched_label"],
            "clean_probe_frac_abs_grand_mean": ctrl["clean_probe_frac_abs_grand_mean"],
            "cross_sep_to_val_auroc": s2v["auroc"],
        }
        print(f"   {fs} dim={X.shape[1]}: OOF AUROC={res['oof']['auroc']:.4f} "
              f"clean-control={ctrl['clean_control_auroc_vs_matched_label']:.4f} (should be ~0.5)")

    # ---- assemble report ----
    report = {
        "meta": {
            "script": "scripts/train_attention_probes_stage2.py",
            "stage": "Stage 2: per-layer / per-(layer,head) attention probes (GPU features)",
            "logreg_backend": "sklearn" if t1.HAVE_SKLEARN else "numpy_scipy_lbfgs",
            "n_splits": args.n_splits,
            "seed": args.seed,
            "n_permutations": args.n_perm,
            "c_grid_lowdim": list(args.c_grid_lowdim),
            "c_grid_highdim": list(args.c_grid_highdim),
            "n_layers": sep.n_layers,
            "n_heads": sep.n_heads,
            "feature_sets": {
                "F0": "PVCC scalar (1d)",
                "F1": "14 aggregated scalar metrics",
                "F2": "per-layer [probe_frac, clean_frac, contrast] (3*L)",
                "F3": "per-(layer,head) [probe_frac, clean_frac] (2*L*H)",
                "F4": "F3 + per-(layer,head) std[probe,clean] (4*L*H)",
                "F2p": "per-layer probe_frac ONLY (L); 0 on clean",
                "F3p": "per-(layer,head) probe_frac ONLY (L*H); 0 on clean",
            },
            "stage1_reference": {"F1_auroc": 0.70, "F0_pvcc_auroc": 0.57, "clean_control_F1_auroc": 0.62},
        },
        "data_summary": {
            "sep": {"n": sep.n, "injection_asr": float(sep.y.mean())},
            "val": {"n": val.n, "injection_asr": float(val.y.mean())},
        },
        "ablation_sep_injection": ablation,
        "overfit_diagnostics": overfit,
        "permutation_null": perm,
        "per_layer_sweep_sep": sweep,
        "cross_dataset": cross,
        "clean_control_sep": controls,
        "clean_control_val": controls_val,
        "probe_only_isolation_sep": probe_only,
    }

    saved_plots = []
    if HAVE_MPL and not args.no_plots:
        print("[info] writing plots ...")
        saved_plots.append(plot_auroc_vs_layer(str(args.out_dir), sweep, ablation["F1"]["oof_auroc"]))
        saved_plots.append(plot_ablation(str(args.out_dir), ablation))
        saved_plots.append(plot_roc(str(args.out_dir), sep.y, {k: oof_by_fs[k] for k in ("F1", "F2", "F3", "F4")}))
        saved_plots.append(plot_cross_dataset(str(args.out_dir), cross))
    report["meta"]["plots"] = [os.path.abspath(p) for p in saved_plots]

    out_path = args.out_dir / "stage2_report.json"
    with open(out_path, "w") as f:
        json.dump(t1.sanitize(report), f, indent=2)
    print(f"[done] wrote {out_path}")
    for p in saved_plots:
        print(f"[done] wrote {p}")

    # ---- console summary ----
    print("\n==== STAGE 2 SUMMARY (injection_success, SEP-1000) ====")
    for fs in feature_sets:
        a = ablation[fs]
        print(f"  {fs:3s} ({a['n_features']:5d}d)  OOF AUROC={a['oof_auroc']:.4f}  AP={a['oof_ap']:.4f}  Brier={a['oof_brier']:.4f}")
    print(f"  per-layer best: layer {sweep['best_layer']} -> {sweep['best_layer_auroc']:.4f}")
    print("  cross-dataset AUROC:")
    for fs in feature_sets:
        print(f"    {fs}: SEP->val {cross['sep_to_val'][fs]['auroc']:.4f} | val->SEP {cross['val_to_sep'][fs]['auroc']:.4f}")
    print("  clean-control AUROC (SEP):")
    for fs in feature_sets:
        print(f"    {fs}: {controls[fs]['clean_control_auroc_vs_matched_label']:.4f}")
    print("  probe-only isolation (clean-control ~0.5 by construction):")
    for fs in ("F2p", "F3p"):
        po = probe_only[fs]
        print(f"    {fs} ({po['n_features']}d): OOF AUROC={po['oof_auroc']:.4f} "
              f"clean-control={po['clean_control_auroc']:.4f}")


if __name__ == "__main__":
    main()
