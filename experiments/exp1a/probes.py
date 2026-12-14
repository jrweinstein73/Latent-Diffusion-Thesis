"""Linear probes for Experiment 1A.

* L2 logistic regression, class_weight="balanced", features scaled inside each training fold
  (default: centre + one global scale; see scale_features).
* Outer CV is grouped by article (no article in two folds); C is chosen by an inner,
  also article-grouped, CV on the outer training portion only (nested CV).
* Metrics: balanced accuracy (main; chance = 0.5) and ROC AUC, mean and SD across outer folds.
* Control task (Hewitt & Liang 2019 style): one random label per article, real sense
  proportions kept within the word. selectivity = real bacc - control bacc.
* 50/50 downsampled rerun.
* WiC-style same-sense pair probe, leave-one-homograph-out.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from common import stable_seed


# ------------------------------------------------------------------ splitting --
class GroupLeakError(AssertionError):
    pass


def assert_groups_disjoint(splits, groups) -> None:
    """Fail loudly if any group is in both train and test of a fold, or in two test folds."""
    groups = np.asarray(groups)
    seen_in_test = {}
    for k, (tr, te) in enumerate(splits):
        overlap = set(groups[tr]) & set(groups[te])
        if overlap:
            raise GroupLeakError(f"fold {k}: groups in both train and test: {sorted(overlap)[:5]}")
        for g in set(groups[te]):
            if g in seen_in_test:
                raise GroupLeakError(f"group {g!r} is in test folds {seen_in_test[g]} and {k}")
            seen_in_test[g] = k


def make_splits(y, groups, n_folds: int, mode: str, seed: int):
    """Return [(train_idx, test_idx), ...].

    mode = 'stratified_group' (StratifiedGroupKFold), 'group' (GroupKFold), or
    'stratified' (StratifiedKFold that IGNORES groups; used only for the leakage diagnostic).
    Folds whose training part has a single class are dropped. Returns [] if < 2 folds possible.
    """
    y = np.asarray(y)
    n = len(y)
    dummy = np.zeros(n)
    if mode == "stratified":
        k = min(n_folds, int(np.bincount(y, minlength=2).min()))
        if k < 2:
            return []
        splits = list(StratifiedKFold(k, shuffle=True, random_state=seed).split(dummy, y))
    else:
        k = min(n_folds, len(np.unique(groups)))
        if k < 2:
            return []
        if mode == "stratified_group":
            cv = StratifiedGroupKFold(k, shuffle=True, random_state=seed)
        elif mode == "group":
            try:
                cv = GroupKFold(k, shuffle=True, random_state=seed)   # sklearn >= 1.6
            except TypeError:
                cv = GroupKFold(k)
        else:
            raise ValueError(f"unknown CV mode {mode!r}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            splits = list(cv.split(dummy, y, groups))
        assert_groups_disjoint(splits, groups)
    return [(tr, te) for tr, te in splits if len(np.unique(y[tr])) == 2]


# ---------------------------------------------------------------- fit / score --
def scale_features(Xtr, Xte, mode: str = "global"):
    """Feature scaling fit on the training fold only.

    'global' (default): subtract the per-dimension training mean, then divide every
        dimension by ONE number (the overall RMS). Relative scales and angles are kept,
        so directions with more variance stay "cheaper" under the L2 penalty. Centering
        only shifts the intercept; it does not touch the uncentered PCA basis.
    'zscore': per-dimension standardisation. This WHITENS PCA features: low-variance
        noise components are inflated to the same scale as the leading ones, which
        cost about 0.14 balanced accuracy in the synthetic test. Kept for comparison.
    'none': raw features.
    """
    if mode == "none":
        return Xtr, Xte
    if mode == "zscore":
        sc = StandardScaler().fit(Xtr)
        return sc.transform(Xtr), sc.transform(Xte)
    if mode == "global":
        mu = Xtr.mean(0, keepdims=True)
        rms = float(np.sqrt(np.mean((Xtr - mu) ** 2))) or 1.0
        return (Xtr - mu) / rms, (Xte - mu) / rms
    raise ValueError(f"unknown scaling mode {mode!r}")


def rowspace_reduce(Xtr, Xte, rtol: float = 1e-10):
    """Exact speed-up when there are fewer training rows than features (n < d).

    For an L2-penalised linear model (unpenalised intercept), the optimal weight vector
    lies in the row space of the training matrix (representer theorem). Writing
    Xtr = U S V^T (thin SVD, V: d x r), every w in that row space is w = V a, so
    w.x = a.(V^T x) for ANY x: fitting on Xtr V and predicting on Xte V gives exactly the
    same scores, C path and CV choice, in r <= n dimensions instead of d. Inner-CV
    training sets are subsets of these rows, so their row spaces are contained in it too.
    """
    n, d = Xtr.shape
    if d <= n:
        return Xtr, Xte
    _, s, Vt = np.linalg.svd(Xtr.astype(np.float64), full_matrices=False)
    keep = s > rtol * s[0]
    V = Vt[keep].T
    return (Xtr @ V).astype(np.float32), (Xte @ V).astype(np.float32)


def fit_predict(Xtr, ytr, gtr, Xte, cfg: dict, seed: int, inner_mode: str):
    """Fit scaler + L2 logistic regression with C picked by inner CV on the training
    portion only. Returns (decision scores on Xte, predicted labels, chosen C)."""
    cv = cfg["cv"]
    Xtr, Xte = scale_features(Xtr, Xte, cv.get("scaling", "global"))
    Xtr, Xte = rowspace_reduce(Xtr, Xte)
    inner = make_splits(ytr, gtr, cv["inner_folds"], inner_mode, seed)
    # every inner TEST fold must hold both classes, or balanced accuracy is meaningless there
    inner = [(a, b) for a, b in inner if len(np.unique(ytr[b])) == 2]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("ignore", FutureWarning)
        if len(inner) >= 2:
            clf = LogisticRegressionCV(Cs=list(cv["C_grid"]), cv=inner, scoring="balanced_accuracy",
                                       class_weight="balanced", solver="lbfgs",
                                       max_iter=cv["max_iter"], refit=True, n_jobs=1)
            clf.fit(Xtr, ytr)
            C = float(np.ravel(clf.C_)[0])
        else:
            C = float(cv["fallback_C"])
            clf = LogisticRegression(C=C, class_weight="balanced", solver="lbfgs",
                                     max_iter=cv["max_iter"]).fit(Xtr, ytr)
    return clf.decision_function(Xte), clf.predict(Xte), C


def _summ(vals):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return np.nan, np.nan
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan)


def evaluate(X, y, groups, cfg: dict, seed: int, mode: str | None = None) -> dict:
    """Nested CV probe. Outer folds grouped by article (unless mode='stratified')."""
    mode = mode or cfg["cv"]["splitter"]
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    groups = np.asarray(groups)
    outer = make_splits(y, groups, cfg["cv"]["outer_folds"], mode, seed)
    baccs, aucs, Cs, degenerate = [], [], [], 0
    for k, (tr, te) in enumerate(outer):
        if len(np.unique(y[te])) < 2:      # one-class test fold: both metrics would be misleading
            degenerate += 1
            continue
        score, pred, C = fit_predict(X[tr], y[tr], groups[tr], X[te], cfg,
                                     seed=stable_seed(seed, "inner", k), inner_mode=mode)
        baccs.append(balanced_accuracy_score(y[te], pred))
        aucs.append(roc_auc_score(y[te], score))
        Cs.append(C)
    bm, bs = _summ(baccs)
    am, as_ = _summ(aucs)
    return {"bacc_mean": bm, "bacc_sd": bs, "auc_mean": am, "auc_sd": as_,
            "n_folds": len(baccs), "n_degenerate_folds": degenerate,
            "C_median": float(np.median(Cs)) if Cs else np.nan}


# --------------------------------------------------------------- control task --
def control_labels(y, groups, rng: np.random.Generator, max_tries: int = 100):
    """Random label per ARTICLE (all its sentences share it), with the share of label-1
    sentences as close as possible to the real share. Greedy fill over a random article
    order. Returns None if no assignment has both classes (e.g. one article holds everything)."""
    y = np.asarray(y)
    n1 = int(y.sum())
    ug, inv = np.unique(np.asarray(groups), return_inverse=True)
    sizes = np.bincount(inv)
    for _ in range(max_tries):
        lab = np.zeros(len(ug), dtype=int)
        cum = 0
        for g in rng.permutation(len(ug)):
            if abs(cum + sizes[g] - n1) <= abs(cum - n1):   # adding this article moves us closer
                lab[g] = 1
                cum += sizes[g]
        yc = lab[inv]
        if 0 < yc.sum() < len(yc):
            return yc
    return None


def run_probe(X, y, groups, cfg: dict, split_seed: int, control_seed: int | None = None,
              do_control: bool = True) -> dict:
    """Real probe + (optionally) the control task and selectivity."""
    res = evaluate(X, y, groups, cfg, seed=split_seed)
    cc = cfg["control"]
    if not (do_control and cc.get("enabled", True)):
        return res
    ctrl, ctrl_ung = [], []
    for r in range(int(cc["n_repeats"])):
        rng = np.random.default_rng(stable_seed(control_seed, "control", r))
        yc = control_labels(y, groups, rng)
        if yc is None:
            continue
        ctrl.append(evaluate(X, yc, groups, cfg, seed=stable_seed(split_seed, "ctrl", r))["bacc_mean"])
        if cc.get("ungrouped_diagnostic", False):
            ctrl_ung.append(evaluate(X, yc, groups, cfg, seed=stable_seed(split_seed, "ctrl_ung", r),
                                     mode="stratified")["bacc_mean"])
    res["control_bacc_mean"], res["control_bacc_sd"] = _summ([c for c in ctrl if np.isfinite(c)])
    res["selectivity"] = res["bacc_mean"] - res["control_bacc_mean"]
    if cc.get("ungrouped_diagnostic", False):
        res["control_ungrouped_bacc"] = _summ([c for c in ctrl_ung if np.isfinite(c)])[0]
    return res


# ------------------------------------------------------------ 50/50 rerun -----
def balanced_subsample(y, rng: np.random.Generator) -> np.ndarray:
    y = np.asarray(y)
    i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    m = min(len(i0), len(i1))
    return np.sort(np.concatenate([rng.choice(i0, m, replace=False), rng.choice(i1, m, replace=False)]))


def run_balanced(X, y, groups, cfg: dict, seed: int) -> dict:
    out = []
    for r in range(int(cfg["balanced_check"]["n_repeats"])):
        idx = balanced_subsample(y, np.random.default_rng(stable_seed(seed, "down", r)))
        out.append(evaluate(np.asarray(X)[idx], np.asarray(y)[idx], np.asarray(groups)[idx], cfg,
                            seed=stable_seed(seed, "down_split", r)))
    df = pd.DataFrame(out)
    return {"bacc_mean": df.bacc_mean.mean(), "bacc_sd_across_repeats": df.bacc_mean.std(ddof=1),
            "auc_mean": df.auc_mean.mean(), "n_per_sense": int(min(np.bincount(np.asarray(y)))),
            "n_repeats": len(df)}


# ----------------------------------------------------------------- pair probe --
def _pairs_within(idx, groups, exclude_same_article):
    if len(idx) < 2:
        return np.empty((0, 2), int)
    a, b = np.triu_indices(len(idx), k=1)
    P = np.stack([idx[a], idx[b]], 1)
    if exclude_same_article:
        P = P[groups[P[:, 0]] != groups[P[:, 1]]]
    return P


def _pairs_between(i0, i1, groups, exclude_same_article):
    if len(i0) == 0 or len(i1) == 0:
        return np.empty((0, 2), int)
    P = np.stack(np.meshgrid(i0, i1, indexing="ij"), -1).reshape(-1, 2)
    if exclude_same_article:
        P = P[groups[P[:, 0]] != groups[P[:, 1]]]
    return P


def _take(P, n, rng):
    if n <= 0 or len(P) == 0:
        return np.empty((0, 2), int)
    return P[np.sort(rng.choice(len(P), size=min(n, len(P)), replace=False))]


def sample_pairs(words_col, y, groups, words, cfg: dict, seed: int) -> pd.DataFrame:
    """Sentence pairs per word with a fixed seed. Two pair types, equal counts per word:
    same-sense (split evenly between the word's two senses where possible) and
    different-sense. Sentences are capped at max_per_sense per sense first.
    Columns: i, j (row positions), word, same (1/0), pair_type."""
    pc = cfg["pair_probe"]
    words_col, y, groups = np.asarray(words_col), np.asarray(y), np.asarray(groups)
    excl = bool(pc["exclude_same_article"])
    rows = []
    for w in words:
        rng = np.random.default_rng(stable_seed(seed, "pairs", w))
        idx = np.flatnonzero(words_col == w)
        i0, i1 = idx[y[idx] == 0], idx[y[idx] == 1]
        cap = int(pc["max_per_sense"])
        i0 = np.sort(rng.choice(i0, min(cap, len(i0)), replace=False))
        i1 = np.sort(rng.choice(i1, min(cap, len(i1)), replace=False))
        s0, s1 = _pairs_within(i0, groups, excl), _pairs_within(i1, groups, excl)
        d = _pairs_between(i0, i1, groups, excl)
        n = min(int(pc["pairs_per_type"]), len(s0) + len(s1), len(d))
        if n == 0:
            continue
        n0 = min(len(s0), (n + 1) // 2)
        n1 = min(len(s1), n - n0)
        n0 = min(len(s0), n - n1)          # top up from sense 0 if sense 1 ran short
        for P, same, typ in ((_take(s0, n0, rng), 1, "same_s0"), (_take(s1, n1, rng), 1, "same_s1"),
                             (_take(d, n, rng), 0, "different")):
            for i, j in P:
                rows.append((int(i), int(j), w, same, typ))
    return pd.DataFrame(rows, columns=["i", "j", "word", "same", "pair_type"])


def pair_features(X, i, j) -> np.ndarray:
    Xi, Xj = np.asarray(X[i], np.float32), np.asarray(X[j], np.float32)
    return np.hstack([np.abs(Xi - Xj), Xi * Xj])


def pair_loho_one(F, same, pair_words, held_out: str, cfg: dict, seed: int) -> dict:
    """Train on every word except `held_out`, test on it. C by leave-words-out inner CV."""
    te = pair_words == held_out
    tr = ~te
    yte = same[te]
    if len(np.unique(yte)) < 2 or tr.sum() == 0:
        return {"bacc": np.nan, "auc": np.nan, "n_test_pairs": int(te.sum()), "C": np.nan}
    sub = dict(cfg)
    sub["cv"] = dict(cfg["cv"], inner_folds=cfg["pair_probe"]["inner_folds"])
    score, pred, C = fit_predict(F[tr], same[tr], pair_words[tr], F[te], sub, seed=seed, inner_mode="group")
    return {"bacc": balanced_accuracy_score(yte, pred), "auc": roc_auc_score(yte, score),
            "n_test_pairs": int(te.sum()), "n_train_pairs": int(tr.sum()), "C": C}
