"""Metrics: macro-F1 (union of present labels, same as sklearn default), accuracy, McNemar, bootstrap CI."""
import numpy as np
from scipy.stats import binomtest


def macro_f1(y, p, K):
    y, p = np.asarray(y), np.asarray(p)
    tp = np.bincount(y[y == p], minlength=K).astype(float)
    sup = np.bincount(y, minlength=K).astype(float)
    pred = np.bincount(p, minlength=K).astype(float)
    present = (sup + pred) > 0
    f1 = np.where(sup + pred > 0, 2 * tp / np.maximum(sup + pred, 1), 0.0)
    return float(f1[present].mean())


def accuracy(y, p):
    return float((np.asarray(y) == np.asarray(p)).mean())


def mcnemar(y, p_base, p_new):
    """Exact McNemar on paired correctness. Returns (fixed, regressed, p-value)."""
    cb, cn = np.asarray(p_base) == y, np.asarray(p_new) == y
    fixed, reg = int((~cb & cn).sum()), int((cb & ~cn).sum())
    n = fixed + reg
    return fixed, reg, (1.0 if n == 0 else float(binomtest(min(fixed, reg), n, 0.5).pvalue))


def bootstrap_delta(y, p_base, p_new, K, n_boot=500, seed=0):
    """95% bootstrap CI (over examples) of macro-F1(new) - macro-F1(base)."""
    rng = np.random.default_rng(seed)
    y, pb, pn = map(np.asarray, (y, p_base, p_new))
    N = len(y)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, N, N)
        d[i] = macro_f1(y[idx], pn[idx], K) - macro_f1(y[idx], pb[idx], K)
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
