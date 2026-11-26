"""Routing policies: static tier routers (R0-R3), confidence rankers, learned routers, fusion, auto-tiering."""
import numpy as np
from evaluate import macro_f1


def softmax(s, T):
    z = s / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# ---------- static routers (paper) ----------
def static_langs(tiers, cfg):
    return {"R0": [], "R1": tiers["low"], "R2": tiers["mid"] + tiers["low"],
            "R3": tiers["high"] + tiers["mid"] + tiers["low"]}[cfg]


def static_mask(lang, tiers, cfg):
    return np.isin(lang, static_langs(tiers, cfg))


def static_cost(mask, lang, lat):
    """Translated examples skip the multilingual path (paper's setup)."""
    c = np.empty(len(lang))
    for l, v in lat.items():
        m = lang == l
        c[m] = np.where(mask[m], v["translate"] + v["embed_en"], v["multi"])
    return float(c.mean())


def cascade_cost(mask, lang, lat):
    """Per-example routers must run the multilingual path first, then (maybe) translate+re-embed."""
    c = np.empty(len(lang))
    for l, v in lat.items():
        m = lang == l
        c[m] = v["multi"] + np.where(mask[m], v["translate"] + v["embed_en"], 0.0)
    return float(c.mean())


def combine(pm, pt, mask):
    return np.where(mask, pt, pm)


# ---------- per-example features available BEFORE translating ----------
def router_features(sim_m, tlen, lang, lang_list, T=0.05, use_lang=True):
    s = np.sort(sim_m, 1)[:, ::-1]
    p = softmax(sim_m, T)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    cols = [s[:, 0], s[:, 0] - s[:, 1], ent, sim_m.std(1), np.log1p(tlen)]
    if use_lang:
        cols += [(lang == l).astype(float) for l in lang_list]
    return np.column_stack(cols)


# ---------- ranking scores: higher = translate first ----------
def rank_margin(sim_m):
    s = np.sort(sim_m, 1)[:, ::-1]
    return -(s[:, 0] - s[:, 1])


def rank_top1(sim_m):
    return -sim_m.max(1)


def rank_entropy(sim_m, T=0.05):
    p = softmax(sim_m, T)
    return -(p * np.log(p + 1e-12)).sum(1)


def rank_oracle(y, pm, pt):
    return (pt == y).astype(float) - (pm == y).astype(float)


def fit_learned_router(Xtr, delta_tr, kind):
    """Predict delta = correct_translate - correct_multi in {-1,0,+1}. Returns callable X -> expected delta."""
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        m.fit(Xtr, delta_tr.astype(int))
        cls = m.classes_.astype(float)
        return lambda X: m.predict_proba(X) @ cls
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=200, random_state=0)
        m.fit(Xtr, delta_tr)
        return m.predict
    raise ValueError(kind)


# ---------- budget sweep ----------
def sweep(rank, pm, pt, y, K, lang, lat, fracs):
    order = np.argsort(-rank, kind="stable")
    N, rows = len(y), []
    for f in fracs:
        mask = np.zeros(N, bool)
        mask[order[:int(round(f * N))]] = True
        pred = combine(pm, pt, mask)
        rows.append((f, macro_f1(y, pred, K), float((pred == y).mean()), cascade_cost(mask, lang, lat)))
    return np.array(rows)  # cols: frac, macroF1, acc, cost


# ---------- score fusion ----------
def fuse(sim_m, sim_t, T, w):
    lm = np.log(softmax(sim_m, T) + 1e-12)
    lt = np.log(softmax(sim_t, T) + 1e-12)
    return (w * lm + (1 - w) * lt).argmax(1)


def tune_fusion(Fv, K):
    best = (-1, None)
    for T in (0.02, 0.05, 0.1):
        for w in (0.3, 0.5, 0.7):
            f = macro_f1(Fv["y"], fuse(Fv["sim_m"], Fv["sim_t"], T, w), K)
            if f > best[0]:
                best = (f, (T, w))
    return best[1]


# ---------- validation-based tiering (fixes test-set peeking in the paper) ----------
def per_lang_f1(F, K, which):
    out = {}
    for l in np.unique(F["lang"]):
        m = F["lang"] == l
        out[l] = macro_f1(F["y"][m], F[which][m].argmax(1), K)
    return out


def auto_tiers(Fv, K, k=5):
    f = per_lang_f1(Fv, K, "sim_m")
    order = sorted(f, key=f.get)  # weakest first
    return {"low": order[:k], "mid": order[k:-k], "high": order[-k:]}


def val_gain_langs(Fv, K, margin=0.0):
    fm, ft = per_lang_f1(Fv, K, "sim_m"), per_lang_f1(Fv, K, "sim_t")
    return [l for l in fm if ft[l] - fm[l] > margin]
