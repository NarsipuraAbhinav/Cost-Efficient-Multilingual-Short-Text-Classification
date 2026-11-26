"""Phase 2 (contribution): confidence-aware / learned per-example routing, fusion, validation-based tiering.
    python phase2.py --ds sib200
Router is trained on the VALIDATION split only; all numbers are reported on TEST.
"""
import argparse
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import DATASETS, RESULTS
from evaluate import macro_f1, mcnemar
import route as R
_trapz = getattr(np, "trapezoid", None) or np.trapz
import store


def run(ds):
    spec = DATASETS[ds]
    K, tiers, langs = len(spec["labels"]), spec["tiers"], list(spec["langs"])
    Fv, Ft = store.load(ds, "validation"), store.load(ds, "test")
    lat = Ft["lat"]
    y, lang, N = Ft["y"], Ft["lang"], len(Ft["y"])
    pm, pt = Ft["sim_m"].argmax(1), Ft["sim_t"].argmax(1)
    pmv, ptv = Fv["sim_m"].argmax(1), Fv["sim_t"].argmax(1)
    delta_v = (ptv == Fv["y"]).astype(int) - (pmv == Fv["y"]).astype(int)
    fracs = np.linspace(0, 1, 41)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ---- static references (paper tiers) ----
    stat = {}
    for cfg in ["R0", "R1", "R2", "R3"]:
        m = R.static_mask(lang, tiers, cfg)
        p = R.combine(pm, pt, m)
        stat[cfg] = dict(frac=m.mean(), f1=macro_f1(y, p, K), cost=R.static_cost(m, lang, lat))
    best_cfg = max(stat, key=lambda c: stat[c]["f1"])
    print(f"best static config: {best_cfg} F1={stat[best_cfg]['f1']:.4f} frac={stat[best_cfg]['frac']:.3f}")

    # ---- rankers ----
    rankers = {
        "random": None,
        "conf: margin": R.rank_margin(Ft["sim_m"]),
        "conf: top-1 cosine": R.rank_top1(Ft["sim_m"]),
        "conf: entropy": R.rank_entropy(Ft["sim_m"]),
    }
    Xv_l = R.router_features(Fv["sim_m"], Fv["tlen"], Fv["lang"], langs, use_lang=True)
    Xt_l = R.router_features(Ft["sim_m"], Ft["tlen"], Ft["lang"], langs, use_lang=True)
    Xv_n = R.router_features(Fv["sim_m"], Fv["tlen"], Fv["lang"], langs, use_lang=False)
    Xt_n = R.router_features(Ft["sim_m"], Ft["tlen"], Ft["lang"], langs, use_lang=False)
    rankers["learned LR (no lang)"] = R.fit_learned_router(Xv_n, delta_v, "lr")(Xt_n)
    rankers["learned LR (+lang)"] = R.fit_learned_router(Xv_l, delta_v, "lr")(Xt_l)
    rankers["learned GBM (+lang)"] = R.fit_learned_router(Xv_l, delta_v, "gbm")(Xt_l)
    rankers["oracle (upper bound)"] = R.rank_oracle(y, pm, pt)

    curves = {}
    for name, rk in rankers.items():
        if rk is None:
            rs = [R.sweep(np.random.default_rng(s).random(N), pm, pt, y, K, lang, lat, fracs) for s in range(5)]
            curves[name] = np.mean(rs, 0)
        else:
            curves[name] = R.sweep(rk, pm, pt, y, K, lang, lat, fracs)

    # ---- summary at matched budgets ----
    rows = []
    for name, c in curves.items():
        at = lambda f: c[np.argmin(np.abs(c[:, 0] - f))]
        reach = c[c[:, 1] >= stat["R3"]["f1"] - 1e-9]
        row = {"policy": name}
        for cfg in ("R1", "R2"):  # matched-budget columns (R3 = 100% is degenerate: nothing to choose)
            row[f"F1 @ {cfg} budget ({stat[cfg]['frac']:.0%})"] = at(stat[cfg]["frac"])[1]
        row.update({"F1 @ 25%": at(0.25)[1], "F1 @ 50%": at(0.5)[1], "F1 @ 100%": at(1.0)[1],
                    "min frac to match R3": float(reach[0, 0]) if len(reach) else np.nan,
                    "mean F1 over budgets (AUC)": float(_trapz(c[:, 1], c[:, 0]))})
        rows.append(row)
    print("static F1: " + ", ".join(f"{c}={stat[c]['f1']:.4f}@{stat[c]['frac']:.0%}" for c in stat))
    pol = pd.DataFrame(rows).sort_values("mean F1 over budgets (AUC)", ascending=False)
    pol.to_csv(RESULTS / f"{ds}_phase2_policies.csv", index=False)
    print(f"\n== {ds}: policies (test) ==\n{pol.round(4).to_string(index=False)}")

    # ---- significance: routers vs the static config with the SAME translation budget ----
    for cfg in ("R1", "R2"):
        k = int(round(stat[cfg]["frac"] * N))
        pb = R.combine(pm, pt, R.static_mask(lang, tiers, cfg))
        for name in ["learned GBM (+lang)", "learned LR (+lang)", "learned LR (no lang)", "conf: margin"]:
            mask = np.zeros(N, bool); mask[np.argsort(-rankers[name], kind="stable")[:k]] = True
            pr = R.combine(pm, pt, mask)
            fx, rg, p = mcnemar(y, pb, pr)
            print(f"{name} vs {cfg} at same budget ({stat[cfg]['frac']:.0%}): F1 {macro_f1(y, pr, K):.4f} vs "
                  f"{stat[cfg]['f1']:.4f}; fixed={fx} regressed={rg} McNemar p={p:.4g}")

    # ---- fusion ----
    T, w = R.tune_fusion(Fv, K)
    pf = R.fuse(Ft["sim_m"], Ft["sim_t"], T, w)
    print(f"\nfusion (T={T}, w={w}, tuned on val; runs BOTH paths on every example): "
          f"test F1={macro_f1(y, pf, K):.4f}")

    # ---- validation-based tiering vs the paper's hand-made tiers ----
    auto = R.auto_tiers(Fv, K)
    vg = R.val_gain_langs(Fv, K)
    trow = []
    for tname, tt in [("paper (hand-made)", tiers), ("auto (val F1 rank)", auto)]:
        for cfg in ["R1", "R2"]:
            m = R.static_mask(lang, tt, cfg)
            trow.append(dict(tiering=tname, cfg=cfg, low=",".join(tt["low"]),
                             f1=macro_f1(y, R.combine(pm, pt, m), K), frac=m.mean(),
                             cost=R.static_cost(m, lang, lat)))
    m = np.isin(lang, vg)
    trow.append(dict(tiering="val-gain rule (translate if val ΔF1>0)", cfg="-", low=",".join(vg),
                     f1=macro_f1(y, R.combine(pm, pt, m), K), frac=m.mean(), cost=R.static_cost(m, lang, lat)))
    tdf = pd.DataFrame(trow)
    tdf.to_csv(RESULTS / f"{ds}_phase2_tiering.csv", index=False)
    print(f"\n== {ds}: tiering ==\n{tdf.round(4).to_string(index=False)}")

    # ---- Pareto plot ----
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for j, xkey, xl in [(0, 0, "fraction of examples translated"), (1, 3, "mean latency per example (s)")]:
        for name, c in curves.items():
            ls = "--" if name in ("random", "oracle (upper bound)") else "-"
            ax[j].plot(c[:, xkey], c[:, 1], ls, label=name, lw=1.6)
        for cfg, s in stat.items():
            ax[j].scatter(s["frac"] if j == 0 else s["cost"], s["f1"], marker="s", s=60, c="k", zorder=5)
            ax[j].annotate(cfg, (s["frac"] if j == 0 else s["cost"], s["f1"]), textcoords="offset points", xytext=(4, 4))
        ax[j].scatter(1.0 if j == 0 else R.cascade_cost(np.ones(N, bool), lang, lat),
                      macro_f1(y, pf, K), marker="*", s=150, c="r", zorder=5, label="score fusion")
        ax[j].set_xlabel(xl); ax[j].set_ylabel("Macro-F1"); ax[j].grid(alpha=.3)
    ax[0].legend(fontsize=7); fig.suptitle(f"{ds}: quality vs translation budget (test)")
    fig.tight_layout(); fig.savefig(RESULTS / f"{ds}_pareto.png", dpi=150)
    print(f"saved {RESULTS / f'{ds}_pareto.png'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=list(DATASETS))
    run(ap.parse_args().ds)