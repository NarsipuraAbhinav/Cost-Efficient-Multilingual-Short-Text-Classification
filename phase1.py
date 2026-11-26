"""Phase 1: replicate paper tables (II-VII style) from cached features.   python phase1.py --ds sib200"""
import argparse
import numpy as np, pandas as pd
from config import DATASETS, RESULTS
from evaluate import macro_f1, accuracy, mcnemar, bootstrap_delta
from route import static_mask, combine, static_cost
import store


def run(ds, split="test"):
    spec, F = DATASETS[ds], store.load(ds, split)
    K, tiers, lat = len(spec["labels"]), spec["tiers"], F["lat"]
    y, lang = F["y"], F["lang"]
    pm, pt = F["sim_m"].argmax(1), F["sim_t"].argmax(1)
    RESULTS.mkdir(parents=True, exist_ok=True)

    # Overall sweep (Table II / IV)
    rows, preds = [], {}
    for cfg in ["R0", "R1", "R2", "R3"]:
        m = static_mask(lang, tiers, cfg)
        preds[cfg] = combine(pm, pt, m)
        rows.append(dict(config=cfg, macro_f1=macro_f1(y, preds[cfg], K), acc=accuracy(y, preds[cfg]),
                         latency_s=static_cost(m, lang, lat), frac_translated=m.mean()))
    overall = pd.DataFrame(rows)

    # Per-tier R1 vs baseline (Table III / V)
    trow = []
    for t, ls in tiers.items():
        m = np.isin(lang, ls)
        b, r1 = macro_f1(y[m], pm[m], K), macro_f1(y[m], preds["R1"][m], K)
        lb = static_cost(np.zeros(m.sum(), bool), lang[m], lat)
        lr = static_cost(np.ones(m.sum(), bool) if t == "low" else np.zeros(m.sum(), bool), lang[m], lat)
        trow.append(dict(tier=t, base_f1=b, r1_f1=r1, delta=r1 - b, base_lat=lb, r1_lat=lr))
    tier = pd.DataFrame(trow)

    # Per-language low-tier deltas (Table VII)
    prow = []
    for l in tiers["low"]:
        m = lang == l
        prow.append(dict(lang=l, base_f1=macro_f1(y[m], pm[m], K), trans_f1=macro_f1(y[m], pt[m], K),
                         delta=macro_f1(y[m], pt[m], K) - macro_f1(y[m], pm[m], K)))
    perlang = pd.DataFrame(prow)

    # Significance (Table IX/X, extended to R2/R3 and with bootstrap CIs)
    srow = []
    low = np.isin(lang, tiers["low"])
    for cfg in ["R1", "R2", "R3"]:
        for scope, m in [("low-tier", low), ("overall", np.ones(len(y), bool))]:
            fx, rg, p = mcnemar(y[m], pm[m], preds[cfg][m])
            mu, lo, hi = bootstrap_delta(y[m], pm[m], preds[cfg][m], K)
            srow.append(dict(cfg=cfg, scope=scope, d_f1=mu, ci_lo=lo, ci_hi=hi, fixed=fx, regressed=rg, p=p))
    sig = pd.DataFrame(srow)

    for name, df in [("overall", overall), ("tier_R1", tier), ("lowtier_perlang", perlang), ("significance", sig)]:
        df.to_csv(RESULTS / f"{ds}_phase1_{name}.csv", index=False)
        print(f"\n== {ds}: {name} ==\n{df.round(4).to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=list(DATASETS))
    run(ap.parse_args().ds)
