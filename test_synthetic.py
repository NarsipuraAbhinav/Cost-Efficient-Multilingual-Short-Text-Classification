"""Smoke test with fake similarity features (no models / internet needed):  python test_synthetic.py"""
import os, tempfile
tmp = tempfile.mkdtemp()
os.environ["ROUTING_CACHE"], os.environ["ROUTING_RESULTS"] = tmp + "/cache", tmp + "/results"
import numpy as np
from config import DATASETS
import store, phase1, phase2

rng = np.random.default_rng(0)
for ds, spec in DATASETS.items():
    K, low = len(spec["labels"]), set(spec["tiers"]["low"])
    for split, n in [("validation", 150), ("test", 300)]:
        Sm, St, Y, LG, TL, lat = [], [], [], [], [], {}
        for l in spec["langs"]:
            y = rng.integers(0, K, n)
            sm_sig = 0.25 if l in low else 0.6
            st_sig = 0.5 if l != "en" else 0.6
            sm = rng.normal(0.3, 0.12, (n, K)); sm[np.arange(n), y] += sm_sig * rng.random(n)
            st = rng.normal(0.3, 0.12, (n, K)); st[np.arange(n), y] += st_sig * rng.random(n)
            Sm.append(sm); St.append(st); Y.append(y); LG += [l] * n; TL.append(rng.integers(10, 120, n))
            lat[l] = dict(multi=0.003, embed_en=0.002, translate=0.0 if l == "en" else 0.2)
        store.save(ds, split, np.vstack(Sm), np.vstack(St), np.concatenate(Y), LG, np.concatenate(TL), lat)
    phase1.run(ds); phase2.run(ds)
print("\nSMOKE TEST OK; outputs in", tmp)
