"""Step 1 (expensive, run once): translate, embed, and cache per-example similarity matrices.

    python features.py --ds sib200  --splits validation test
    python features.py --ds massive --splits validation test --limit_val 500
    python features.py --ds massive --splits test --limit_test 200     # quick dry-run
"""
import argparse
import numpy as np
from config import DATASETS
from data import load_split
from translate import Translator
from embed import Encoders
import store


def build(ds, split, limit, device, lat_n, tbs):
    spec = DATASETS[ds]
    enc, tr = Encoders(device), Translator(ds, device, tbs)
    Pm = enc.encode(enc.multi, spec["label_texts"])
    Pt = enc.encode(enc.en, spec["label_texts"])
    S_m, S_t, Y, LG, TL, lat = [], [], [], [], [], {}
    for lang in spec["langs"]:
        texts, y = load_split(ds, lang, split, limit)
        if lang == "en":
            trans, t_sec = texts, 0.0
        else:
            trans, t_sec = tr.translate(lang, texts)
        Em, Et = enc.encode(enc.multi, texts), enc.encode(enc.en, trans)
        S_m.append(Em @ Pm.T); S_t.append(Et @ Pt.T)
        Y += y; LG += [lang] * len(y); TL += [len(t) for t in texts]
        lat[lang] = dict(multi=enc.latency(enc.multi, texts, lat_n),
                         embed_en=enc.latency(enc.en, trans, lat_n),
                         translate=t_sec)
        print(f"[features] {ds}/{split}/{lang}: n={len(y)} lat={lat[lang]}", flush=True)
    store.save(ds, split, np.vstack(S_m), np.vstack(S_t), Y, LG, TL, lat)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=list(DATASETS))
    ap.add_argument("--splits", nargs="+", default=["validation", "test"])
    ap.add_argument("--limit_val", type=int, default=None, help="examples/lang for validation")
    ap.add_argument("--limit_test", type=int, default=None, help="examples/lang for test (paper: all)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lat_n", type=int, default=100)
    ap.add_argument("--translate_bs", type=int, default=16)
    a = ap.parse_args()
    for sp in a.splits:
        build(a.ds, sp, a.limit_val if sp == "validation" else a.limit_test, a.device, a.lat_n, a.translate_bs)
