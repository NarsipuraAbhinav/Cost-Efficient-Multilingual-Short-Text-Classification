"""Save/load per-example similarity features (the only thing phase 1 / 2 need)."""
import json
import numpy as np
from config import CACHE


def paths(ds, split):
    d = CACHE / "features"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ds}_{split}.npz", d / f"{ds}_{split}_lat.json"


def save(ds, split, sim_m, sim_t, y, lang, tlen, lat):
    npz, js = paths(ds, split)
    np.savez_compressed(npz, sim_m=sim_m.astype(np.float32), sim_t=sim_t.astype(np.float32),
                        y=np.asarray(y), lang=np.asarray(lang), tlen=np.asarray(tlen))
    js.write_text(json.dumps(lat, indent=1), encoding="utf-8")


def load(ds, split):
    npz, js = paths(ds, split)
    z = np.load(npz, allow_pickle=False)
    F = {k: z[k] for k in z.files}
    F["lat"] = json.loads(js.read_text(encoding="utf-8"))
    return F