"""Dataset loading. Returns (texts, integer labels) for one language / split.

SIB-200 : loaded through Hugging Face `datasets`.
MASSIVE : the HF repo only ships a loading *script*, which `datasets>=4` refuses to run.
          We therefore download the official MASSIVE 1.1 release archive once, extract the
          locales we need to cache/massive/, and read the .jsonl files directly.
          (If the automatic download is blocked, see MANUAL_HELP below.)
"""
import json, random, shutil, tarfile, urllib.request
from config import CACHE, DATASETS, SIB_LABELS, MASSIVE_INTENTS, MASSIVE_LANGS

MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
MASSIVE_SPLIT = {"train": "train", "validation": "dev", "test": "test"}
MANUAL_HELP = (
    "Automatic MASSIVE download failed. Download this file in your browser:\n  " + MASSIVE_URL +
    "\nand save it as:\n  {dst}\nthen run the command again.")


def _massive_dir():
    d = CACHE / "massive"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_massive():
    """Download the archive (once) and extract the needed locale files (once)."""
    d = _massive_dir()
    needed = {v["cfg"] for v in MASSIVE_LANGS.values()}
    if all((d / f"{c}.jsonl").exists() for c in needed):
        return d
    tgz = d / "amazon-massive-dataset-1.1.tar.gz"
    if not tgz.exists():
        print(f"[data] downloading MASSIVE archive to {tgz} (one-time) ...", flush=True)
        part = tgz.with_suffix(".part")
        try:
            urllib.request.urlretrieve(MASSIVE_URL, part)
        except Exception as e:
            raise RuntimeError(f"{e!r}\n" + MANUAL_HELP.format(dst=tgz))
        part.rename(tgz)
    print("[data] extracting needed MASSIVE locales ...", flush=True)
    with tarfile.open(tgz) as tf:
        for m in tf:
            if not m.isfile() or not m.name.endswith(".jsonl"):
                continue
            loc = m.name.rsplit("/", 1)[-1][:-len(".jsonl")]
            if loc in needed:
                with tf.extractfile(m) as src, open(d / f"{loc}.jsonl", "wb") as dst:
                    shutil.copyfileobj(src, dst)
    missing = [c for c in needed if not (d / f"{c}.jsonl").exists()]
    if missing:
        raise RuntimeError(f"Locales not found in the MASSIVE archive: {missing}")
    return d


def _load_massive(lang, split):
    d = _ensure_massive()
    want = MASSIVE_SPLIT[split]
    texts, y = [], []
    with open(d / f"{MASSIVE_LANGS[lang]['cfg']}.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["partition"] == want:
                texts.append(r["utt"])
                y.append(MASSIVE_INTENTS.index(r["intent"]))
    return texts, y


def _load_sib(lang, split):
    from datasets import load_dataset
    d = load_dataset(DATASETS["sib200"]["hf"], DATASETS["sib200"]["langs"][lang]["cfg"], split=split)
    return list(d["text"]), [SIB_LABELS.index(c) for c in d["category"]]


def load_split(ds, lang, split, limit=None, seed=0):
    texts, y = _load_sib(lang, split) if ds == "sib200" else _load_massive(lang, split)
    if limit is not None and limit < len(texts):
        idx = list(range(len(texts)))
        random.Random(seed).shuffle(idx)
        idx = sorted(idx[:limit])
        texts, y = [texts[i] for i in idx], [y[i] for i in idx]
    return texts, y
