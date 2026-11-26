"""Local translation to English: OPUS-MT where available, NLLB-600M fallback. Disk-cached."""
import json, time
from config import CACHE, DATASETS, NLLB_MODEL


class Translator:
    def __init__(self, ds, device="cpu", batch_size=16):
        self.ds, self.dev, self.bs = ds, device, batch_size
        self.langs = DATASETS[ds]["langs"]
        self._opus, self._nllb = {}, None
        (CACHE / "translations").mkdir(parents=True, exist_ok=True)

    def _file(self, lang):
        return CACHE / "translations" / f"{self.ds}_{lang}.json"

    def _get_opus(self, code):
        if code not in self._opus:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            name = f"Helsinki-NLP/opus-mt-{code}-en"
            try:
                tok = AutoTokenizer.from_pretrained(name)
                m = AutoModelForSeq2SeqLM.from_pretrained(name).to(self.dev).eval()
                self._opus[code] = (tok, m)
            except Exception as e:
                print(f"[translate] OPUS-MT {name} unavailable ({e!r}); falling back to NLLB")
                self._opus[code] = None
        return self._opus[code]

    def _get_nllb(self):
        if self._nllb is None:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            tok = AutoTokenizer.from_pretrained(NLLB_MODEL)
            m = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL).to(self.dev).eval()
            self._nllb = (tok, m)
        return self._nllb

    def _gen(self, tok, model, batch, **kw):
        import torch
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(self.dev)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=128, **kw)
        return tok.batch_decode(out, skip_special_tokens=True)

    def translate(self, lang, texts):
        """Returns (translations aligned with texts, mean seconds per example)."""
        f = self._file(lang)
        cache = {"backend": None, "n": 0, "sec": 0.0, "map": {}}
        if f.exists():
            try:
                cache = json.loads(f.read_text(encoding="utf-8"))
            except Exception as e:  # empty/corrupt file from an interrupted run
                print(f"[translate] ignoring unreadable cache {f.name} ({e!r})")
        todo = [t for t in dict.fromkeys(texts) if t not in cache["map"]]
        if todo:
            spec = self.langs[lang]
            opus = self._get_opus(spec["opus"]) if spec["opus"] else None
            todo.sort(key=len)
            t0, nb = time.perf_counter(), 0
            if opus:
                tok, m = opus
                cache["backend"] = "opus-mt"
                run = lambda b: self._gen(tok, m, b)
            else:
                tok, m = self._get_nllb()
                tok.src_lang = spec["nllb"]
                cache["backend"] = "nllb"
                bos = tok.convert_tokens_to_ids("eng_Latn")
                run = lambda b: self._gen(tok, m, b, forced_bos_token_id=bos, num_beams=1)
            for i in range(0, len(todo), self.bs):
                b = todo[i:i + self.bs]
                for s, t in zip(b, run(b)):
                    cache["map"][s] = t
                nb += 1
                if nb % 20 == 0:
                    print(f"[translate] {self.ds}/{lang}: {i + len(b)}/{len(todo)}", flush=True)
                    f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            cache["n"] += len(todo)
            cache["sec"] += time.perf_counter() - t0
            f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        return [cache["map"][t] for t in texts], cache["sec"] / max(cache["n"], 1)