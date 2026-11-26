# Selective-translation routing for multilingual short-text classification

Replication of "A Cost-Efficient Routing Pipeline for Multilingual Short-Text Classification Using Small Language Models"
(Ben Saad & Madiouni, ACIT 2026) plus an extension: **per-example, confidence-aware / learned routing**.

## Pipeline
```
features.py  (slow, once)   translate + embed -> cache/features/{ds}_{split}.npz   (sim matrices for BOTH paths)
phase1.py    (seconds)      R0-R3, tier tables, per-language deltas, McNemar + bootstrap CIs
phase2.py    (seconds)      our contribution: rank examples by "should we translate?" and sweep the budget
test_synthetic.py           smoke test with fake features (no internet/models needed)
```
Everything after `features.py` is offline, so thresholds / routers / ablations are free to iterate on.

## Run
```bash
pip install -r requirements.txt
python test_synthetic.py                                  # sanity check the code first

# SIB-200: 15 langs x (99 val + 204 test) - about 1 h on a laptop CPU
python features.py --ds sib200 --splits validation test
# MASSIVE: full test is 44,610 examples -> several hours (NLLB langs dominate). Start small:
python features.py --ds massive --splits validation test --limit_val 300 --limit_test 300
# then the full paper-scale run overnight:  --limit_val 500   (no --limit_test)

python phase1.py --ds sib200 ; python phase1.py --ds massive
python phase2.py --ds sib200 ; python phase2.py --ds massive
```
Outputs: `results/*.csv`, `results/{ds}_pareto.png`. Translations are cached in `cache/translations/` and resumable.

## Contribution (phase 2)
1. **Cascade router**: run the cheap multilingual path first; translate only the examples a *ranker* flags.
   Rankers: low margin / low top-1 cosine / high entropy (no training), and **learned** routers (logistic regression,
   gradient boosting) trained on the validation split to predict `delta = correct(translate) - correct(multilingual)`
   from features computed *before* translating (top-1, margin, entropy, std, text length, +/- language one-hot).
2. **Budget sweep / Pareto**: Macro-F1 vs fraction translated and vs latency, with random and oracle bounds, and
   R0-R3 as reference points. Matched-budget comparison against the best static config + McNemar.
3. **Validation-based tiering** (paper chose tiers after looking at test scores) and a "val-gain" rule.
4. **Score fusion** (always run both paths, average log-softmax) as an extra baseline.

## Notes / assumptions to state in your report
- Macro-F1 is pooled over examples (labels = union of true/predicted), tier F1 pooled within the tier. The paper does not
  spell this out, so small differences from its tables are expected.
- Translation latency here is **batched** amortised time per example; the paper's latency may be single-request.
  Re-run with `--translate_bs 1` on a subset for single-request numbers.
- OPUS-MT zh/ja/ar etc. are used where the checkpoint exists; otherwise the code falls back to NLLB (logged).
- MASSIVE label descriptions are our own wording (paper does not release theirs) - report this.
- `datasets>=4` removed script loaders; `data.py` falls back to the parquet conversion branch if direct loading fails.
