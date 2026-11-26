# Selective translation for multilingual short-text classification

This is our Machine Learning Techniques course project. We re-implemented the routing idea from Ben Saad and Madiouni, "A Cost-Efficient Routing Pipeline for Multilingual Short-Text Classification Using Small Language Models" (2026), and then tried to improve on it by deciding per example, instead of per language, whether a text is worth translating.

Nothing here is trained. Every text is turned into a sentence embedding and given the label whose English description is closest by cosine similarity.

## The idea

There are two ways to classify a text:

1. **Direct.** Embed the original text with `paraphrase-multilingual-MiniLM-L12-v2`. Fast, but weak for languages like Telugu or Amharic.
2. **Translate first.** Translate the text to English (OPUS-MT if a model exists, NLLB-200 distilled otherwise) and embed it with `paraphrase-MiniLM-L6-v2`. Better for weak languages, but translation is slow.

A router decides which path each input takes. The paper uses a fixed list of languages (R0 to R3: translate nothing, only the weakest five languages, the weakest ten, or all fifteen). We kept those as baselines and added routers that look at each example.

Datasets: SIB-200 (7 topics) and MASSIVE (60 intents), 15 languages each.

## Files

| File | What it does |
|---|---|
| `config.py` | Models, language lists, tiers, label texts |
| `data.py` | Loads SIB-200 and MASSIVE |
| `translate.py` | Translation with a cache on disk |
| `embed.py` | The two encoders and latency timing |
| `features.py` | Runs translation and embedding once and saves the similarity scores for both paths |
| `store.py` | Saves and loads those scores |
| `evaluate.py` | Macro-F1, accuracy, McNemar test, bootstrap intervals |
| `route.py` | Static routers, confidence rankers, learned routers, fusion, tiering |
| `phase1.py` | Replicates the paper's tables |
| `phase2.py` | Our extension: budget sweeps, matched-budget tests, fusion, tiering |
| `test_synthetic.py` | Quick check on fake data, no downloads needed |

The slow part is `features.py`. After it has run, `phase1.py` and `phase2.py` only read the saved scores and finish in seconds, so trying a new router or threshold costs almost nothing.

## Running it

Python 3.9 to 3.12. We used 3.11 on Windows.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt

python test_synthetic.py        # should end with SMOKE TEST OK
```

SIB-200 (about an hour on an i5 laptop CPU):

```bash
python features.py --ds sib200 --splits validation test
python phase1.py --ds sib200
python phase2.py --ds sib200
```

MASSIVE is much bigger, so it is worth trying a subset first:

```bash
python features.py --ds massive --splits validation test --limit_val 300 --limit_test 300
python phase1.py --ds massive
python phase2.py --ds massive
```

Leave out `--limit_test` to use the whole test split. That takes many hours on a CPU because five of the languages go through NLLB. If you have a CUDA GPU, add `--device cuda`.

Results go to `results/` as CSV files plus `sib200_pareto.png` and `massive_pareto.png`. Translations are cached in `cache/translations/`, so a stopped run picks up where it left off.

The first run downloads a few GB of models. The first MASSIVE run also downloads the official MASSIVE release archive once, because the Hugging Face copy only ships a loading script that recent versions of `datasets` refuse to run.

## What we added

- **Per-example routers.** The direct path runs first. We then rank inputs by how likely translation is to help and translate only the top share. The rankers are low margin, low top-1 similarity and high entropy, plus logistic regression and gradient boosting trained on the validation split. Their features come only from the direct path (top score, margin, entropy, spread, text length, optionally the language), so they are available before any translation happens.
- **Budget curves.** Macro-F1 against the fraction of inputs translated, with a random ranking and an oracle ranking as lower and upper bounds. We also compare each router with the static router that translates the same share, using McNemar's test.
- **Validation-based tiers.** The paper picked its language tiers after looking at test scores. We also try ranking languages on the validation split.
- **Score fusion.** Run both paths and combine their scores, as one more baseline.

## Results

The static routers behave like the paper's. On SIB-200, translating only the five weakest languages is best (Macro-F1 0.7378 against 0.6655 with no translation). On MASSIVE, translating everything is best (0.4232 against 0.3390). The weakest tier gains about 0.22 Macro-F1 on both datasets.

Our per-example routers beat random selection and roughly match the static routers at the same budget, but none of them beat the static routers significantly. The oracle is far above everything, so there is room for better signals. The full tables are in the report and in `results/`.

## Things to keep in mind

- Our MASSIVE Macro-F1 is about 0.04 below the paper's, while our accuracy is a bit higher. We think the cause is the label descriptions: the paper does not publish its wording, so we wrote the 60 intent descriptions ourselves in `config.py`. We have not tested this.
- If you run MASSIVE on a subset, say so when you report numbers.
- Translation time is measured in batches (16 at a time) and divided per example, so it understates the cost of translating a single request. Treat latency as a rough, relative number.
- Both datasets contain the same sentences in many languages, so the test examples are not independent and the p-values are probably a bit too optimistic.
- If you change the translation model, delete `cache/translations/` first. The cache is keyed only by the source text.