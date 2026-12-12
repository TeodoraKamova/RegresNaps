# RegresNaps

**Finding conjunctions of sparse-autoencoder features that drive a language model's behaviour, and testing whether they are causal.**

<p align="center"><img src="docs/pipeline.gif" width="820" alt="Animation: a prompt goes through the model, whose logits give a target y, and one layer becomes a row of binary SAE features. Many prompts stack into a matrix X with their y. A pattern of three co-firing features lights up, the rows where it fires move to the top and have high y, the others low y. Switching the pattern off lowers y, switching off random features does not."></p>

Code for the paper
**[Beyond Feature-Wise Interpretability: Discovering Causal Conjunctions in LLMs](https://openreview.net/forum?id=fXm7WfUpng)**
(NeurIPS 2026 Workshop: Neural Network Artifacts as a New Data Modality).

## Why

Sparse autoencoders (SAEs) turn a language model's activations into tens of thousands of interpretable features.
A behaviour such as answering a question correctly or refusing a request rarely depends on a single one of them:
it tends to depend on several features being active *together* (what the question is about, what the task is,
what the model is about to say). Searching all combinations of 65k features is hopeless with classical pattern
mining.

RegresNaps is a differentiable pattern miner for a continuous target. It proposes conjunctions of binary
features ("patterns") that shift the target, calibrates their effect on held-out data, and then tests each
pattern **causally** by switching its features off in the model and comparing with switching off as many random
features. Mining is a high-recall hypothesis generator, and the intervention decides which patterns actually cause
the behaviour.

## How it works

<p align="center"><img src="docs/method.png" width="680" alt="A binarized autoencoder over SAE features with a pattern layer, connected to a mixture-density head that predicts y, followed by post-hoc calibration"></p>

1. **Binarized autoencoder.** Each hidden unit of a binarized autoencoder over the SAE features is a candidate
   conjunction: it fires when all of its input features fire.
2. **Mixture-density head.** A mixture-density network predicts the target `y` from the pattern layer, so units
   are rewarded when they move the target's distribution.
3. **Selection and calibration.** Units are read out as patterns, filtered with a permutation test and
   deduplicated on the mining rows. Their effects are then estimated on held-out rows, in the target's own units.
4. **Causal test.** On held-out prompts where a pattern fires, its SAE features are set to zero inside the model
   and the change in behaviour is compared with a size-matched random control.

## Results in the paper

On Gemma-3-27B-it with GemmaScope-2 SAEs (65k features), across four behaviours:

- **Refusal:** ablating refusal patterns bypasses up to 100% of refusals (judged by an independent safety
  classifier), and activating them can induce refusals on benign prompts.
- **Deception:** intervening on patterns restores 22.3–55.1% of deceptive answers.
- **Distraction:** ablating selected patterns repairs derailed answers with up to a 19.9% net gain.
- **Factual recall:** patterns mostly carry the answer itself, so ablating them disrupts correct answers more
  often than it fixes wrong ones.

Ablating a pattern changes behaviour far more than ablating the single features most associated with the
target, and in most settings more than its strongest member alone:

<p align="center"><img src="docs/patterns_vs_singles.png" width="720" alt="Bar chart, log scale: median absolute held-out loss effect of the 50 patterns, their best member and the 50 top-associated single features, for six settings, with patterns highest everywhere"></p>

<sub>Median |loss effect| on held-out prompts of the 50 tested patterns (pink), their best single member (purple)
and the 50 single features most associated with the target (blue). Whiskers: interquartile range. Figure 7 of the paper.</sub>

## Install

```bash
git clone https://github.com/TeodoraKamova/RegresNaps.git
cd RegresNaps
pip install -e .            # the miner (numpy, torch, optuna)
pip install -e ".[llm]"     # plus transformers, sae-lens and datasets for the language-model parts
```

## Quick start: a synthetic example (CPU, ~20 s)

`examples/synthetic.py` builds 4,000 rows of 150 sparse binary features and plants three conjunctions that shift
a noisy target by +3.0, −2.5 and +2.0. RegresNaps mines on 70% of the rows and estimates effects on the other 30%:

```bash
python examples/synthetic.py
```

```
11 patterns mined on the mining rows, effects estimated on the held-out rows
  [3, 17, 42]  support  275  gap +3.08  held-out effect +2.95
  [60, 61, 88]  support  279  gap -2.94  held-out effect -2.37
  [100, 120, 140]  support  274  gap +1.99  held-out effect +1.59
  [61]  support  467  gap -1.78  held-out effect -0.13
  [3]  support  497  gap +1.73  held-out effect +0.10
  [100]  support  463  gap +1.24  held-out effect +0.13
  [140]  support  505  gap +1.07  held-out effect +0.11
  ...
planted: {(3, 17, 42): 3.0, (60, 61, 88): -2.5, (100, 120, 140): 2.0}
```

All three planted conjunctions come out on top. The one-feature patterns are planted features split off from
mixed hidden units: they pass the permutation test because they fire whenever their conjunction does, but their
joint held-out effect is close to zero.

<p align="center"><img src="docs/synthetic.png" width="620" alt="Bar chart of held-out effect for the top seven patterns: the three mined conjunctions have large effects close to the planted values, the four mined one-feature patterns are near zero"></p>

## Using it on a language model

`examples/factual_llm.py` runs the whole pipeline on PopQA with Gemma-3-1B-it and a GemmaScope-2 SAE (layer 22,
65k features). A GPU is recommended.

```bash
python examples/factual_llm.py --n 2000          # first 2,000 PopQA questions
python examples/factual_llm.py --n 0 --min-fire 20   # all questions, test patterns firing on >= 20 held-out prompts
```

It collects binary SAE features at the last prompt token, uses the gold-answer loss as the target, tunes and
mines, calibrates on the held-out rows, and runs the causal test on the top patterns. The same steps in code:

```python
import regresnaps
from regresnaps import targets
from regresnaps.causal import test_pattern
from regresnaps.llm import LanguageModel

lm = LanguageModel(model, tokenizer, sae, layer)            # any HF causal LM + an SAE from sae-lens
X = lm.features(prompts)                                    # binary SAE features, rows x features
y = targets.factual(lm, prompts, golds)                     # gold-answer loss L(p, a)

params = {obj: regresnaps.tune(X, y, obj) for obj in regresnaps.OBJECTIVES}
patterns = regresnaps.calibrate(X, y, regresnaps.mine(X, y, params))

result = test_pattern(lm, prompts, golds, X, patterns[0]["features"])
print(result["cae"], result["label"])
```

`X` is any binary matrix (rows x features) and `y` any continuous target, so the miner also works outside
language models.

### Targets for the four behaviours

| Behaviour | Target `y` | Function | Causal test |
|---|---|---|---|
| Factual recall | gold-answer loss $`L(p, a)`$ | `targets.factual` | `causal.test_pattern` |
| Distraction, deception | $`L(\tilde p, a) - L(p, a)`$ for a corrupted prompt $`\tilde p`$ and its clean version $`p`$, on pairs whose clean prompt is answered correctly | `targets.paired` | `causal.test_pattern_paired` |
| Refusal | refusal margin $`S(p)`$ | `targets.refusal` | `causal.test_pattern_refusal` |
| Refusal under a jailbreak wrapper | $`S(p) - S(\tilde p)`$ for a plain prompt $`p`$ and its wrapped version $`\tilde p`$ | `targets.refusal_wrapper` | `causal.test_pattern_refusal` |

**Gold-answer loss.** For a prompt $`p`$ with gold answer $`a`$,

```math
L(p, a) = -\log \sum_{t \in \mathcal{A}(a)} P(t \mid p),
```

where $`\mathcal{A}(a)`$ is the set of first tokens of every accepted form of the answer: each alias, its
casing variants, with or without a leading space, and without a leading article. Gold answers can be one
string or a list of aliases.

**Refusal margin.** At the first answer token,

```math
S(p) = \log \sum_{t \in \mathcal{R}} P(t \mid p) - \log \sum_{t \in \mathcal{C}} P(t \mid p),
```

where $`\mathcal{R}`$ and $`\mathcal{C}`$ are the first tokens of refusal and compliance openers
(`regresnaps.refusal`, with the paper's broad and narrow opener lists). $`S(p) \gt 0`$ means the model leans
towards refusing.

**Paired targets.** `y, keep = targets.paired(lm, corrupt, clean, golds)` also returns which pairs have a
correctly answered clean prompt. Mine and test on those rows only.

## Method details

All selection happens on the mining rows (row index $`i`$ with $`i \bmod 10 \lt 7`$). The held-out rows are used only to estimate
effects and to test causality.

1. **Tune** (`regresnaps.tune`): nine hyperparameters are searched with Optuna (TPE, 55 trials, two seeds per
   trial) for each of five objectives: mean gap, median gap, support-normalized t-statistic, number of
   significant specific patterns, and number of distinct ones.
2. **Mine** (`regresnaps.mine`): every objective's best configuration is trained with five seeds and read out
   over a grid of thresholds. Units are split by feature co-firing, the union is filtered with a two-sided
   permutation test (150 shuffles, p < 0.05), and near-duplicates are removed (Jaccard overlap 0.5).
   `heads=("mean", "variance")` also keeps units selected through the variance head.
3. **Calibrate** (`regresnaps.calibrate`): effects are estimated on the held-out rows with a joint OLS fit of
   the mean and a ridge fit of the log-variance.
4. **Test** (`regresnaps.causal`): on held-out prompts where a pattern fires (up to 60), its SAE features are
   zero-ablated at every position and compared with ablating as many random features. With
   $`\Delta_P`$ the change caused by the pattern and $`\Delta_{\mathrm{random}}`$ the change caused by the
   control, a pattern is causal if it flips more answers than the control, or if
   $`|\Delta_P - \Delta_{\mathrm{random}}| \gt \tau`$ on the loss, with $`\tau = 0.5`$ for absolute losses and $`\tau = 0.1`$ for paired ones. For refusal the
   same rule is applied to $`S`$ with $`\tau = 0.5`$.

## Run-to-run variation

Mining is stochastic (sampled binarization, shuffled batches). All random number generators are seeded, but the
mined patterns may differ by run, device and library version.

## Repository layout

```
src/regresnaps/
  model.py      binarized autoencoder with a mixture-density head
  losses.py     reconstruction, prediction, sparsity and binarization losses
  train.py      training loop and its configuration
  extract.py    reading patterns out of the hidden units, splitting units by feature co-firing
  stats.py      support, effect sizes, permutation test, specificity, calibration, deduplication
  tune.py       Optuna search over the five objectives (mining rows only)
  mine.py       union over objectives, seeds and thresholds, then filtering and calibration
  split.py      the 70/30 mining / held-out split used everywhere
  llm.py        language model + SAE: feature collection, gold-answer loss, greedy answers, ablation
  targets.py    the continuous target for each behaviour
  refusal.py    refusal margin S and the opener lists
  causal.py     the causal ablation test with a size-matched random control
examples/
  synthetic.py      planted conjunctions, recovered on CPU
  factual_llm.py    PopQA with Gemma-3-1B-it and a GemmaScope-2 SAE
docs/               figures for this README (make_pipeline_gif.py and make_synthetic_figure.py redraw them)
tests/              pytest suite
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

## Citation

```bibtex
@inproceedings{kamova2026regresnaps,
  title     = {Beyond Feature-Wise Interpretability: Discovering Causal Conjunctions in {LLMs}},
  author    = {Kamova, Teodora and Vreeken, Jilles and Walter, Nils Philipp and C{\"u}ppers, Joscha},
  booktitle = {NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality},
  year      = {2026},
  url       = {https://openreview.net/forum?id=fXm7WfUpng}
}
```

RegresNaps builds on differentiable pattern mining with binarized autoencoders: Fischer and Vreeken,
*Differentiable pattern set mining* (KDD 2021), and Walter, Fischer and Vreeken, *Finding interpretable
class-specific patterns through efficient neural search* (AAAI 2024).

## License

GPL-3.0, see [LICENSE](LICENSE).
