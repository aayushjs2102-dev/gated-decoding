# Visual-evidence gated contrastive decoding

Starter code for the dissertation project: apply contrastive decoding (VCD) only to tokens the image does not support.

For each token the model is about to emit, we run the model twice, once with the real image and once with a blank image, and compute

```
evidence(y) = log p(y | real image) - log p(y | blank image)
```

for the image branch's top candidate `y`. If the evidence is high, the image backs the token and decoding continues normally. If it is low, the token would come out just as easily without the image, so it is probably coming from the language prior, and the VCD correction is switched on for that step:

```
score(y) = (1 + alpha) * log p_v(y) - alpha * log p_b(y),   only over {y : p_v(y) >= beta * max p_v}
```

Unlike an entropy ("unsure") gate, this also fires on **confident** tokens that have no visual support.

## What's here

```
src/gatedvcd/
  decoding.py   one decoding loop, four modes: greedy | vcd | entropy_gate | evidence_gate
  blank.py      blank images: black, gray, noise (image space); zeros, vcd_noise (pixel tensor); text_only (no image)
  models.py     LLaVA-1.5 loader (fp16) and a two-branch wrapper with one KV cache per branch
  combined.py   combined gate: logistic score over entropy, confidence, position and multi-blank evidence; multi-branch decoding
  chair.py      CHAIR-s / CHAIR-i with COCO synonyms; keeps each object word's position for token-level analysis
  pope.py       POPE loader (lmms-lab/POPE), label overrides (for RePOPE), strict yes/no parsing, metrics
  analysis.py   week-6 check: confident errors caught by each gate at a matched intervention budget
scripts/run_pope.py            CLI that runs every mode on a POPE slice and writes jsonl + summary.json
scripts/run_chair.py           COCO captioning with CHAIR, object recall, length, and per-object-word detection AUROC
scripts/compare_runs.py        lists the POPE answers each mode changed relative to greedy
scripts/evidence_probe.py      one greedy caption per image, evidence against several blanks at once (incl. text-only), AUROC per blank
scripts/fit_combined_gate.py   fits the combined gate on probe.jsonl -> gates/combined_gate.json (weights, matched thresholds, probe image ids)
scripts/analyze_probe.py       CPU analysis of probe.jsonl: does evidence add to entropy? (cross-validated AUROC, bootstrap CIs)
notebooks/kaggle_pope_llava.ipynb   Kaggle notebook: smoke test, 100-question comparison, plots, GPU-hour estimate
notebooks/kaggle_chair_llava.ipynb  Kaggle notebook: 200 COCO captions per mode, CHAIR + detection AUROC
notebooks/kaggle_combined_gate.ipynb   Kaggle notebook: combined gate vs. baselines on 200 unseen COCO images
notebooks/kaggle_evidence_probe.ipynb  Kaggle notebook for the evidence probe
tests/                         unit tests + a tiny random LLaVA that checks the KV-cache path on CPU
```

All modes share the same loop and run the blank branch at every step, so compute is identical across the gated methods and only the switch differs. Every step is logged (top-1 probability, entropy, evidence, whether the gate fired, whether the token changed).

## Quick start

```bash
pip install -e .
pytest -q                                   # runs on CPU in a few seconds
python scripts/run_pope.py --n 100 --category adversarial --out results/pope_adv_100
```

On Kaggle, open `notebooks/kaggle_pope_llava.ipynb`, set the accelerator to **GPU T4 x2** and turn **Internet on**. The first code cell clones this repo.

LLaVA-1.5-7B in fp16 needs about 14 GB for weights. On 2x T4 `device_map="auto"` splits it across both cards. The model is deliberately not quantised: 4-bit weights change the token probabilities the gate is built on.

## Main options (`scripts/run_pope.py`)

| flag | default | meaning |
|---|---|---|
| `--modes` | all four | which decoding modes to run |
| `--blank` | `black` | `black`, `gray`, `noise`, `zeros`, `vcd_noise` |
| `--tau-evidence` | 1.0 | evidence gate fires when evidence < tau (nats) |
| `--tau-entropy` | 2.0 | entropy gate fires when entropy > tau (nats) |
| `--alpha`, `--beta` | 1.0, 0.1 | VCD contrast strength and plausibility cut-off |
| `--label-overrides` | none | JSON or CSV (`question_id,answer`) of corrected labels; `drop` removes a question |

## Scoring notes

* The original POPE script counts any answer without "no"/"not" as "yes". `parse_yes_no` only accepts a clear yes or no and reports everything else as `unknown`, which counts as wrong and is shown as `unknown_rate`.
* `yes_ratio` is reported alongside accuracy and F1, so a method that gains by saying "no" more often is visible.
* For corrected labels, export the RePOPE relabelling ([paper](https://arxiv.org/abs/2504.15707)) to `question_id,answer` and pass it with `--label-overrides`.

## Week-6 checkpoint

The `greedy` run logs evidence without changing the output, and `summary.json` then includes `gate_catch_report`: for several intervention budgets (each gate tuned to fire on the same share of answers), what share of confident errors (wrong with p >= 0.9) and of all errors each gate catches. That is the comparison behind the go / no-go decision.

## Combined gate workflow

1. `evidence_probe.py` on 200 images -> `probe.jsonl`
2. `fit_combined_gate.py probe.jsonl --fire-rate 0.2` -> `gates/combined_gate.json` (fitted on LLaVA-1.5-7B; the committed file came from the first probe run)
3. `run_chair.py --gate-file gates/combined_gate.json --modes greedy vcd entropy_gate evidence_gate combined_gate`
   evaluates on images not used for fitting, with every gate's threshold set to the same 20% budget.

## Not done yet

* **HALMES** baseline: add as another mode in `decoding.choose_token` once its gating rule is reimplemented from the paper.
* **Qwen3-VL-8B** and InternVL3.5 wrappers (add a `*_two_branch` builder in `models.py`; `TwoBranchHF` is model-agnostic).
* Batched decoding (currently batch size 1, which is simplest to get right and fine for timing).
