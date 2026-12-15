# What Do Attention Sinks Do for Training?

Code and per-run results for a final project in NYU CSCI-GA.3033, The Science of Deep Learning (Fall 2026).

Attention sinks and massive activations appear together in almost every trained Transformer, and papers disagree on whether training needs them. This repository trains four language models that differ only in the attention formula, so that the two can be told apart:

| model | attention sink | massive activations |
|---|---|---|
| softmax | yes | yes |
| V-scale | yes | no |
| gated attention | no | no |
| softpick | no | no |

The write-up is the blog post `2026-12-15-ql2698-attention-sink` in the course's final-project repository.

## Layout

```
asink/            model, data, training, diagnostics and evaluation code (plain PyTorch)
  model.py        Llama-style decoder; model.attn is one of softmax, vscale, gated, softpick
  train.py        single-GPU training with resumable checkpoints and divergence detection
  diagnostics.py  sink rate, massive activations, gradient-sink ratio, gate statistics
  evals.py        validation loss, length extrapolation, KV eviction, abstention ablations
  evaluate.py     evaluation of a saved checkpoint, no training
  quant.py        post-training 8-bit quantization
  grid.py         expands a grid YAML into a task list
  runner.py       runs a task list on one GPU, skipping finished tasks
configs/          base configs, model sizes, and one grid per experiment (configs/grids/)
scripts/          corpus construction and a synthetic corpus for smoke tests
analysis/         reads results/, writes verdict JSONs and figures/
blog_figures/     the scripts that draw the figures in the blog post
results/<group>/  one .json row per run plus a .jsonl training curve of the same name
figures/          output of analysis/
```

## Setup

Python 3.10 and PyTorch 2.8 with CUDA 12.8 were used for all runs. The other dependencies are in `requirements.txt`.

```bash
pip install -r requirements.txt
```

The data and checkpoint directories default to `data/` and `ckpt/` in the repository and can be moved with the environment variables `ASINK_DATA_ROOT` and `ASINK_CKPT_ROOT`.

## Data

`scripts/prepare_data.py` downloads and tokenizes the two corpora with the GPT-2 tokenizer: FineWeb-Edu (the 10B-token sample) for training and Python code from `codeparrot-clean` as the held-out domain.

```bash
python scripts/prepare_data.py --out data
```

## Running

A smoke test on a tiny synthetic corpus, which also runs on a CPU:

```bash
python scripts/make_synthetic.py data
```

```bash
python -m asink.train --config configs/smoke.yaml model.attn=gated
```

One run of the stress grid:

```bash
python -m asink.train --config configs/stability_base.yaml model.attn=softmax train.lr=8e-3 train.warmup=0 seed=0
```

A whole experiment:

```bash
python -m asink.grid configs/grids/stability.yaml
```

```bash
python -m asink.runner pack --tasks queue/stability/tasks.jsonl --pack queue/stability/pack_000.txt
```

A run counts as done when its row exists in `results/<group>/`. Runs that diverge also write a row, with the outcome in the `status` field. On one H200, a 1B-token run of the 85M model takes about 40 minutes and a 5B-token run about three hours.

## Results by section of the post

| section of the post | result groups | analysis |
|---|---|---|
| Four models that differ in one formula; A new domain is learned equally fast; The sink's job moves into the gate; What removing the sink does not buy | `function` | `function.py`, `verdicts.py`, `supplementary.py` |
| Nothing diverges (96 runs) | `stability` | `stability.py`, `stability_posthoc.py` |
| Softmax stalls before it diverges; Under enough stress every model loses its sink | `stability_fail_scout` (12), `stability_fail` (48) | `followup.py` |
| The scalar and constant gates in the stress cells | `stability_gate` (24) | `gate_stress.py` |
| After 5B tokens only the gate keeps its lead | `stability_long` (12) | `followup.py` |
| The one divergence was a precision bug | `stability_explicit`, `explicit_fix`, `explicit_fix_wu0`, `explicit_fp32_grid`, `explicit_numerics` | `stability_robust.py`, `explicit_path_numerics.py`, `supplementary.py`, `followup.py` |
| Two things that do follow the sink token: quantization | `quant`, `quant_mech`, `quant_mech2`, `ma_where` | `quant.py`, `quant_mech.py`, `quant_mech2.py`, `ma_where.py` |
| Two things that do follow the sink token: rank | `function_rank` | `supplementary.py` |
| At 300M parameters | `scale_L` | `verdicts.py`, `scale_L_seed_outlier.py` |

Two groups are not discussed in the post: `repro_gate` is the small-model check that softmax grows a sink in this setup before anything else was run, and `stability_qknorm` repeats the high-pressure cells of the stress grid with QK-norm. `grad_by_layer.py` is a descriptive look at where the gradient norm sits in the 5B runs and is not used in the post either.

Every analysis script reads only `results/` and can be rerun without a GPU, for example:

```bash
python analysis/followup.py
```

The figures of the post are drawn by two scripts in `blog_figures/`, which write their output next to themselves:

| figures | script |
|---|---|
| 1, 2, 5, 6, 7, 8 and the interactive figure | `blog_figures/make_blog_figures.py` |
| 3, 4 | `blog_figures/make_followup_figures.py` |

The interactive figure is `stress_explorer.template.html` with the per-run numbers of the stress grid filled in. The other two scripts in that folder draw earlier versions of some of these figures and are not needed for the post.

## Decision rule

Two models count as different on a metric when the gap between their three-seed means exceeds twice the pooled seed standard deviation, a Welch test gives p < 0.05, and the gap is above 0.01 nats. They count as the same when the gap is below one pooled standard deviation. Anything in between is reported as undetermined. A run counts as diverged when its loss becomes non-finite or stays above 9 for 200 steps, or when its smoothed loss sits at least one nat above its own running minimum for 100 steps after warmup.

## Checkpoints

Model checkpoints are not included. The scripts that evaluate a checkpoint (`asink.evaluate`, `asink.quant`, `asink.ma_where`) need a model trained with the corresponding config.
