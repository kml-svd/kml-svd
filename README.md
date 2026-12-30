# KML-SVD

Loss-aware low-rank compression of vision-language models (VLMs) with Kronecker
factors fitted by maximum likelihood: the code, the outputs of every run the results are
built from, and the scripts that rebuild the tables and figures.

## What it does

Low-rank compression replaces the query, key and value projections of a VLM's language
model by products of thin matrices. Loss-aware methods choose the rank-*r* weight that
minimizes a second-order model of the loss, ½ vec(ΔW)ᵀ F vec(ΔW), where F, the Fisher
information of the projection's weights, is replaced by a Kronecker product X ⊗ G of an
input factor X and an output-gradient factor G. The best weight then follows from one SVD
of L_Gᵀ W L_X per attention head. [LSVD](https://github.com/SAI-Lab-NYU/LSVD) does this,
and allocates the ranks across heads and layers with an importance score.

How X and G are fitted decides what the compressed model keeps, because a truncation is
only as good as the losses predicted for what it discards:

- **K-FAC** averages over the tokens. Most of a VLM's calibration tokens are image tokens,
  which carry a few percent of the curvature: the loss predicted along their directions is
  too large, and along those of the text too small. The error can be as large as the number
  of tokens.
- **The Frobenius-nearest product** weights each token by its curvature, without a bound.
  It can predict no loss at all for a change that has one.
- **The KL-nearest product** minimizes the Kullback–Leibler divergence between zero-mean
  Gaussians whose covariances are the Fisher information and X ⊗ G, which is the
  maximum-likelihood estimate of a covariance with Kronecker structure. The predicted loss
  is then exact on average in every input direction and in every output direction, and falls
  short of the true loss by at most a factor that depends only on the dimensions of the
  weight.

**KML-SVD**, the method of the paper, fits the KL-nearest product to the curvature of whole
responses. It keeps the products between the gradients of different tokens, which K-FAC
drops, and adds to the loss of the reference answer a second one, whose target at every
position is drawn from the model's own predictions. The curvature of the second loss is, in
expectation, the second-order term of the KL divergence between the outputs of the original
and of the compressed model. The *token-level fit* is its control: the same criterion on the
curvature that K-FAC approximates, so that it differs from K-FAC in the criterion alone.

Two passes of a flip-flop update, starting from K-FAC, fit the factors. In the token-level
fit, each token's input enters X weighted by the leverage of its gradient under G, and
conversely; for whole responses, kernels between the tokens take the place of the weights.
The rest is LSVD's pipeline. The ranks can follow LSVD's importance score or, since the predictions
share one scale over all heads, the singular values alone (`--alloc sv`), which saves a pass
with gradients.

The evaluation reports, beside accuracy, how close the compressed model stays to the
uncompressed one: the share of questions on which both give the same answer, and, on longer
texts, the KL divergence between their next-token distributions.

## Repository

| path | contents |
|---|---|
| `src/vlmcurv/` | the method: `kron.py` (Kronecker factors from per-token statistics), `bridge.py` (calibration passes hooked into LSVD's pipeline), `run.py` (one compression and evaluation), `fidelity.py` (predicted against measured loss, and the divergence of the outputs, on held-out sequences), `trace.py` (which heads cause the largest divergences), `bench.py` (inference with a low-rank cache, and its measurements), `scores.py`, `targets.py`, `lsvd.py` |
| `tests/` | unit tests of the factors, the theory, the targets, the calibration bridge, the held-out measurements, the low-rank cache and the stored answers |
| `examples/` | a CPU example of the KL-nearest factors |
| `scripts/` | data and third-party fetching, campaign running, analysis, and the scripts that build the tables and figures |
| `campaigns/` | every run, one line each, its name and its arguments, in one file per kind of experiment |
| `results/runs/` | the outputs of the 1,105 runs the tables and figures use |
| `results/diagnostics/`, `results/curvature_layers.csv` | the curvature diagnostics of the calibration passes |
| `data/published/` | the published baselines, extracted from the LaTeX sources of the LSVD and IO-SVD papers |
| `paper/` | the generated tables (LaTeX) and figures (PDF) |

## Installation

Python 3.10 to 3.13, on Linux with an NVIDIA GPU for compression; rebuilding the
tables and figures needs neither.

```bash
git clone https://github.com/kml-svd/kml-svd && cd kml-svd
uv sync                            # or: python -m venv .venv && .venv/bin/pip install -e .
                                   #     --extra-index-url https://download.pytorch.org/whl/cu124
bash scripts/get_third_party.sh    # LSVD, LLaVA and VLMEvalKit at the commits used, patched
```

The third-party code is not installed: `src/vlmcurv/lsvd.py` puts it on `sys.path`.

## An example

```bash
uv run python examples/kl_factors.py
```

On synthetic tokens, most of them "image" tokens with large inputs and small
gradients, the KL-nearest factors move the input factor to the tokens that carry
the curvature:

```
image tokens: 83% of the tokens, 10.1% of the token-level Fisher trace
K-FAC:          image share of tr X =  97.9%
KL pass 1:      image share of tr X =  10.5%
KL pass 2:      image share of tr X =  10.5%
```

## Rebuilding the tables and figures

From the shipped run outputs, on a CPU, with matplotlib alone:

```bash
python scripts/make_paper_tables.py    # paper/tables/*.tex
python scripts/make_paper_numbers.py   # paper/tables/numbers.tex
python scripts/make_paper_figures.py   # paper/figures/*.pdf
```

| output | contents |
|---|---|
| `agreement.tex`, `supp_accuracy.tex` | the main comparison at 50% of the query, key and value parameters: agreement with the uncompressed model, and accuracy, of LSVD's released code, K-FAC, the token-level fit and KML-SVD, on ScienceQA-IMG, SEED-Bench-IMG, POPE and TextVQA, over three calibration seeds |
| `published.tex`, `main.tex` | accuracy beside the published baselines, at 50% and at 90 to 50% |
| `tokens.pdf`, `diagnostics.tex`, `supp_curvature.pdf` | where the curvature sits: the weight of every token of one calibration problem under each criterion; the image tokens' share of the tokens, of the input factor and of the Fisher information, on average and per layer; and the effective number of calibration problems behind the weighted factors |
| `predicted.pdf`, `supp_loss.tex` | the loss that each truncation causes on held-out sequences against the loss that its factors predicted, head by head, and the output errors by token type |
| `ratios.pdf`, `supp_agreement.tex`, `supp_tvqa.tex` | changed answers and divergence of the outputs at every ratio, and TextVQA at three of them |
| `supp_outputs.tex` | divergence of the outputs and share of equal next tokens at 50%, over three calibration seeds |
| `supp_trace.tex` | Qwen2-VL at 90 to 50%: the divergence as compressed, and with the original weights of the two heads that cause its largest divergences |
| `ablation.tex`, `supp_ablation_answers.tex`, `supp_ablation.tex` | the variants at 50%: the three criteria for single tokens and for whole responses, other curvatures, passes, one factor from each, one weight per token type, and rank allocation |
| `supp_targets.tex` | the agreement on three benchmarks for whole responses with reference answers, drawn targets, or both |
| `supp_sizes.tex` | the divergence of the outputs with 32 to 512 calibration problems, on three models |
| `supp_domain.tex` | the divergence of the outputs with the calibration on ScienceQA, on COCO, and on half of each |
| `supp_changes.tex` | answers changed from right to wrong and from wrong to right, and the differences seed by seed |
| `supp_objective.tex` | the KL objective of KML-SVD after each pass |
| `supp_variants.tex`, `supp_seed.tex` | further factorizations and calibrations at 50%, on ScienceQA-IMG and on SEED-Bench-IMG, on other GPUs |
| `supp_image.tex` | ScienceQA-IMG split by what the uncompressed model needs: the image, the text alone, or neither |
| `cost.tex`, `supp_inference.tex` | compression time, parameters removed, size of the key-value cache, and latency |
| `numbers.tex` | every number quoted in the text, as LaTeX macros |

Each figure and table is built from `results/` and `data/published/`; no number is
typed by hand. `scripts/paper_runs.py` names the runs each one uses.

## Rerunning the experiments

**Data.** The calibration and evaluation data go to a data root,
`$VLMCURV_DATA` (default `~/data/kml-svd`, where the campaigns expect the gray images):

```bash
python scripts/prefetch_data.py --root "$VLMCURV_DATA" --lmudata --scienceqa --coco
python scripts/prefetch.py --model liuhaotian/llava-v1.5-7b   # and the other models
```

Every file is fetched over verified TLS. A benchmark file is kept only if its md5
equals the checksum VLMEvalKit carries for it, and the converted ScienceQA training
file is compared with the checksum LSVD publishes for the file its paper used.
The runs of `campaigns/image_questions.txt` read a copy of ScienceQA-IMG whose images
are uniform gray, made from its benchmark file:

```bash
python scripts/make_blind_images.py --src "$VLMCURV_DATA/lmudata" --dst "$VLMCURV_DATA/lmudata_blind"
```

**One run.**

```bash
python -m vlmcurv.run --model llava15_7b --ratio 0.5 --method kml-svd \
    --eval ScienceQA_TEST --run-dir out/runs/kml-svd-llava15_7b-r0.5
```

`--method` names a method of the paper: `kml-svd`, `token-level`, `k-fac` or `lsvd`. It stands
for a choice of `--factors` and `--targets`, which the campaigns give instead.
`--factors lsvd` (the default) runs LSVD's own calibration; `kfac`, `nkp`, `facts`, `kl`
and `skl` are K-FAC, the Frobenius-nearest factors, one step toward them as in FACTS,
and the KL-nearest factors for the gradients of single tokens and of whole responses;
`gkl` gives every token of a type (image, prompt, response) the same weight in the KL fit.
`--targets model` draws the targets from the model's predictions, and `--targets both`
adds their loss to that of the reference answers. KML-SVD is `--factors skl --targets both`,
and its runs are named `skl_both`; the token-level fit is `--factors kl`. `--alloc` shares the
ranks out by LSVD's importance score (`score`), by the singular values alone (`sv`) or equally
(`uniform`). `--fidelity outputs` measures the divergence from the uncompressed model on
held-out texts, `--fidelity full` also the predicted and the measured loss of every head
(`fidelity.json`, `fidelity.npz`), and `--fidelity trace` exchanges the weights of the two
models layer by layer and head by head to find those behind the tokens that diverge the most.
`--monitor` records the KL objective and the token weights at every pass (`monitor.json`),
`--token-weights` those of every token of one calibration problem (`token_weights.json`), and
`--bench` measures the compressed model with a cache of low-rank activations (`bench.json`).
`--precise` accumulates the sums of the factors in 64 bits instead of 32: on LLaVA-NeXT 13B,
whose first token has very large activations, rounding in 32 bits leaves some input factors
indefinite, and a small multiple of the identity is then added to them.
`python -m vlmcurv.run --help` lists the options.

**A campaign.** Each file in `campaigns/` lists runs, one per line:

```bash
python scripts/run_campaign.py campaigns/comparison.txt            # locally, one after another
python scripts/run_campaign.py campaigns/comparison.txt --print    # the commands, for a scheduler
```

A run whose `metrics.json` exists is skipped. Runs of one model and configuration
reuse the calibration factors that the first of them computed, so keep a
campaign's order. The script's docstring shows how to submit the commands with
Slurm.

**GPUs.** A run's name starts with the GPU it ran on: `ada-` (NVIDIA RTX 6000 Ada,
48 GB; all results of the main text), `a40-` (NVIDIA A40, 48 GB) or `v100-` (NVIDIA
V100, 16 GB), the last two for `supp_variants.tex` and `supp_seed.tex`. The same
compression can give other answers on another type of GPU, so every comparison stays
within one type, and those two campaigns write LSVD's outputs to directories of their
own. LLaVA-NeXT 13B fits in 48 GB with `--grad-checkpoint`. By their own clocks, the
1,105 shipped runs took about 1,160 hours: 1,072 on the RTX 6000 Ada, where up to four
runs shared a GPU, 88 on the A40 and 2 on the V100.

**Analysis of a rerun.** The analysis and table scripts read `results/runs/` unless
`KMLSVD_RUNS` names another directory:

```bash
KMLSVD_RUNS=out/runs python scripts/summarize_runs.py
KMLSVD_RUNS=out/runs python scripts/make_paper_tables.py --dir out/tables
```

A run's directory holds `config.json` (its arguments and LSVD's), `metrics.json`
(scores, timings, peak memory, statistics of the calibration passes), `env.json`
(library versions, thread count and GPU), and, per benchmark, `per_question/` (1 where
the answer is right) and `predictions/` (the answer as the evaluator reads it).
With `--diagnostics`, the calibration passes also write `diagnostics_pass*.pt`,
which `scripts/analyze_diagnostics.py` and `scripts/export_layer_diagnostics.py`
summarize into `results/diagnostics/` and `results/curvature_layers.csv`.

## Data, models and licenses

| | source | license |
|---|---|---|
| ScienceQA (calibration: train split; evaluation: test questions with an image) | [lupantech/ScienceQA](https://github.com/lupantech/ScienceQA); train images from the authors' link | dataset CC BY-NC-SA 4.0 |
| SEED-Bench-IMG, POPE, TextVQA (evaluation) and ScienceQA-IMG's test file | VLMEvalKit's benchmark files, from the Hugging Face mirror `mm-eval/VLMEvalKit`, md5-checked against VLMEvalKit | SEED-Bench Apache-2.0, its images under their sources' terms; POPE MIT, on COCO val2014 images; TextVQA CC BY 4.0, on Open Images |
| COCO test2017 images (image descriptions, and calibration without labels) | Hugging Face `lmms-lab-encoder/COCO-Caption2017`; no annotations used | COCO images under the Flickr Terms of Use |
| SmolVLM-Instruct, Qwen2-VL-7B-Instruct, Qwen2.5-VL-7B-Instruct | Hugging Face | Apache-2.0 |
| LLaVA-1.5-7B, LLaVA-NeXT (Vicuna 7B and 13B) | Hugging Face | Llama 2 Community License |
| LSVD, LLaVA, VLMEvalKit | fetched by `scripts/get_third_party.sh` | Apache-2.0 |

The published baselines in `data/published/` are numbers from the LSVD paper
(arXiv:2606.00573) and the IO-SVD paper (arXiv:2605.15626), extracted from their
LaTeX sources by `scripts/extract_published.py` and
`scripts/extract_published_iosvd.py`.

## License

MIT, for the code and the run outputs of this repository; the third-party code,
the data and the models keep their own licenses.
