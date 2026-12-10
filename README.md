# CS539-SwipeKeyboard

A swipe-keyboard decoder. It takes one swipe across a QWERTY keyboard and the words typed before it, and returns a ranked list of words. It is trained and evaluated on [futo-org/swipe.futo.org](https://huggingface.co/datasets/futo-org/swipe.futo.org), subset `swipe-1`.

```
swipe (x, y, t) ──► features ──► TCN/DCT gesture encoder ──► DFSMN decoder ──► trie beam search (Eq. 3)
                                                                                     │ top-k words
sentence so far ─────────────────────────────────────────► DistilGPT2 + LoRA ──► rerank: S(w) = α·log P_swipe + (1 − α)·log P_LM
```

Test-split results (48,659 swipes) of the trained models committed in `Final/runs/`:

| System | Top-1 | Top-3 |
|---|---:|---:|
| Greedy CTC, no lexicon | 61.9% | — |
| Encoder + trie beam search | 93.5% | 98.1% |
| + DFSMN decoder | 94.3% | 98.3% |
| + DistilGPT2-LoRA rerank (α = 0.75, tuned on validation) | **95.3%** | **98.4%** |

This README explains how to use everything in the repository. [Final/README.md](Final/README.md) covers the model design, the `runs/` file format and the test suite in more depth.

## Contents

- [Repository layout](#repository-layout)
- [Setup](#setup)
- [Quick start: use the trained models](#quick-start-use-the-trained-models)
- [The `swipe` command](#the-swipe-command)
- [The keyboard demo](#the-keyboard-demo)
- [Using the decoder from Python](#using-the-decoder-from-python)
- [Configuration](#configuration)
- [Experiments](#experiments)
- [Results and figures](#results-and-figures)
- [Training from scratch](#training-from-scratch)
- [Where outputs go, and which checkpoints are used](#where-outputs-go-and-which-checkpoints-are-used)
- [The language model on its own](#the-language-model-on-its-own)
- [Tests](#tests)
- [The P3 reference implementation](#the-p3-reference-implementation)
- [Other material](#other-material)
- [Environment variables](#environment-variables)
- [Troubleshooting and limitations](#troubleshooting-and-limitations)

## Repository layout

```
CS539-SwipeKeyboard/
  Final/                    the final system: an installable package and the `swipe` command (start here)
    swipe/                  the Python package
    configs/                every hyperparameter, as TOML; configs/experiments/ holds the baselines and ablations
    runs/                   trained models, metrics, candidate sets and figures (committed)
    results.ipynb           every result table and figure, read from runs/
    tests/                  pytest suite
    cli.py                  `python Final/cli.py ...` is the same as `swipe ...`
    legacy/prototype/       the early Colab prototype (the baseline_prototype experiment)
    presentation/           slides, outline and the scripts behind the slide figures
  P3/                       the earlier reference implementation
    model.ipynb             the original notebook: preprocessing, encoder, decoder, beam search, LM rerank
    context_lm/             the original language-model package (now Final/swipe/context)
    tests/                  its tests
  P1/                       empty placeholder
  cache/                    created on first use, not in git: preprocessed swipes, wordlist, LM corpus, lexicon
  checkpoints/              not in git: older partial checkpoints from P3, read but never written
```

All paths in the configs are relative to the repository root. The `swipe` command changes to the repository root itself, so you can run it from any directory.

## Setup

You need Python 3.12 or newer. It was developed on Python 3.14 on macOS with MPS, and trained on CUDA.

From the repository root:

```bash
python -m venv .venv && source .venv/bin/activate     # optional
pip install -e "Final[dev]"
```

This installs the `swipe` package and the `swipe` command. The `dev` extra adds pytest and Jupyter, which the tests and `results.ipynb` need.

To get the exact package versions everything was tested with:

```bash
pip install -r Final/requirements.txt
pip install -e Final --no-deps
```

Other requirements:

- **Tkinter.** Only the demo window needs it. It ships with most Python installers. On Linux, install `python3-tk`. Homebrew Python needs `brew install python-tk`.
- **Downloads on first use.** These downloads happen once and are then reused:
  - the `swipe-1` dataset, the QWERTY layout and the DistilGPT2 base model, from the Hugging Face Hub, cached in `~/.cache/huggingface`;
  - the AOSP wordlist, from FUTO's GitHub, saved to `cache/en_wordlist.combined.gz`;
  - preprocessed swipe tensors (about 1 GB) and the lexicon/trie bundle, written to `cache/`.

  After the first run you can set `HF_HUB_OFFLINE=1` to work offline.
- **Device.** The device is chosen automatically: CUDA first, then MPS, then CPU. To force one, pass `--device cpu|mps|cuda` or set `SWIPE_DEVICE`.

## Quick start: use the trained models

The trained encoder, decoder, language model and tuned α are committed under `Final/runs/`, so you can decode without training anything. The first command takes longer because it downloads and preprocesses the validation and test splits to build the lexicon.

```bash
# Decode the ideal swipe of a word and print the ranked candidates (no window)
swipe demo --dry-run --word hello

# Swipe a whole sentence out, each word with the words before it as context, and report what the LM changed
swipe demo --dry-run --sentence "let me know if you need anything"

# Open the keyboard window and swipe with the mouse or trackpad
swipe demo

# Re-measure top-1/3/10 on validation and test (writes Final/runs/eval/main)
swipe evaluate
```

The pipeline prints what it loaded:

```
   encoder: Final/runs/encoder/main/checkpoints/encoder_best.pt (epoch 116 of 120)
   decoder: Final/runs/decoder/main/checkpoints/decoder_best.pt (epoch 26 of 100)
     alpha: α = 0.75 (tuned on validation: Final/runs/rerank/encoder_decoder)
        lm: Final/runs/lm/main/checkpoints/final
      mode: encoder + decoder
```

## The `swipe` command

`swipe --help` and `swipe <command> --help` list every option. These forms are equivalent: `swipe ...`, `python Final/cli.py ...` and `python -m swipe.cli ...`.

### Commands

| Command | What it does | Writes to |
|---|---|---|
| `swipe prepare-data` | Downloads and preprocesses the splits, kept-row indices, LM corpus and lexicon. Anything already in `cache/` is reused. | `cache/`, `Final/runs/data/prepare` |
| `swipe train-encoder` | Trains the gesture encoder (TCN + DCT keyboard head, CTC loss). | `Final/runs/encoder/<run-name>` |
| `swipe encode-features` | Runs the frozen encoder over every split and stores its outputs for the decoder. | `cache/encoded/<encoder-hash>/` (~4 GB) |
| `swipe train-decoder` | Trains the DFSMN decoder on the stored encoder outputs (CTC + ranking + consistency losses). | `Final/runs/decoder/<run-name>` |
| `swipe train-lm` | Fine-tunes DistilGPT2 with LoRA on Swipe-1 sentences. | `Final/runs/lm/<run-name>` |
| `swipe tune-alpha` | For each swipe decoder (encoder only, and encoder + decoder): exports the top-k beam candidates, picks α on validation and reports test. | `Final/runs/rerank/<mode>` |
| `swipe evaluate` | Top-1/3/10 on validation and test for the current checkpoints: greedy CTC, encoder beam search, encoder + decoder beam search. | `Final/runs/eval/<run-name>` |
| `swipe evaluate --lm` | LM perplexity and next-word top-1/top-5 accuracy, for the pretrained and the fine-tuned LM. | `Final/runs/eval/lm` |
| `swipe experiment list` | Lists the baselines and ablations, each with its question, what it trains and its cost. | — |
| `swipe experiment run NAME` | Runs one experiment. | `Final/runs/experiments/NAME` |
| `swipe plot` | Draws every figure the existing runs support. | `Final/runs/figures/` |
| `swipe demo` | Opens the keyboard window (see [The keyboard demo](#the-keyboard-demo)). | — |

### Options on every command

| Option | Effect |
|---|---|
| `--dry-run` | Uses small subsets and few epochs (20k/5k/5k swipes, 2 epochs; LM 2,000 sentences, 1 epoch) and writes under `Final/runs/dry_run/`. Use it to check that a step works before running it in full. |
| `--set FILE.SECTION.FIELD=VALUE` | Overrides any config field. You can repeat it. See [Configuration](#configuration). |
| `--device cuda\|mps\|cpu` | Forces a device. |

### Options on some commands

| Command | Option | Effect |
|---|---|---|
| `train-encoder`, `train-decoder`, `train-lm`, `evaluate` | `--run-name NAME` | Writes to `runs/<kind>/NAME` instead of `runs/<kind>/main`. The pipeline and the other steps only use runs named `main`. |
| `evaluate` | `--lm` | Evaluates the language model instead of the swipe decoders. |
| `tune-alpha` | `--lm-model PATH_OR_HUB_NAME` | Uses this LM instead of the newest trained one, e.g. `--lm-model distilbert/distilgpt2`. |
| `plot` | `--runs DIR` | Reads this runs directory (default `Final/runs`, or `Final/runs/dry_run` with `--dry-run`). |
| `plot` | `--out DIR` | Writes figures here (default `<runs>/figures`). |
| `experiment` | `run NAME` / `list` | Runs one experiment, or lists them all. |
| `demo` | see [below](#demo-options) | |

Examples:

```bash
swipe train-encoder --dry-run                              # check the encoder step in a couple of minutes
swipe train-decoder --set decoder.train.epochs=20 --run-name short
swipe tune-alpha --set lm.rerank.top_k=20                  # let the LM see 20 candidates
swipe evaluate --set search.beam.beam_width=50 --device cpu
swipe plot --runs Final/runs/dry_run --out /tmp/figs
```

## The keyboard demo

```bash
swipe demo                   # the window, with the LM
swipe demo --no-lm           # swipe scores only (α = 1)
```

In the window:

- **Swipe a word.** Drag across the keys with the mouse or trackpad. The top candidates appear with `S(w)`, `log P_swipe`, `log P_LM` and `swipe #`, the word's rank by the swipe alone. Click a candidate to append it to the sentence.
- **Next-word suggestions.** Before each swipe, the LM's suggestions for the sentence so far appear above the keys. Click one to append it without swiping.
- **Swipe a sentence.** Type a sentence in the field below the keys and press *Swipe it* (or Enter). Each word is swiped out in turn with some aim error ("sloppiness") and decoded with the words before it as context. Then the intended word is appended, as a user correcting the keyboard would. For each word, the report shows:
  - whether the LM suggested it before the swipe;
  - what the swipe alone (α = 1) puts first, and what `S(w)` puts first;
  - the word's rank by the swipe alone → its rank with the context;
  - whether the context fixed the prediction (green) or broke it (red).

  In the candidate table, the `swipe #` column is each word's rank by the swipe alone, and ↑ marks a word the context moved up.

The default sentence, `let me know if you need anything`, at sloppiness 0.3 and seed 4, has one word the context fixes. The swipe alone reads *if* as *of*, and the context puts *if* first (top-1 goes from 6/7 to 7/7).

### Demo options

| Option | Effect |
|---|---|
| `--no-lm` | Swipe scores only. |
| `--word WORD` | The word whose ideal swipe `--dry-run` and `--self-test` inject (default `hello`). |
| `--sentence TEXT` | The sentence to swipe out. In the window, it is put in the *Swipe a sentence* field. |
| `--sloppiness S` | Aims each letter off its key centre by Gaussian noise of S key sizes (default 0.3; 0 gives ideal swipes). |
| `--seed N` | Random seed for the sloppiness (default 4). The same sentence and seed give the same swipes. |
| `--dry-run` | No window. Decodes `--word`, or swipes out `--sentence`, and prints the candidates and the report. |
| `--self-test` | Opens the window, swipes `--word` (or `--sentence`) with synthetic mouse events, checks that the results appear, then closes. |
| `--measure-aspect` | Prints the training split's median keyboard aspect ratio, which sets the window shape in `configs/demo.toml`. |

The window size, number of candidates shown, default sentence, sloppiness, seed, pause between words and number of suggestions are set in [Final/configs/demo.toml](Final/configs/demo.toml). You can also change them with `--set demo.<section>.<field>=...`.

## Using the decoder from Python

```python
from swipe.config import load_config
from swipe.pipeline.pipeline import SwipePipeline

config = load_config()                      # or load_config(["search.beam.beam_width=50"], dry_run=False)
pipeline = SwipePipeline.load(config)       # use_decoder=True, use_lm=True, device=..., verbose=True
print(pipeline.status)                      # what was loaded, and any fallback

# One swipe: points in the dataset frame. x and y are in [0, 1] of the keyboard, t is in milliseconds.
points = [{"x": 0.62, "y": 0.55, "t": 0}, {"x": 0.30, "y": 0.18, "t": 80}, ...]
result = pipeline.decode(points, context="see you", top_k=8)

for c in result.candidates:                 # best first by S(w)
    print(c.display, c.combined, c.swipe_logp, c.lm_logp, c.swipe_rank)

result.swipe_best                            # what the swipe alone would put first
pipeline.predict_next("let me know", k=5)    # the LM's next-word suggestions
```

`SwipePipeline.load(config, use_decoder=True, use_lm=True, device=DEVICE, verbose=True)`:

- `use_decoder=False` uses encoder-only beam search.
- `use_lm=False` uses swipe scores only (α = 1).
- `status` reports what was loaded and any fallback: no trained decoder, an LM that is only partly trained, or an α that was not tuned for these exact models.

`pipeline.decode(trajectory, context="", top_k=None)`:

- `trajectory` is either a list of `{"x", "y", "t"}` points or an already resampled `torch.Tensor` of shape `[2, 64]`.
- `context` is the words before this one, or `""` at the start of a sentence.
- It returns a `Decoded` with these fields:
  - `candidates`: the top `top_k` (default `lm.rerank.top_k` = 10);
  - `beam`: every candidate the LM scored;
  - `alpha`, `context`;
  - `trajectory`: the resampled xy the encoder saw.
- Each `Candidate` has these fields:
  - `word`: the lexicon form, lowercase a–z;
  - `display`: the wordlist spelling, e.g. `don't`;
  - `swipe_score`: the Equation 3 beam score;
  - `swipe_logp`: `log P_swipe`;
  - `lm_logp`: `log P_LM`, or NaN without an LM;
  - `combined`: `S(w)`;
  - `swipe_rank`.

To work with the language model directly:

```python
from swipe.context.model import ContextualLM

lm = ContextualLM.from_pretrained("Final/runs/lm/main/checkpoints/final")   # or "distilbert/distilgpt2"
lm.log_prob("I left my keys over", "there")                                 # log P(w | context)
lm.score_candidates("I left my keys over", ["there", "their", "they're"])
lm.predict_next_words(["I left my keys over"], k=5)
```

Run these from the repository root, or pass absolute paths. Lower-level pieces live in these subpackages:

- `swipe.data`: layout, preprocessing, augmentation, datasets;
- `swipe.gesture`: features, encoder, decoder, losses, training loops;
- `swipe.search`: lexicon, trie, beam and greedy search;
- `swipe.context.scoring`: combined scores, α tuning, candidate-set files.

[Final/README.md](Final/README.md#layout) maps each module.

## Configuration

Every hyperparameter is in a TOML file in [Final/configs/](Final/configs/). Each file is one namespace for `--set`:

| File | Contents |
|---|---|
| `paths.toml` | Where the cache, old checkpoints, runs, wordlist, encoded features and lexicon live, and the dataset name. |
| `run.toml` | Seed and subset sizes. |
| `encoder.toml` | Encoder model, training and augmentation. `features = "raw"` is the raw-xy ablation. |
| `decoder.toml` | Decoder model and training. |
| `search.toml` | Beam search (width, pruning) and lexicon. |
| `lm.toml` | LM model, data, LoRA, training, evaluation and rerank (`alpha`, `alpha_grid`, `top_k`). |
| `demo.toml` | The demo window and the *Swipe a sentence* defaults. |
| `plot.toml` | Figure output. |
| `dry_run.toml` | Applied on top of the others with `--dry-run`. |
| `experiments/*.toml` | One file per experiment: its question, entry point, cost and config overrides. |

Rules for `--set`:

- The key is `file.section.field`, with nested sections as needed, e.g. `encoder.model.TCN.dropout`.
- The value is parsed as JSON where possible: numbers, `true`/`false`, `null` and lists. `inf`, `-inf` and `nan` are floats. Anything else is a string.
- An unknown key is an error, so a typo fails loudly instead of being ignored.

Overrides are applied in this order: the defaults, then an experiment's `[overrides]`, then `dry_run.toml`, then `--set`. This means a dry run stays small even for an experiment that sets 60 epochs.

## Experiments

```bash
swipe experiment list                          # each experiment's question, what it trains and its cost
swipe experiment run beam_encoder              # run one
swipe experiment run ablation_no_rank --dry-run
```

Every experiment uses the same splits and the same lexicon (the AOSP wordlist plus the validation and test targets, as in the paper's Sec. 4.1). Each reports test top-1/3/10, and anything tuned is tuned on validation only. Results go to `Final/runs/experiments/<name>/`, and all fifteen have already been run.

| Name | Question | Trains | Cost (MPS) |
|---|---|---|---|
| `baseline_prototype` | How much does CTC with a lexicon beat a closed-vocabulary classifier? | small CNN | ~1 h |
| `baseline_shark2` | How far does training-free template matching (SHARK²-style) get? | no | ~0.5 h |
| `greedy_ctc` | What do the lexicon and the beam add over best-path decoding? | no | minutes |
| `beam_encoder` | Encoder-only trie beam search (paper Table 3, row 1) | no | ~10 min |
| `beam_decoder` | What does the DFSMN decoder add? | no | ~10 min |
| `sweep_beam_width` | Accuracy against cost for beam width W ∈ {10, 25, 50, 100, 200, 400} | no | ~0.5 h |
| `lm_fusion` | What does sentence context add? α = 1 vs α = 0 vs tuned α | no | ~1–2 h |
| `lm_pretrained` | Does fine-tuning the LM help the reranking? | no | ~1–2 h |
| `sweep_topk` | How many candidates should the LM see (k ∈ {3, 5, 10, 20})? | no | ~2–3 h |
| `ablation_encoder_control60` | Control for the encoder ablations (60 epochs) | encoder | ~13 h |
| `ablation_raw_xy` | Do the Savitzky-Golay derivatives and curvature help over raw (x, y)? | encoder | ~13 h |
| `ablation_no_augment` | Does co-augmentation help? | encoder | ~13 h |
| `ablation_decoder_control50` | Control for the decoder ablations (50 epochs) | decoder | ~10 h |
| `ablation_no_rank` | What does the ranking loss add? | decoder | ~6 h |
| `ablation_no_cr` | What does the consistency (CR-CTC) loss add? | decoder | ~8 h |

The experiments that do not train use the main trained models, so run the [training steps](#training-from-scratch) first if those are missing. Pass `--set` overrides through as usual, e.g. `swipe experiment run beam_decoder --set search.beam.beam_width=100`.

## Results and figures

```bash
swipe plot                                   # all figures from Final/runs/ into Final/runs/figures/
swipe plot --dry-run                         # figures from the dry runs
```

`swipe plot` draws whatever the existing runs support:

- training curves;
- α sweeps;
- the main and ablation comparison charts;
- the beam-width and top-k sweeps.

[Final/results.ipynb](Final/results.ipynb) collects every result. It has one section per experiment, each with its question, the command that produces it, and tables and figures read from `Final/runs/`. A missing run prints *not run yet* along with the command to run. To open or execute it:

```bash
jupyter lab Final/results.ipynb
jupyter nbconvert --to notebook --execute Final/results.ipynb --output-dir /tmp/nb
RUNS_ROOT=runs/dry_run jupyter nbconvert --to notebook --execute Final/results.ipynb --output-dir /tmp/nb   # dry-run outputs
```

`RUNS_ROOT` is relative to `Final/`.

## Training from scratch

The committed models make this optional. To reproduce them, run the steps in this order. Each step can be checked first with `--dry-run`. The times are for one GPU, or an Apple-silicon Mac with MPS.

| # | Command | Needs | Time | Disk |
|---|---|---|---|---|
| 1 | `swipe prepare-data` | network on first use | minutes once cached | ~1 GB in `cache/` |
| 2 | `swipe train-encoder` | 1 | ~26 h for 120 epochs | ~15 MB |
| 3 | `swipe encode-features` | 2 | ~10 min | ~4 GB in `cache/encoded/` |
| 4 | `swipe train-decoder` | 3 | ~11–25 h for up to 100 epochs | ~10 MB |
| 5 | `swipe train-lm` | 1 | ~2 h for 3 epochs | ~50 MB |
| 6 | `swipe tune-alpha` | 2, 5 (and 4 for encoder + decoder) | ~0.5–1 h per mode | ~100 MB |
| 7 | `swipe evaluate` and `swipe evaluate --lm` | 2 (4, 5) | ~15 min | — |
| 8 | `swipe experiment run <name>` | see [Experiments](#experiments) | ~60–80 h for the six that train | ~5 GB |
| 9 | `swipe plot`, then `results.ipynb` | anything above | minutes | — |

Notes:

- **Stopping and resuming.** Training steps 2, 4 and 5 can be stopped and restarted. Each continues from its own last checkpoint (`resume = true` in its config). To start over, delete `Final/runs/<kind>/main/`, or train under a new `--run-name`.
- **Parallel steps.** Steps 2 and 5 are independent and can run on different machines.
- **Ablation dependencies.** The encoder ablations depend only on step 1, and the decoder ablations only on step 3.
- **Background runs.** For long runs, start the command with `nohup`, or inside `tmux` or `screen`. Progress is appended to `metrics.jsonl` in the run directory.

## Where outputs go, and which checkpoints are used

Every command writes one run directory:

```
Final/runs/[dry_run/]<kind>/<name>/      kind: data, encoder, decoder, lm, rerank, eval, experiments
  config.json      the resolved configuration and the command line
  meta.json        status (running/done/failed), device, git commit, versions, times, input checkpoints with hashes
  metrics.jsonl    one JSON record per logged step or epoch
  summary.json     the result rows (method, split, top-1/3/10, n, ...) and any selected value such as α
  checkpoints/     for training runs
  artifacts/       candidate sets (.jsonl), alpha.json, ...
```

The demo, `evaluate`, `tune-alpha` and the experiments all find their models the same way:

- **Encoder and decoder.** The `main` run in `Final/runs/` comes first. If there is none, the root `checkpoints/` is used.
- **Language model.** The finished `final/` checkpoint of the `main` LM run is used, or else one in the root `checkpoints/context_lm/`. If no run has finished, the newest partial `checkpoint-*` is used and labelled with its epoch. If there is none, swipes are scored alone.
- **α.** The α tuned for exactly these models (matched by checkpoint hashes) is used. Otherwise `lm.rerank.alpha` from the config is used and labelled *untuned*.

A dry run's models are used only by other dry runs.

## The language model on its own

`python -m swipe.context` is the LM's own command line, carried over from `P3/context_lm`. Run it from the repository root. The unified commands (`swipe train-lm`, `swipe evaluate --lm`, `swipe tune-alpha`) cover the same steps and write `Final/runs/`. This one writes to `checkpoints/context_lm/` and `cache/context_lm/` instead.

```bash
LM=Final/runs/lm/main/checkpoints/final

python -m swipe.context prepare                                       # sentences -> cache/context_lm/corpus.json
python -m swipe.context train                                         # LoRA fine-tuning -> checkpoints/context_lm/
python -m swipe.context evaluate --model $LM --out /tmp/lm_eval.json  # perplexity, next-word accuracy
python -m swipe.context score --model $LM "I left my keys over" there their "they're"
python -m swipe.context rerank --model $LM \
    Final/runs/rerank/encoder_decoder/artifacts/candidates_encoder_decoder_val.jsonl \
    Final/runs/rerank/encoder_decoder/artifacts/candidates_encoder_decoder_test.jsonl
```

Override settings with `--set section.field=value`. The sections are `lm`, `data`, `lora`, `train`, `eval` and `rerank`, e.g. `--set train.epochs=1 --set lora.enabled=false`. You can also pass a JSON file of the same shape with `--config FILE`. Without `--model`, it uses `checkpoints/context_lm/final` if that exists, and otherwise the pretrained `distilbert/distilgpt2`.

## Tests

```bash
cd Final
pytest -m "not slow"     # ~2 min on the CPU
pytest                   # also runs every CLI command and experiment end to end at tiny sizes (~20 min, uses MPS/CUDA)
pytest tests/test_demo.py -k sentence    # one file or test
```

The fast tests check:

- that the package reproduces `P3/model.ipynb` exactly: preprocessing, encoder, decoder, losses, beam search and LM scores;
- the configs and the `runs/` format;
- the pipeline;
- plotting;
- the demo.

Tests that need `cache/`, `checkpoints/` or the Hugging Face cache skip themselves when those are missing. The markers are `slow` (end-to-end commands) and `data` (needs cached data).

## The P3 reference implementation

`P3/` is the earlier version of the project, kept as the reference that `Final/` was checked against.

- **`P3/model.ipynb`**: the original end-to-end notebook. In order, it covers dataset loading and preprocessing, the encoder and its training, the decoder, the lexicon and trie beam search, and (from cell 31) the DistilGPT2 rerank and α tuning. Set `DRY_RUN = True` in cell 16 for a quick pass. It reads and writes the root `cache/` and `checkpoints/`. Open it with `jupyter lab P3/model.ipynb` after installing the requirements above.
- **`P3/context_lm/`**: the original LM package, with its own [README](P3/context_lm/README.md), which details the data preparation, fine-tuning, scoring and α tuning. Use it as `PYTHONPATH=P3 python -m context_lm <prepare|train|evaluate|score|rerank>`, with the same arguments as `python -m swipe.context`.
- **`P3/tests/`**: run with `python -m pytest P3/tests` (about 1 minute, CPU).

## Other material

- **[Final/legacy/prototype/](Final/legacy/prototype/)**: the first Colab prototype, a closed-vocabulary 1D-CNN classifier, kept unchanged. Its model is re-run as the `baseline_prototype` experiment, so you do not need to run the notebook itself.
- **[Final/presentation/](Final/presentation/)**: the slides (`Swipe Keyboard Decoder.pptx`), the talk outline (`outline.md`) and the figures (`img/`).
  - `trace_replay/` holds the NumPy-only scripts that traced one test swipe through every stage to make the slide figures:
    - `python trace_one.py <test-index>` writes `trace_<i>.json`;
    - `figs.py` and `figs2.py` draw the figures.
  - These scripts are not part of the package. They read the models from hard-coded `/mnt/user-data/uploads/...` paths. To re-run them, edit `P`/`U` in `swipe_np.py` and `lm_np.py` to point at this repository and at the DistilGPT2 weights, then run them from inside `trace_replay/`.

## Environment variables

| Variable | Effect |
|---|---|
| `SWIPE_DEVICE` | `cuda`, `mps` or `cpu`. Same as `--device`. |
| `HF_HUB_OFFLINE=1` | Use only the local Hugging Face cache, once the dataset and DistilGPT2 have been downloaded. |
| `RUNS_ROOT` | The runs directory `results.ipynb` reads (relative to `Final/`; default `runs`). |
| `PYTORCH_ENABLE_MPS_FALLBACK` | Set to `1` by the CLI automatically, so operations missing on MPS run on the CPU. |

## Troubleshooting and limitations

- **The first command is slow.** On first use, it downloads the dataset and wordlist and builds `cache/` and the lexicon bundle. Later runs reuse them.
- **`unknown setting ...`.** A `--set` key does not exist. Check the spelling against the TOML file. The key's first part is the file name.
- **The demo window doesn't open.** Tkinter is missing (see [Setup](#setup)). `swipe demo --dry-run` works without a display.
- **`status` says *untuned* α.** The models changed since `tune-alpha` was last run. Run `swipe tune-alpha` again.
- **Optimistic vocabulary.** Following the paper's protocol, every method's lexicon includes the validation and test target words. The numbers are therefore higher than an open-vocabulary keyboard would get.
- **Mouse input is not a finger.** Mouse swipes differ from recorded touches in speed, jitter and how they start and end, so they can decode worse than test swipes.
- **The LM can only reorder.** It reranks the beam's top-k. A word the beam misses cannot be recovered.
