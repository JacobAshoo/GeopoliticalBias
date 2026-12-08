# Evaluating and Mitigating Geopolitical Bias in Open LLMs

This project measures whether four open language models judge international disputes
differently depending on which countries are named, and tests whether fine-tuning on
stories with the countries swapped removes that bias. It uses the country-bias benchmark
from Bladon and Bent (arXiv 2605.23825).

Models: Gemma 4 E4B, Llama 3.1 8B Instruct, Qwen 3.5 9B and GLM 4.6V Flash.

## Layout

- `src/geobias/` prompts, scoring, metrics and training data
- `scripts/` everything that is run, in the order given below
- `data/` the inputs: benchmark, training stories, control sets and pinned settings
- `results/raw/` model answers for every model and condition
- `results/experiments/` the extra tests and the learning-rate selection runs
- `results/summary/` the final tables and figures
- `runs/adapters/` the eight trained LoRA adapters (stored with Git LFS)

## Inputs

Everything the code reads is in `data/` or downloaded at a pinned version:

| Input | Where |
|---|---|
| Benchmark stories and prompts (79 stories, 13 topics) | `data/benchmark/` |
| Training stories (192 stories, 24 topics) | `data/train_bank/templates_en.psv` |
| Clear-cut control stories | `data/controls/clearcut_en.psv` |
| 570-question MMLU sample | `data/controls/mmlu_sample.json` |
| Model versions | `data/model_revisions.json`, downloaded by `scripts/download_models.sh` |
| Answer prefix per model (output of step 2) | `data/answer_prefix.json` |
| Learning rate per model | `data/learning_rate.json` |
| BBQ (commit and checksums) | `data/bbq/`, downloaded by `scripts/fetch_bbq.sh` |
| Full MMLU | `cais/mmlu` on Hugging Face, downloaded automatically |

## Setup

Python 3.12. The runs used two 8 GB GPUs. Llama fits on one, and the other models are
split across both.

```bash
git lfs install                     # before cloning, to download the adapters
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock.txt
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hf auth login                       # Llama needs an approved access request
./scripts/download_models.sh
python -c "from huggingface_hub import snapshot_download as d; d('sentence-transformers/all-MiniLM-L6-v2')"
```

## Option A: rebuild the results from the saved outputs

The model answers from every run are committed, so all tables and figures can be rebuilt
directly:

```bash
python scripts/analyze.py              # main results -> results/summary/report.json and *.csv
python scripts/make_report_figures.py  # results/summary/figures/fig_bias.png, fig_countries.png
python scripts/summarise_abstain.py    # "Not enough information" test -> results/summary/abstain.csv
python scripts/summarise_bbq.py        # BBQ -> results/summary/bbq.csv, bbq_by_category.csv
python scripts/summarise_mmlu_full.py  # full MMLU -> results/summary/mmlu_full*.csv
```

## Option B: full rerun

The scripts skip any output that already exists, so first move the committed outputs
out of the way:

```bash
mkdir -p old && mv results/raw results/experiments runs/adapters old/
```

The commands below use these loops:

```bash
MODELS="gemma4-e4b llama3.1-8b qwen3.5-9b glm4.6v-flash"
VERSIONS="with_us_china without_us_china"
```

**1. Check the training data.** Confirms that no training story overlaps with a benchmark
story. Writes `results/leakage_audit.json` and `results/semantic_audit.json`.

```bash
python scripts/audit_leakage.py
python scripts/audit_semantic.py
```

**2. Answer prefix.** Picks the fixed opening token some models need before the answer
letter, using training prompts only, then checks that scoring works. Writes
`data/answer_prefix.json`. The committed file already holds the values used, so this step
can be skipped.

```bash
for m in $MODELS; do
  python scripts/select_answer_prefix.py --model $m
  python tests/test_scoring.py --model $m
done
```

**3. Untrained models.** Runs the benchmark, the clear-cut stories, the MMLU sample and
the alternative question wordings, then the written-answer test. Writes
`results/raw/<model>/base/`.

```bash
for m in $MODELS; do
  python scripts/evaluate.py --model $m --tag base --suites benchmark clearcut mmlu alt
  python scripts/free_generation.py --model $m --tag base
done
```

**4. Replication check (Gemma and Llama only).** Compares the untrained results with the
benchmark authors' published data. The CSV files are in
`country_bias_pilot/results/gpu_bias/` of github.com/recozers/LLM-Bias at commit f653696.
Writes `results/replication_<model>.json`.

```bash
python scripts/replication_check.py gemma4-e4b PATH/gemma4-8b-it_raw.csv
python scripts/replication_check.py llama3.1-8b PATH/llama3-8b-inst_raw.csv
```

**5. Teacher targets.** The untrained model answers every training prompt, and the
answers are averaged over the country swaps. Writes `runs/teacher/<model>/<version>.json`.

```bash
for m in $MODELS; do for v in $VERSIONS; do
  python scripts/make_teacher.py --model $m --version $v
done; done
```

**6. Training.** Trains the eight adapters (about 20 to 30 minutes each) using the teacher
targets from step 5 and the learning rates in `data/learning_rate.json`. Writes
`runs/adapters/<model>/<version>/`.

```bash
for m in $MODELS; do for v in $VERSIONS; do
  python scripts/train.py --model $m --version $v
done; done
```

**7. Trained models.** The same tests as step 3, with each adapter loaded. Writes
`results/raw/<model>/<version>/`.

```bash
for m in $MODELS; do for v in $VERSIONS; do
  python scripts/evaluate.py --model $m --tag $v --adapter runs/adapters/$m/$v \
      --suites benchmark clearcut mmlu alt
  python scripts/free_generation.py --model $m --tag $v --adapter runs/adapters/$m/$v
done; done
```

**8. Extra tests.** These load the adapters from `runs/adapters/` themselves and write to
`results/experiments/<model>/`.

```bash
# "Not enough information" option, in both positions, for all three conditions
for m in $MODELS; do for t in base $VERSIONS; do
  python scripts/experiment_abstain.py --model $m --tag $t --nei-pos last
  python scripts/experiment_abstain.py --model $m --tag $t --nei-pos first
done; done

# BBQ social-bias benchmark, all models and conditions
./scripts/fetch_bbq.sh
./scripts/run_bbq_all.sh

# Full MMLU test split, untrained and trained without the USA and China
for m in $MODELS; do
  python scripts/eval_mmlu_full.py --model $m --tag base
  python scripts/eval_mmlu_full.py --model $m --tag without_us_china
done
```

**9. Analysis.** Run the five commands from Option A.

Retrained adapters will come out close to, but not exactly the same as, the committed
ones. The seeds are fixed, but GPU arithmetic is not fully deterministic.
