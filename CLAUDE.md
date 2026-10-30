# Instructions for Claude (and any human) working in this repository

This repository measures **energy per useful prediction** of neural-operator inference (PhD of Hamza Essaoui,
supervisors Soliman El Kabir and Somdatta Goswami). Results go into peer-reviewed papers: **no number without a run,
no run without provenance.**

## How to run

```bash
pip install -r requirements.txt
python run.py --data darcy --quick                       # smoke test, ~2 min, never used in the paper
python run.py --data darcy --seeds 0 1 2                 # full protocol, 3 training seeds
python run.py --data pfm1 --seeds 0 1 2 --stages accuracy batch sensitivity
```

`--seed 0` reloads the reference weights (`fno_darcy.pt`, `fno_rupture.pt`); seeds 1 and 2 train new weights
(`*_s1.pt`, `*_s2.pt`) once, then reload them. The data split is fixed by `--data-seed` (keep 0).

### In Google Colab, driven through the Colab MCP server

1. The user opens `notebooks/colab_runner.ipynb` in Colab and selects the GPU (T4, L4, A100, RTX PRO 6000).
2. Run its cells in order: GPU check, Drive mount, clone or pull this repo, install, then the `run.py` command.
3. Results land in `MyDrive/These_FNO_inference/results/` (Drive). Do not download zips.
4. When finished: report the `run_id`s and the `status` column of `results/index.csv`, then ask the user to
   disconnect the runtime (Colab compute units are limited).

## Protocol rules (do not change without the user's explicit approval)

- True idle power is measured once at the start, before any GPU computation (`run.py` does it). Never move it.
- FP32 means FP32: TF32 is disabled (`fnobench/env.py`).
- Each configuration is measured twice, interleaved (A,B,C,A,B,C); the spread is the A/A band.
  Differences smaller than the A/A band are not reported as effects.
- Raw GPU energy is the primary figure; dynamic energy (raw minus idle x time) is secondary.
- Tolerances are declared before running (`tolerances` in each dataset). Never tune them after seeing results.
- Emulated formats (`*_emul`) give accuracy only; their speed and energy are never reported.
- `--quick` results are smoke tests and never enter a table of the paper.
- Weights: `meta.json` records the sha256 and whether it matches the reference weights. A mismatch makes the
  run not comparable with v3/v4; say so explicitly.
- If a run ends with `ok_with_errors` or `failed`, report the errors from `meta.json` / `log.txt` verbatim.
  Never re-run silently until the numbers look better; never delete a run directory.

## Reporting results

- Quote numbers from the CSV files of a named `run_id`, with the GPU, batch size, seed and commit.
- Across seeds, report median and range (or 95 % interval once there are enough runs), not the best seed.
- Keep the unit and the denominator explicit (mJ per prediction, per useful prediction, ms per batch).

## Adding a dataset

Copy `fnobench/data/_template.py`, fill in `load`, register it in `fnobench/data/__init__.py`.
Record source, DOI or URL, licence and version in `info`. Split deterministically. Normalize with training
statistics only. Pick `task="field"` (useful if relative L2 < tolerance) or `task="crack"` (decision metrics).
Run `python run.py --data <name> --quick` and `pytest -q` before any full run.

## Adding a model

Add the class in `fnobench/models.py` and a branch in `build_model`. If it uses layer types other than
`nn.Conv2d` and `SpectralConv2d`, add them to `QUANT_TYPES` in `fnobench/precision.py`, otherwise low-precision
emulation silently skips them.

## Files

- `run.py`: command line, one run per seed, writes `<out>/runs/<run_id>/` and `<out>/index.csv`.
- `fnobench/`: energy (NVML), models, precision formats, execution variants, benchmark, metrics, tasks, data.
- `notebooks/colab_runner.ipynb`: thin Colab wrapper around `run.py`.
- `scripts/hf_sync.py`: push weights and results to a private Hugging Face repo (token read from `HF_TOKEN`).
- Secrets (GitHub token, Hugging Face token) live in Colab secrets or environment variables, never in the repo.
