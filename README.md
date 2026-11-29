# fno-energy-bench

Energy per useful prediction for neural-operator inference: one measurement protocol, any dataset, model,
precision and GPU.

Independent research project by Hamza Essaoui ([GitHub](https://github.com/hessaoui)). Tested on NVIDIA T4, L4,
A100 and RTX PRO 6000 GPUs (Google Colab): FP32, FP16, BF16 and real FP8, each in eager mode, with CUDA Graphs
and with `torch.compile`; FP8 and FP4 are also emulated, for accuracy only. Measured: latency P50/P99, GPU energy (NVML, idle-corrected,
A/A noise bands), accuracy and physical decisions changed versus FP32.

**Metric.** E_u = GPU energy / number of predictions that meet a declared physical tolerance.
A configuration that is fast but wrong pays for its wrong answers.

## Quick start

```bash
pip install -r requirements.txt
python run.py --data darcy --quick        # smoke test (CPU or GPU)
python run.py --data darcy --seeds 0 1 2  # full protocol
python run.py --data pfm1                 # phase-field fracture (Hamdi et al.), downloaded once (~11 GB)
```

Every run writes `results/runs/<run_id>/`:

| File | Content |
| --- | --- |
| `meta.json` | GPU, driver, true idle power, protocol, git commit, weights sha256, dataset provenance, errors |
| `accuracy.csv` | accuracy per precision format (field: relative L2; crack: tolerant Dice, crack distance, exit point, decisions changed vs FP32) |
| `bench_batch.csv` | latency P50/P99, raw and dynamic energy, A/A bands, E_u, speed-up vs FP32, per batch size |
| `policy.csv` | lowest-energy configuration within tolerance, per batch size |
| `resolution.csv`, `profile.csv` | resolution sweep with share of peak; kernel-time shares |
| `layer_sensitivity.csv`, `mixed_precision.csv` | crack task: which layers change decisions in FP8 / FP4 |

and appends a line to `results/index.csv`.

## Datasets

| Name | Task | Source |
| --- | --- | --- |
| `darcy` | field | synthetic, finite differences, regenerated from a seed |
| `pfm1` (alias `rupture`) | crack | Hamdi et al., Harvard Dataverse, doi:10.7910/DVN/J9QVSD |

Add a dataset: see `fnobench/data/_template.py` and `CLAUDE.md`.

## Validation

With the reference weights, `python run.py --data darcy --stages accuracy` reproduces notebook v3:
relative L2 0.93 % (FP32), 1.59 % (FP8 e4m3, emulated), 2.44 % (FP8 e5m2), 8.01 % (FP4, 1.5 % useful).

## Licence

MIT (see `LICENSE`).
