# Noise-Calibrated Adaptive LISTA (NCAL)

Robust sparse recovery from compressed measurements under unknown Gaussian and impulsive noise, by unrolling Huber-reweighted ISTA with a MAD-based noise estimate conditioning thresholds and Huber delta per layer.

## Files
- `model.py` — PlainLISTA and NCAL (corresponds to Algorithm 1 in the paper)
- `train.py` — Adam training loop
- `eval.py` — ISTA, FISTA, Huber-ISTA, OMP baselines and NMSE metric
- `run_experiment.py` — full pipeline: datasets, training, sweeps, ablations, figures

## Run
```bash
OMP_NUM_THREADS=1 ~/workspace/paper-env/bin/python run_experiment.py
```
Outputs `results/results.json` and PDFs in `figs/`. Seed 42, CPU only, `torch.set_num_threads(1)`.

Datasets: synthetic Bernoulli–Gaussian sparse signals (standard CS benchmark), sklearn Digits (UCI, 8×8), 20 Newsgroups TF-IDF (fetch_20newsgroups). Small-scale validation; see paper draft note.
