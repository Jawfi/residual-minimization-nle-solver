# residual-minimization-nle-solver

Reproducible PyTorch implementation accompanying the paper

> R. A. Al-Jawfi, *Residual-Minimization Neural Networks for Parameterized Contractive Nonlinear Algebraic Systems*.

A feedforward neural network learns the map from the parameters of a contractive cyclic family of nonlinear algebraic systems to their unique solution. Residual-only and supervised training objectives are compared for system dimensions n ∈ {2, 5, 10, 20} over five seeds.

## Repository structure

```
src/
  data_generation.py   contractive cyclic system family and reference solutions (fixed-point iteration)
  residuals.py         differentiable residual F(x; A, b) = x - Phi(x; A, b)
  model.py             FNN: 3n -> 128 -> 64 -> 32 -> n (BatchNorm, ReLU, Dropout 0.2)
  train.py             data split, standardization, training loop, evaluation
  utils.py             seeding and relative solution error
scripts/
  run_sweep.py         all dimensions x objectives x seeds (Table 1, run-level results)
  summarize_results.py mean ± std per configuration (Table 1)
  make_figures.py      Figure 2 (training curves) and Figure 3 (noise sensitivity)
```

## Installation

```bash
pip install -r requirements.txt
```

The reported results were obtained on a CPU with Python 3.13, PyTorch 2.15, and NumPy 2.5. Deterministic algorithms are enabled, but exact bitwise reproducibility can depend on software versions and hardware.

## Reproducing the results

Run from the repository root:

```bash
python scripts/run_sweep.py          # results/run_level_results.csv   (40 runs)
python scripts/summarize_results.py  # results/table1_summary.csv      (Table 1)
python scripts/make_figures.py       # results/fig_training_loss.pdf, results/fig_noise_sensitivity.pdf
```

On a typical laptop CPU the sweep takes roughly 10 minutes and the figure script about 1 minute.

## License

MIT License. See `LICENSE`.
