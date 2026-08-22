# Computational Physics — Stochastic Methods

A portfolio of numerical experiments in stochastic and computational physics, implemented in Python.

The repository focuses on the complete scientific-computing workflow:

**physical problem › mathematical model › numerical method › implementation › validation › uncertainty analysis › interpretation**

## Projects

### Monte Carlo Integration and Importance Sampling

Comparison of uniform Monte Carlo integration with importance sampling for

I = integral from 0 to 1 of exp(-x^2) dx.

The project investigates estimator variance, statistical uncertainty, convergence, and computational efficiency.

### Planned modules

- Random walks and diffusion
- Radioactive decay
- Variational Monte Carlo
- Lennard–Jones particle systems

## Technologies

Python · NumPy · Matplotlib · pytest · Git · GitHub Actions

## Repository structure

- `src/` — reusable numerical algorithms
- `experiments/` — executable numerical experiments
- `notebooks/` — scientific analysis and interpretation
- `tests/` — numerical and physical validation
- `figures/` — selected visual results
- `results/` — reproducible numerical outputs
