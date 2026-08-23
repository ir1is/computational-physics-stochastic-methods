# Random Walks and Diffusion

A two-dimensional random-walk simulation illustrating how microscopic stochastic motion produces macroscopic diffusion.

## Model

Independent walkers start at the origin and perform Gaussian random steps,

\[
\Delta x,\Delta y \sim \mathcal{N}(0,\sigma^2).
\]

For an unbiased two-dimensional random walk,

\[
\langle r^2(t)\rangle = 4Dt.
\]

For the implemented step distribution,

\[
D = \frac{\sigma^2}{2}.
\]

With the default value \(\sigma=1\), the theoretical diffusion coefficient is

\[
D_{\mathrm{theory}} = 0.5.
\]

The simulation estimates the diffusion coefficient from the slope of the mean squared displacement and compares it with this analytical prediction.

## Numerical method

- vectorized simulation of independent 2D random walkers
- reproducible NumPy random generator
- mean squared displacement calculation
- linear estimation of the diffusion coefficient
- direct comparison with the analytical diffusion law

## Run

From the repository root:

```bash
python projects/random_walk_diffusion/run.py

##Outputs

The simulation generates:

results/random_walk_diffusion/msd.csv
figures/random_walk_diffusion/msd_vs_time.png
figures/random_walk_diffusion/walker_spreading.png
Diffusive scaling

Spreading of random walkers

##Validation

The implementation is tested for:

reproducibility with fixed random seeds
zero initial displacement
growth of mean squared displacement with time
agreement of the estimated diffusion coefficient with the theoretical value