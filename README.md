# Operator Learning of Relativistic and Quantum Mechanics from Single Shifted and Anharmonic Springs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25584350.svg)](https://doi.org/10.5281/zenodo.25584350)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the source code, symbolic theorem proofs, trained PyTorch model checkpoints, and benchmark JSON outputs for variational theory-to-theory operator learning across relativistic ($1/c > 0$) and semiclassical quantum ($\hbar > 0$) mechanics.

Throughout every experiment in this repository, each neural network is trained exclusively on trajectories of a single spring family and evaluated strictly zero-shot on unseen gravitational, electromagnetic, atomic, and molecular potentials. We prove and verify two identifiability theorems characterizing the minimal symmetry breaking required in the training spring. First, within the bilinear potential-jet class of post-Newtonian interactions, a shifted natural-length spring $\frac{1}{2}k(r - r_0)^2$ under generic planar velocity excitation resolves Euler-homogeneity degeneracy across field spins $s \in \{0, 1, 2\}$. Second, within the Gaussian variational formulation of semiclassical quantum mechanics, any polynomial spring of degree $2d$ truncates spatial convolution at moment order $2d$: shifted harmonic springs ($d=1$) leave even the second moment scale-degenerate, whereas one quartic anharmonic spring ($d=2$) uniquely identifies Planck's constant $\hbar$, width inertia $c_{\mathrm{kin}}$, and the second and fourth smearing moments $(\mu_2, \mu_4)$ while moments $\mu_{2n}$ ($n \ge 3$) require polynomial degree at least $2n$ (or a non-polynomial potential to unlock all moments simultaneously).

## Summary of Main Results

### 1. Perturbative and Multi-Body Relativistic Conversion

Trained on two-dimensional harmonic spring orbits ($v \le 0.909c$) by solving the full Euler-Lagrange equations including mixed velocity-position derivatives, the single-particle converter recovers $-mc^2\sqrt{1 - v^2/c^2} + mc^2$ within $0.357\%$ error and predicts unseen Coulomb rosette precession with root-mean-square error (RMSE) $0.0290$ (versus $1.0650$ for Newtonian mechanics). Trained on two-body shifted springs $\frac{1}{2}k(r - r_0)^2$, the spin-conditioned converter recovers the scalar, electromagnetic Darwin, and general relativistic Einstein, Infeld, and Hoffmann (EIH) coupling constants $(\kappa_0, \kappa_1, \kappa_2) = (0.992, 0.000, -2.904)$ against exact $(+1, 0, -3)$. Aggregating local scalar potentials at each particle node prior to applying the two-body quadratic self-energy (`Node-GNN`) algebraically generates the three-body EIH cross-couplings without three-body parameters, achieving zero-shot RMSE $0.0193$ on the Figure-8 choreography versus $0.3376$ for a pairwise sum (`Edge-GNN`).

![Figure 1](figures/fig1_relativity_hierarchy.png)

### 2. Non-Perturbative Black Hole Metric Discovery from Parabolic Spring Bowls

Trained solely on trajectories inside smooth, horizon-free parabolic spring bowls ($\Phi \in [-1.775, 0]$, $v \le 0.551c$) in canonical Legendre-dual momentum coordinates, `MetricConverterNN` recovers the isotropic Schwarzschild lapse $A(\Phi)$ with mean absolute error (MAE) $0.0030$. Extrapolating outside the spring domain to the root of the unregularized lapse factor $\alpha_\theta(\Phi_{\mathrm{H}}) = 0$ locates an emergent event horizon at circumferential radius $R_{\mathrm{H}} = 2.0479\,GM/c^2$ (exact $2.0000\,GM/c^2$, $2.4\%$ error). Applied zero-shot to a point-mass gravitational potential $\Phi = -GM/r$, the spring-trained metric reproduces zoom-whirl orbits (RMSE $0.3094$ versus `1PN` $7.3405$), innermost stable circular orbit (ISCO) plunge into the horizon ($0.1027$ versus `1PN` $2.3156$), $153.5^\circ$ photon-sphere boomerang lensing ($0.0785$ versus $6.5026$ for an unstructured MLP), and parameter-free two-body Effective-One-Body (EOB) plunge evaluated against the exact Schwarzschild-metric EOB reference ($0.0435$ versus `1PN` EIH $1.1614$).

![Figure 2](figures/fig2_nonperturbative_blackhole.png)

### 3. Semiclassical Quantum Mechanics and Moment-Hierarchy Verification against Exact TDSE

Trained on 140 short coherent trajectories ($T \in [0.10, 0.18]$) of one quartic anharmonic spring solved by the exact unitary Split-Step Fast Fourier Transform Time-Dependent Schrodinger Equation (TDSE) with hidden constants $m = 1.0, \hbar = 0.6000$ and initialized at the classical limit with a flat uniform box kernel, `QuantumLagrangianConverterNN` approximately recovers the Heisenberg uncertainty barrier $\hbar^2/(8m\sigma^2)$ with emergent Planck constant $\hbar_{\mathrm{learned}} = 0.6085$ ($1.41\%$ error) and smearing moments $\mu_2 = 0.9915$ ($0.85\%$ error) and $\mu_4 = 3.3552$ (versus Gaussian $3.0000$, with $\mu_{\ge 6}$ regularized by stencil non-negativity and smoothness in accordance with Theorem 2). Evaluated zero-shot against exact TDSE expectation trajectories on unseen non-polynomial potentials, the learned operator approximates wavepacket centroid crossing across a classically forbidden barrier via effective barrier lowering, prevents Coulomb nuclear collapse (where $O(\hbar^2)$ Taylor perturbation fails with opposite sign), and tracks spontaneous Morse zero-point bond expansion from rest and double-well centroid transitions.

![Figure 3](figures/fig3_quantum_tdse.png)

## Quickstart and Reproducibility

Install Python 3.10 or newer and the required scientific packages:

```bash
pip install -r requirements.txt
```

Run the verification suite (~2.5 minutes), which executes all four SymPy symbolic proofs and regenerates Figures 1 to 3 from the archived checkpoints:

```bash
python reproduce_all.py --verify
```

To retrain every spring-only neural operator from scratch and regenerate all benchmark JSON files and figures:

```bash
python reproduce_all.py --full
```

## Repository Structure

| Path | Description |
| :--- | :--- |
| `reproduce_all.py` | Master CLI script for symbolic verification (`--verify`) and full retraining (`--full`) |
| `verify_2body_theory.py` | SymPy proof of Theorem 1 (monomial spring degeneracy and bilinear 1-jet identifiability) |
| `verify_nbody_theory.py` | SymPy proof of node-level three-body EIH coupling emergence |
| `verify_nonperturbative_theory.py` | SymPy proof of 1PN ISCO absence and canonical 1PN EOB-to-EIH equivalence |
| `verify_quantum_theory.py` | SymPy proof of Dirac-Frenkel wavepacket Lagrangian and Theorem 2 (polynomial moment hierarchy) |
| `physics.py`, `models.py`, `run_experiment.py` | Single-particle Special Relativity simulator and Lagrangian converter |
| `two_body_physics.py`, `two_body_models.py`, `run_2body_research.py`, `fix_exp2_spin.py` | Two-body arbitrary potential and spin $s \in \{0, 1, 2\}$ converters |
| `run_nbody_research.py` | Zero-shot $2 \to N$ body `Node-GNN` versus `Edge-GNN` experiments |
| `nonperturbative_models.py`, `run_nonperturbative_research.py`, `polish_and_eval_nonperturbative.py` | Canonical Lorentzian metric discovery and zero-shot black hole benchmarks |
| `run_quantum_converter_research.py` | Unitary Split-Step FFT TDSE solver and `QuantumLagrangianConverterNN` |
| `generate_figures.py`, `figures/` | Reproduction script and 300-DPI summary figures |
| `outputs*/` | Archived JSON metrics and trained PyTorch checkpoints (`.pt`) for all spring-trained models |
| `CITATION.cff`, `.zenodo.json`, `LICENSE` | Citation metadata, CERN Zenodo release configuration, and MIT License |

## Citation

If you use this code or the accompanying symbolic proofs, please cite Yusuke Imai (Aarhus University), Zenodo DOI: [10.5281/zenodo.25584350](https://doi.org/10.5281/zenodo.25584350) (`CITATION.cff`).

## License

Released under the [MIT License](LICENSE).
