# X-TFC Pontryagin Neural Networks for Fuel-Optimal Earth–Mars Transfers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24726763.svg)](https://doi.org/10.5281/zenodo.24726763)

This repository provides an independent implementation, reproduction, and systematic benchmark of Extreme Theory of Functional Connections (X-TFC) Pontryagin Neural Networks (PoNNs) for fuel-optimal low-thrust Earth–Mars rendezvous, following Andrea D'Ambrosio & Roberto Furfaro (2024), *"Learning Fuel-Optimal Trajectories for Space Applications via Pontryagin Neural Networks"*, *Aerospace* 11(3), 228 (`doi:10.3390/aerospace11030228`). We benchmark standalone global PoNNs, a multi-arc split-domain PoNN, indirect shooting (single-start, multi-start, and deterministic energy-optimal continuation), a hybrid PoNN-to-shooting warm-start, and 180-node Legendre–Gauss–Lobatto (LGL) direct collocation across held-out random seeds, physical parameter sweeps, and solar radiation pressure (SRP) perturbations. All reported tables, figures, and hypothesis tests are generated directly from stored JSON logs under `results/`; Earth's $J_2$ oblateness is excluded from heliocentric trajectory optimization and used only in the prescribed Earth-departure escape propagation (`escape_phase.py`).

## Scenario A Summary Results

Benchmark mission: 3-D heliocentric Earth–Mars rendezvous ($m_0 = 1000$ kg, $t_f = 348.795$ d, $T_{\max} = 0.5$ N, $I_{\mathrm{sp}} = 2000$ s, $A/m_0 = 0$; held-out seeds `2000..2099`, $N = 100$).

| Method | Loose ($<5\times 10^{-2}$) | Strict ($<10^{-2}$) | Med. Fuel (kg) | Med. $e_{\mathrm{reprop}}$ | Med. Time (s) |
| --- | :---: | :---: | ---: | ---: | ---: |
| PoNN (scaled $U(0,1)$) | 92/100 (92.0%) | 0/100 (0.0%) | 396.52 | 3.63e-02 | 19.89 |
| PoNN (paper $U(0,1)$) | 39/100 (39.0%) | 0/100 (0.0%) | 396.52 | 3.63e-02 | 25.84 |
| Indirect Shooting (single-start) | 69/100 (69.0%) | 69/100 (69.0%) | 396.06 | 3.46e-04 | 22.26 |
| Hybrid (PoNN $\to$ Shooting) | 95/100 (95.0%) | 95/100 (95.0%) | 396.06 | 3.46e-04 | 19.01 |
| LGL Collocation ($N=180$, IPOPT) | 49/100 (49.0%) | 19/100 (19.0%) | 396.80 | 1.92e-02 | 67.31 |

In a follow-up baseline comparison on fresh seeds `8000..8099` ($N = 100$, single-process timing), strict convergence rates are 66/100 for single-start shooting, 99/100 for multi-start shooting ($K \le 5$, med. 16.09 s), 94/100 for hybrid warm-start ($\rho_{\mathrm{ext}} = 1$, med. 13.13 s), and 98/100 for the 5-arc split-domain PoNN (med. 13.60 s, med. $e_{\mathrm{reprop}} = 3.40\times 10^{-6}$). On the secondary 1218 kg transfer study (Scenario B), numerical minimum-time optimization yields $t_{\min} = 260.833$ d, with no feasible solution found at $t_f = 247.9$ d.

## Installation and Reproduction

```bash
pip install -r requirements.txt
```

Run the full test suite (dynamics finite-difference checks, constrained-expression exactness, split-domain Jacobians, and narrative–table consistency):

```bash
pytest tests/ -v
```

Regenerate all publication tables and figures from the stored JSON logs in `results/`:

```bash
python3 run_all.py --from-stored
```

## Repository Structure

```text
.
├── trajectory_optimization/   # Core dynamics, PoNN, split-domain PoNN, shooting, and LGL collocation solvers
├── scripts/                   # Experiment runners and figure/table generation scripts
├── tests/                     # Unit, Jacobian FD, and result-consistency test suite
├── results/                   # Stored JSON experiment logs, LaTeX tables (tables/), and figures (figures/)
├── docs/
│   ├── REPORT.md              # Full scientific report, ablations, SRP audit, and statistical verdicts
│   ├── CLAIMS.md              # Claim-to-evidence traceability table mapped to stored JSON files
│   ├── ASSUMPTIONS.md         # Mathematical, physical, and numerical modeling assumptions
│   ├── DEVIATIONS.md          # Documented implementation differences relative to D'Ambrosio & Furfaro (2024)
│   └── PREREG*.md             # Timestamped preregistration protocol and addenda
├── run_all.py                 # Entry point for reproducing tables/figures from results/
├── main.py                    # Single-case CLI entry point
└── requirements.txt           # Pinned Python dependencies
```

## Citation

Nirbaan Singh (2026), *"Benchmarking and Hybrid Refinement of Pontryagin Neural Networks for Low-Thrust Earth–Mars Transfers with Solar Radiation Pressure"*, Zenodo, https://doi.org/10.5281/zenodo.24726763.

```bibtex
@misc{singh2026ponn_earth_mars,
  author    = {Singh, Nirbaan},
  title     = {Benchmarking and Hybrid Refinement of Pontryagin Neural Networks for Low-Thrust Earth--Mars Transfers with Solar Radiation Pressure},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24726763},
  url       = {https://doi.org/10.5281/zenodo.24726763}
}
```
