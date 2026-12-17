# Percolated Lackadaisical Quantum-Walk Search

Simulation, exact-channel, and closed-form analysis code and data accompanying:

> **Long-time success probability of lackadaisical quantum-walk search under dynamic broken-link noise** (tentative title)  
> Franklin de Lima Marquezino, Gabriel Mauricio Oswald Vieira, Nelson Maculan, and Tony Newton (in alphabetical order of first name)

The central results of this repository were obtained independently by Franklin de Lima Marquezino, Gabriel Mauricio Oswald Vieira and Nelson Maculan, and by Tony Newton; the four then decided to merge their work into a joint manuscript. The code and data up to commit `87ef156` (14 December 2026) were developed by Marquezino, Vieira and Maculan before the collaboration began; from then on, the repository is open to contributions from all four authors. Tony Newton also developed his own verification software independently, and both codes will be used to cross-check the results of the joint manuscript.

## Overview

This repository implements the lackadaisical flip-flop Grover quantum-walk search under dynamic percolation (broken-link) noise and optional per-step self-loop failures on arbitrary finite connected simple graphs, using two engines (`src/lqw.py`) and the trapped-subspace closed-form machinery (`src/attract.py`):

- **State-vector Monte Carlo** on graphs up to $N = 1024$ ($D = 11264$ on the 10-cube), including long-time block-averaged relaxation runs under self-loop failure.
- **Exact percolation-averaged superoperator** $\Phi$ (and $\Phi_{\mathrm{loop}}$) on small graphs via per-edge/per-vertex convex-combination mixing and repeated squaring.
- **Trapped-subspace closed forms** ($P_{\mathrm{closed}}$ from $T_+$ and $T_-$, $P_{\mathrm{loop}}$ from $T_{\mathrm{free}}$) and the noiseless Cesàro time average $\bar{P}_0$ via complex Schur decomposition.

All raw run archives (`data/raw/`) and processed tables (`data/proc/`) used in the paper are committed in this repository. Computing (`scripts/`) and rendering (`figures/`) are kept strictly separate.

## Manuscript Artifacts

| Make target | Output in `out/` | Paper artifact | Description |
|---|---|---|---|
| `make f5` | `out/f5.pdf` | **Figure 1** | Time trace $P_t$ ($t = 1 \dots 6000$) on the $16\times 16$ torus at $\beta = 1$: noiseless walk vs. 32-run noisy average ($p = 0.01$), with $P_{\mathrm{closed}}$, $\bar{P}_0$, and $1/256$ |
| `make t1` | `out/t1_short.tex`, `out/t1_loop.tex`, `out/t1.tex`, `out/t1.csv` | **Tables 1 & 2** | Trapped-subspace dimensions, fixed-point counts, closed forms vs. exact channel limits ($p = 0.3$), and $\bar{P}_0$ on six small graphs (`t1_short.tex`) plus two self-loop failure rows (`t1_loop.tex`) |
| `make f1` | `out/f1.pdf` | **Figure 2** | Plateau success probability vs. $\beta = \ell N / d$ on the $16\times 16$ torus and 10-cube ($p = 0.01$), exact finite-$N$ curves, and $\beta/(1+\beta)^2$ |
| `make f2` | `out/f2.pdf` | **Figure 3** | Coherent peak, fixed-time plateau ($t \approx 6000$), and relaxed plateau vs. self-loop failure rate $p_{\mathrm{loop}}$ on the $16\times 16$ torus, with $P_{\mathrm{loop}}$ and $1/256$ |
| `make all` | all of the above + `*.provenance.txt` | **All** | Builds all tables, figures, and provenance sidecars into `out/` |

## Setup

Requires **Python 3.11+**:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

To render all manuscript tables and figures into `out/` directly from the committed `data/proc/` tables:

```bash
touch data/proc/*.csv
make PYTHON=.venv/bin/python3 all
```

*(Note: `git clone` does not preserve file modification times; `touch data/proc/*.csv` ensures `make` sees the committed processed tables as up to date rather than re-running `scripts/run_s1.py`.)*

## Running the Test Suite

Check C4 (`tests/test_c4_published.py`) verifies step-by-step operator agreement to machine precision against the published implementation of G. M. Oswald Vieira, N. Maculan, and F. de Lima Marquezino, *Quantum Inf. Process.* **25**, 183 (2026), and intentionally fails if `pubrepo/` is not present. Clone that repository into `pubrepo/` once before running `make test`:

```bash
git clone https://github.com/Marquezino/NoiseLackadaisicalQW.git pubrepo
git -C pubrepo checkout 21bb4e4d64fea63216df491abd880db822878c83
make PYTHON=.venv/bin/python3 test
```

`make test` runs all unit, data-integrity, and literature checks in `tests/`, and executes all four notebooks in `notebooks/` from a clean kernel (~2 minutes).

## Repository Layout

- `src/` — core walk operators, Monte Carlo & exact-channel engines (`lqw.py`), and subspace/closed-form routines (`attract.py`).
- `scripts/` — computation and raw-to-processed aggregation scripts (`run_s1.py`, `run_s2.py`, `run_s3.py`, `run_s6.py`).
- `figures/` — table and figure rendering scripts (`tab_t1.py`, `fig_f1.py`, `fig_f2.py`, `fig_f5.py`).
- `data/raw/` — committed `.npz` simulation outputs (`s2/`, `s3/`, `s3long/`).
- `data/proc/` — processed `.csv` inputs consumed by `figures/`.
- `notebooks/` — self-contained explainer notebooks: start with `primer.ipynb`, then `explainer.ipynb`, `s2_explainer.ipynb`, `s3_explainer.ipynb`.
- `tests/` — automated verification suite (`C1`–`C15`, table-piece checks, and notebook checks).
- `verification-code/` — independent prototype scripts used during initial verification.

## License

Released under the [BSD 3-Clause License](LICENSE).
