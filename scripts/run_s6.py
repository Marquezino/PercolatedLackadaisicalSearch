"""S6: the numbers of the time trace F5, on the 16x16 torus at beta = 1
(Section 6.8), written to data/proc/f5.csv and data/proc/f5_lines.csv.

Two curves of P_t against the step t, t = 1, ..., 6000:
  - the noiseless walk (p = 0): U_E applied to psi0 one step at a time;
  - the average of the 32 S3 runs at p = 0.01 and p_loop = 0, read from
    data/raw/s3/ (no new Monte Carlo; run r used seed 12345 + r).
And three reference values:
  - P_closed (Section 6.3), the long-time limit under noise;
  - P0bar (Section 6.5), the time average of the noiseless P_t;
  - the uniform level 1/N.

Usage, from the repository root:

    python3 scripts/run_s6.py          (a few seconds)

Computing only; the figure is drawn by figures/fig_f5.py.
"""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attract import closed_form, noiseless_time_average
from src.lqw import ArcGraph, torus2d

L = 16                     # Section 2, F5: the 16x16 torus
N = L * L
MARKED = (L // 2, L // 2)  # Section 3
BETA = 1.0                 # ell = beta d / N = 4/N
P = 0.01                   # noise rate of the S3 runs shown
RUNS = 32                  # S3 runs per point
T = 6000                   # S3 run length at p_loop = 0

RAW_S3 = os.path.join('data', 'raw', 's3')
OUT = os.path.join('data', 'proc', 'f5.csv')
OUT_LINES = os.path.join('data', 'proc', 'f5_lines.csv')


def walk():
    """The ArcGraph of the 16x16 torus at beta = 1: ell = beta d / N."""
    G = torus2d(L)
    return ArcGraph(G, MARKED, BETA * G.degree(MARKED) / N)


def noiseless_trace(A, steps):
    """P_t of the noiseless walk for t = 1, ..., steps: every edge intact, so
    each step applies U_E to the state once."""
    all_intact = np.ones(A.E, dtype=bool)
    psi = A.psi0()
    P_t = np.empty(steps)
    for t in range(steps):
        psi = A.step(psi, all_intact)
        P_t[t] = A.success(psi)
    return P_t


def run_average():
    """The mean P_t of the 32 S3 runs at p_loop = 0.  Each file is checked to be
    the run F5 claims to show before it is used."""
    runs = []
    for r in range(RUNS):
        path = os.path.join(RAW_S3, f'ploop0_r{r}.npz')
        with np.load(path) as f:
            if (float(f['p_loop']), float(f['p']), float(f['beta']), int(f['T'])) != (0.0, P, BETA, T):
                sys.exit(f'{path} is not a run at p_loop = 0, p = {P}, beta = {BETA}, T = {T}')
            runs.append(f['P_t'])
    return np.mean(runs, axis=0)


def main():
    A = walk()
    noiseless = noiseless_trace(A, T)
    average = run_average()
    lines = {'P_closed': closed_form(A)['P'],
             'Pbar0': noiseless_time_average(A),
             'uniform': 1 / N}

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['t', 'P_noiseless', 'P_avg'])
        for t in range(T):
            writer.writerow([t + 1, f'{noiseless[t]:.15g}', f'{average[t]:.15g}'])
    with open(OUT_LINES, 'w', newline='') as fh:
        writer = csv.writer(fh)
        writer.writerow(['name', 'value'])
        for name, value in lines.items():
            writer.writerow([name, repr(float(value))])

    print(f'noiseless: first maximum {noiseless[:150].max():.4f} at t = {int(noiseless[:150].argmax()) + 1};'
          f' time average over the {T} steps {noiseless.mean():.4f}')
    print(f'average of {RUNS} runs: peak {average.max():.4f} at t = {int(average.argmax()) + 1};'
          f' mean of the last 10% {average[-T // 10:].mean():.4f}')
    print('reference values: ' + ', '.join(f'{k} = {v:.6f}' for k, v in lines.items()))
    print('wrote', OUT, OUT_LINES)


if __name__ == '__main__':
    main()
