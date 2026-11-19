"""F5: render data/proc/f5.csv and data/proc/f5_lines.csv as out/f5.pdf, with
out/f5.provenance.txt.

P_t against the step t on the 16x16 torus at beta = 1: the noiseless walk, and
the average of 32 noisy runs at p = 0.01, with the long-time limit P_closed, the
noiseless time average P0bar and the uniform level 1/N as reference lines.
Drawing only; the numbers come from scripts/run_s6.py.
"""
import csv
import glob
import os
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SRC = os.path.join('data', 'proc', 'f5.csv')
SRC_LINES = os.path.join('data', 'proc', 'f5_lines.csv')
OUT = os.path.join('out', 'f5.pdf')
OUT_PROV = os.path.join('out', 'f5.provenance.txt')


def main():
    with open(SRC, newline='') as fh:
        rows = list(csv.DictReader(fh))
    with open(SRC_LINES, newline='') as fh:
        lines = {r['name']: float(r['value']) for r in csv.DictReader(fh)}

    def col(key):
        return np.array([float(r[key]) for r in rows])

    t = col('t')
    fig, ax = plt.subplots()
    # The noiseless P_t oscillates between 0 and 0.98 with a period of about 70
    # steps, so on a log axis its last decade is a dense band; a thin line keeps
    # the noisy average visible through it.
    ax.plot(t, col('P_noiseless'), linewidth=0.5, label='noiseless walk, $p = 0$')
    ax.plot(t, col('P_avg'), label='average of 32 runs, $p = 0.01$')
    ax.axhline(lines['Pbar0'], linestyle='-.', color='gray',
               label=r'noiseless time average $\bar{P}_0$')
    ax.axhline(lines['P_closed'], linestyle='--', color='black',
               label=r'long-time limit $P_{\mathrm{closed}}$')
    ax.axhline(lines['uniform'], linestyle=':', color='gray', label='uniform level 1/256')
    ax.set_xscale('log')
    ax.set_xlim(1, t[-1])
    # Start just below zero so the uniform level 1/256 is not drawn on the axis.
    ax.set_ylim(-0.02, 1)
    ax.set_xlabel('step $t$')
    ax.set_ylabel('success probability $P_t$')
    ax.legend(loc='upper right')
    os.makedirs('out', exist_ok=True)
    fig.savefig(OUT)

    raw_commits = set()
    for path in glob.glob(os.path.join('data', 'raw', 's3', 'ploop0_r*.npz')):
        with np.load(path) as f:
            raw_commits.add(str(f['commit']))
    head = subprocess.run(['git', 'describe', '--always', '--dirty', '--abbrev=40'],
                          capture_output=True, text=True).stdout.strip() or 'unknown'
    with open(OUT_PROV, 'w') as fh:
        fh.write('artifact: F5\n')
        fh.write('scripts: scripts/run_s6.py (compute), figures/fig_f5.py (render)\n')
        fh.write(f'data files: {SRC}, {SRC_LINES}; the run average from '
                 'data/raw/s3/ploop0_r*.npz\n')
        fh.write('graph: 16x16 torus, marked (8, 8), beta = 1 (ell = 4/256)\n')
        fh.write('noiseless walk: U_E applied to psi0, t = 1 ... 6000\n')
        fh.write('run average: mean P_t of the 32 S3 runs at p = 0.01, p_loop = 0, T = 6000; '
                 'run r drew its edges from seed 12345 + r\n')
        fh.write('reference values: P_closed (Section 6.3), Pbar0 (Section 6.5, Schur form), 1/N\n')
        fh.write(f'raw runs computed at commit(s): {", ".join(sorted(raw_commits))}\n')
        fh.write(f'rendered at commit: {head}\n')
    print('wrote', OUT, OUT_PROV)


if __name__ == '__main__':
    main()
