"""S2: the plateau against beta on the 16x16 torus and the 10-cube, Monte Carlo
and exact closed form, written to data/raw/s2/ and aggregated into
data/proc/f1.csv.

Monte Carlo (Section 4): p = 0.01, T = 6000, 8 runs per point at the ten beta of
F1; run r of every point uses seed 12345 + r (Section 3).  The plateau is the
mean of P_t over the last 10% of a run (`tail_mean`); its standard error is
taken over the 8 runs.

Exact closed form (Section 6.3) on both lattices, at the same ten beta and on a
curve of 61 log-spaced beta in [1/8, 8] (Section 10).  One evaluation on the
10-cube takes about 90 s and 3.8 GB, almost all of it the SVD that finds T+;
the 71 of them take about 1h50.  `--workers` runs several at once, but on the
machine this was first run on four workers each ran about four times slower,
so the default is one.

Usage, from the repository root:

    python3 scripts/run_s2.py                       all four parts, in order
    python3 scripts/run_s2.py mc                    the 160 Monte Carlo runs
    python3 scripts/run_s2.py exact torus|cube [--workers K]
    python3 scripts/run_s2.py aggregate             data/raw/s2/ -> data/proc/f1.csv

Every result goes to its own file in data/raw/s2/, and a part skips any file
that already exists, so an interrupted run resumes where it stopped.  To redo a
result, delete its file.  `aggregate` reads data/raw/s2/ only (Section 8).

Computing only; the figure is drawn by figures/fig_f1.py.
"""
import argparse
import csv
import multiprocessing
import os
import socket
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attract import closed_form
from src.lqw import ArcGraph, hypercube, tail_mean, torus2d

P = 0.01                 # Section 4: Monte Carlo noise rate
T = 6000                 # Section 4: steps per run for F1
RUNS = 8                 # Section 4: runs per point for F1
SEED = 12345             # Section 4: base seed; run r uses SEED + r
BETAS = [1 / 8, 1 / 4, 1 / 2, 3 / 4, 1, 3 / 2, 2, 3, 4, 8]   # Section 4, F1
CURVE = np.geomspace(1 / 8, 8, 61)                         # Section 10, F1

RAW = os.path.join('data', 'raw', 's2')
OUT = os.path.join('data', 'proc', 'f1.csv')


def lattice(name):
    """(graph, marked vertex) for the two F1 lattices; markings as in Section 3."""
    if name == 'torus':
        return torus2d(16), (8, 8)
    if name == 'cube':
        return hypercube(10), tuple([0] * 10)
    raise ValueError(f'unknown lattice {name!r}')


def walk(name, beta):
    """The ArcGraph of one lattice at scaled loop weight beta: ell = beta d / N."""
    G, marked = lattice(name)
    d = G.degree(marked)
    N = G.number_of_nodes()
    return ArcGraph(G, marked, beta * d / N)


def git_commit():
    """The commit the code ran at, with '-dirty' if src/ or scripts/ differ from it.
    `git describe --dirty` alone misses files git does not track yet, such as a
    new script, so `git status` is asked about those two directories as well."""
    try:
        head = subprocess.run(['git', 'rev-parse', 'HEAD'], check=True,
                              capture_output=True, text=True).stdout.strip()
        changes = subprocess.run(['git', 'status', '--porcelain', '--', 'src', 'scripts'],
                                 check=True, capture_output=True, text=True).stdout.strip()
    except (subprocess.CalledProcessError, OSError):
        return 'unknown'
    return head + '-dirty' if changes else head


def save(path, **arrays):
    """Write a .npz to path, atomically: it is written under a temporary name and
    renamed only once complete.  The parts skip files that already exist, so a
    file truncated by an interrupted write would otherwise never be redone.
    Uncompressed, like the files already in data/raw/s2/."""
    tmp = path[:-len('.npz')] + '.tmp.npz'   # np.savez adds .npz if it is missing
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def mc_path(name, beta, r):
    return os.path.join(RAW, f'{name}_b{beta:g}_r{r}.npz')


def exact_path(name, kind, label):
    """kind 'point' is one of the ten Monte Carlo beta, labelled by its value;
    kind 'curve' is grid point k of CURVE, labelled by k."""
    return os.path.join(RAW, f'exact_{name}_{kind}_{label}.npz')


def run_mc():
    """The 160 Monte Carlo runs: two lattices, ten beta, eight runs each."""
    commit, host = git_commit(), socket.gethostname()
    for name in ('torus', 'cube'):
        for beta in BETAS:
            A = walk(name, beta)
            for r in range(RUNS):
                path = mc_path(name, beta, r)
                if os.path.exists(path):
                    continue
                t0 = time.time()
                P_t = A.run_mc(P, T, np.random.default_rng(SEED + r))
                save(path, P_t=P_t, graph=name, beta=beta, ell=A.ell_v[0],
                     p=P, T=T, run=r, seed=SEED + r, commit=commit, host=host)
                print(f'{name} beta={beta:g} run {r}: plateau={tail_mean(P_t):.5f}'
                      f'  [{time.time() - t0:.1f}s]', flush=True)


def exact_one(job):
    """One closed-form evaluation, written to its own file.  A top-level function
    so that worker processes can run it."""
    name, beta, path = job
    t0 = time.time()
    cf = closed_form(walk(name, beta))
    save(path, P=cf['P'], t1=cf['t1'], t2=cf['t2'], t3=cf['t3'],
             dimTp=cf['dimTp'], dimTm=cf['dimTm'], dimrest=cf['dimrest'],
             graph=name, beta=beta, commit=git_commit(), host=socket.gethostname())
    return f'{name} beta={beta:.6g}: P={cf["P"]:.6f}  [{time.time() - t0:.0f}s]'


def run_exact(name, workers):
    """The closed form at the ten Monte Carlo beta and the 61 curve beta."""
    jobs = []
    for beta in BETAS:
        jobs.append((name, beta, exact_path(name, 'point', f'b{beta:g}')))
    for k, beta in enumerate(CURVE):
        jobs.append((name, float(beta), exact_path(name, 'curve', f'k{k:02d}')))
    jobs = [job for job in jobs if not os.path.exists(job[2])]
    print(f'{name}: {len(jobs)} closed-form evaluations to do, {workers} worker(s)',
          flush=True)
    if workers == 1:
        for job in jobs:
            print(exact_one(job), flush=True)
    else:
        with multiprocessing.Pool(workers) as pool:
            for line in pool.imap_unordered(exact_one, jobs):
                print(line, flush=True)


def aggregate():
    """data/raw/s2/ -> data/proc/f1.csv.  One row per Monte Carlo point (plateau,
    its standard error, the exact value, and their distance in standard errors),
    then one row per curve point (exact value only)."""
    rows = []
    for name in ('torus', 'cube'):
        for beta in BETAS:
            plateaus = []
            for r in range(RUNS):
                with np.load(mc_path(name, beta, r)) as f:
                    plateaus.append(tail_mean(f['P_t']))
            mean = float(np.mean(plateaus))
            se = float(np.std(plateaus, ddof=1) / np.sqrt(RUNS))
            with np.load(exact_path(name, 'point', f'b{beta:g}')) as f:
                exact = float(f['P'])
            rows.append(dict(graph=name, kind='mc', beta=beta, plateau=mean, se=se,
                             exact=exact, z=(mean - exact) / se, runs=RUNS))
        for k in range(len(CURVE)):
            with np.load(exact_path(name, 'curve', f'k{k:02d}')) as f:
                rows.append(dict(graph=name, kind='curve', beta=float(f['beta']),
                                 plateau='', se='', exact=float(f['P']), z='', runs=''))

    # The S2 acceptance test: every Monte Carlo point within 3 SE of the exact value.
    # If any point fails, f1.csv is not written and the script exits with an error,
    # so that `make f1` stops instead of drawing a figure that fails the task.
    failures = 0
    for row in rows:
        if row['kind'] != 'mc':
            continue
        flag = '' if abs(row['z']) <= 3 else '   <-- outside 3 SE'
        failures += bool(flag)
        print(f"{row['graph']:<5} beta={row['beta']:<6g} plateau={row['plateau']:.5f}"
              f" +- {row['se']:.5f}  exact={row['exact']:.6f}  z={row['z']:+.2f}{flag}")
    print(f'{failures} point(s) outside 3 SE')
    if failures:
        if os.path.exists(OUT):
            os.remove(OUT)
        sys.exit(f'S2 acceptance failed: {OUT} not written')

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('wrote', OUT)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('part', nargs='?', default='all',
                    choices=['all', 'mc', 'exact', 'aggregate'])
    ap.add_argument('lattice', nargs='?', choices=['torus', 'cube'])
    ap.add_argument('--workers', type=int, default=1,
                    help='processes for the closed form (default 1; each needs ~4 GB on the cube)')
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)

    if args.part in ('all', 'mc'):
        run_mc()
    if args.part == 'exact':
        if args.lattice is None:
            ap.error('exact needs a lattice: torus or cube')
        run_exact(args.lattice, args.workers)
    if args.part == 'all':
        run_exact('torus', 1)
        run_exact('cube', args.workers)
    if args.part in ('all', 'aggregate'):
        aggregate()


if __name__ == '__main__':
    main()
