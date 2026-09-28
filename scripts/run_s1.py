"""S1: compute every row of T1 and write data/proc/t1.csv.

Rows (Section 10): the 4-cycle, the 3x3 torus and the 4x4 torus at
beta in {1/2, 1, 2}; the random 3-regular graph on 6 vertices at beta = 1; P4
marked at vertex 1 and the two-triangles graph, both with ell_v = d_v/N; and two
loop-failure rows, the 3x3 and 4x4 tori at beta = 1 and p_loop = 0.1.

Exact channel at p = 0.3 (Section 4).  Computing only; the table is drawn by
figures/tab_t1.py.
"""
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.attract import (attractor_dims, closed_form, generators,
                         loop_closed_form, noiseless_time_average)
from src.lqw import (ArcGraph, cycle, path4, random_regular6, torus2d,
                     two_triangles)

P_EXACT = 0.3          # Section 4: exact channel
P_LOOP = 0.1           # Section 10: the two loop-failure rows
OUT = os.path.join('data', 'proc', 't1.csv')

FIELDS = ['graph', 'N', 'E', 'd_w', 'beta', 'regular', 'p', 'p_loop',
          'dimTp', 'dimTm', 'dimTfree', 'fixed_points', 'predicted_count',
          'P_closed', 'P_loop', 'P_exact_even', 'P_exact_odd', 'abs_diff',
          't1', 't2', 't3', 'Pbar0']


def num(x):
    """Full-precision text for a float, without numpy's type wrapper."""
    return repr(float(x))


def irregular_ell(G):
    n = G.number_of_nodes()
    return {v: G.degree(v) / n for v in G.nodes()}


def rows():
    """(label, graph, marked, ell, beta, regular, p_loop) for every T1 row."""
    for beta in (0.5, 1.0, 2.0):
        yield ('4-cycle', cycle(4), 0, beta * 2 / 4, beta, True, None)
    for beta in (0.5, 1.0, 2.0):
        yield ('3x3 torus', torus2d(3), (1, 1), beta * 4 / 9, beta, True, None)
    for beta in (0.5, 1.0, 2.0):
        yield ('4x4 torus', torus2d(4), (2, 2), beta * 4 / 16, beta, True, None)
    G = random_regular6()
    yield ('random 3-regular, N=6', G, 0, 1.0 * 3 / 6, 1.0, True, None)
    G = path4()
    yield ('P4, w=1', G, 1, irregular_ell(G), None, False, None)
    G = two_triangles()
    yield ('two triangles, w=6', G, 6, irregular_ell(G), None, False, None)
    yield ('3x3 torus, loop failure', torus2d(3), (1, 1), 4 / 9, 1.0, True, P_LOOP)
    yield ('4x4 torus, loop failure', torus2d(4), (2, 2), 4 / 16, 1.0, True, P_LOOP)


def compute(label, G, marked, ell, beta, regular, p_loop):
    A = ArcGraph(G, marked, ell)
    rec = dict.fromkeys(FIELDS, '')
    rec.update(graph=label, N=A.N, E=A.E, d_w=int(A.deg[A.marked]),
               beta='' if beta is None else beta, regular=int(regular),
               p=P_EXACT, p_loop=0.0 if p_loop is None else p_loop)

    if p_loop is None:
        cf = closed_form(A)
        even, odd = A.exact_limit(A.channel_superop(P_EXACT))
        fixed, _ = attractor_dims(generators(A), A.D)
        rec.update(dimTp=cf['dimTp'], dimTm=cf['dimTm'],
                   fixed_points=fixed,
                   predicted_count=cf['dimTp'] ** 2 + cf['dimTm'] ** 2 + 1,
                   P_closed=num(cf['P']), P_exact_even=num(even),
                   P_exact_odd=num(odd), abs_diff=num(abs(cf['P'] - even)),
                   t1=num(cf['t1']), t2=num(cf['t2']), t3=num(cf['t3']))
        if regular:
            rec['Pbar0'] = num(noiseless_time_average(A))
    else:
        lf = loop_closed_form(A)
        even, odd = A.exact_limit(A.loop_channel_superop(P_EXACT, p_loop))
        fixed, _ = attractor_dims(generators(A, loop=True), A.D)
        rec.update(dimTfree=lf['dimTfree'], fixed_points=fixed,
                   predicted_count=1 + lf['dimTfree'] ** 2,
                   P_loop=num(lf['P']), P_exact_even=num(even),
                   P_exact_odd=num(odd), abs_diff=num(abs(lf['P'] - even)))
    return rec


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    records = []
    for row in rows():
        t0 = time.time()
        rec = compute(*row)
        records.append(rec)
        print(f"{rec['graph']:<24} beta={rec['beta']!s:<4} D={2 * rec['E'] + rec['N']:<4}"
              f" fixed={rec['fixed_points']:<5} diff={rec['abs_diff']}"
              f"  [{time.time() - t0:.1f}s]", flush=True)
    with open(OUT, 'w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    print('wrote', OUT)


if __name__ == '__main__':
    main()
