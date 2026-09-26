"""Local kill test for the Mares et al. (2022, App. A) proof template, with weighted loops and an oracle.
Vertex v has d_v paired arcs plus one loop arc (last index). Coin at v: G_v = 2|phi><phi| - I with
phi ∝ (1,..,1,sqrt(ell_v)); at the marked vertex the coin is -G_v (oracle folded in).
Shift condition for edge e: P_e X P_e = X where P_e swaps the two arcs of e.
Test A (their eq. A16, lambda=-1): on two adjacent vertices u,v joined by arc pair (ud1, vd1), do
   {coin condition with lambda=-1, P X P = X}  imply  X[ud1,ud1] = X[ud1,vd1] ?
Test B (their implication A20, lambda=+1): on a path u-v-t with edges d1=(u,v), d2=(v,t), do
   {coin conditions, P_d1 X P_d1 = X, P_d2 X P_d2 = X, X[ud1,ud1]=X[ud1,vd1]} imply X[vd2,vd2]=X[vd2,td2] ?
"""
import numpy as np, itertools
from scipy.linalg import null_space
rng = np.random.default_rng(0)

def coin(d, ell, marked):
    phi = np.ones(d+1); phi[-1] = np.sqrt(ell); phi /= np.linalg.norm(phi)
    G = 2*np.outer(phi, phi) - np.eye(d+1)
    return -G if marked else G

def solve_local(degs, ells, marked_idx, edges, lam):
    """degs: list of d_v; arcs of vertex i occupy a contiguous block of size d_i+1.
    edges: list of (arc_a, arc_b) global arc indices to be swapped. Returns null-space basis of the constraints."""
    offs = np.cumsum([0] + [d+1 for d in degs]); D = offs[-1]
    C = np.zeros((D, D))
    for i, d in enumerate(degs):
        C[offs[i]:offs[i+1], offs[i]:offs[i+1]] = coin(d, ells[i], marked_idx == i)
    rows = []
    # coin condition: C X C^T - lam X = 0  -> (C ⊗ C - lam I) vec(X)
    rows.append(np.kron(C, C) - lam*np.eye(D*D))
    for (a, b) in edges:
        P = np.eye(D); P[[a, b]] = P[[b, a]]
        rows.append(np.kron(P, P) - np.eye(D*D))
    A = np.vstack(rows)
    return null_space(A, rcond=1e-10), D, offs

def functional(D, i, j):
    f = np.zeros(D*D); f[i*D + j] = 1.0; return f

print("Test A (lambda=-1 sector, two vertices). Entry: max |X[ud1,ud1]-X[ud1,vd1]| over the solution space (0 = template holds)")
for (du, dv) in [(2,2),(2,3),(3,3),(4,4),(2,5),(4,6),(1,3),(1,1)]:
    for marked in [None, 0, 1]:
        worst = 0; dims = []
        for trial in range(3):
            ells = rng.uniform(0.05, 3.0, size=2)
            N, D, offs = solve_local([du, dv], ells, marked, [(0, offs0 := du+1)], -1.0)   # arc 0 of u <-> arc 0 of v
            f = functional(D, 0, 0) - functional(D, 0, du+1)
            worst = max(worst, np.abs(f @ N).max() if N.shape[1] else 0.0); dims.append(N.shape[1])
        print(f"  d_u={du} d_v={dv} marked={'none' if marked is None else 'uv'[marked]}: dim(sol)={dims} max|f|={worst:.1e}")

print("\nTest B (lambda=+1 propagation along u-v-t). Entry: max |f2| on solutions with f1=0 (0 = propagation holds)")
for (du, dv, dt) in [(2,2,2),(3,3,3),(2,4,3),(4,4,4),(1,3,1),(3,2,3),(5,3,4)]:
    for marked in [None, 0, 1, 2]:
        worst = 0; dims = []
        for trial in range(3):
            ells = rng.uniform(0.05, 3.0, size=3)
            ou, ov, ot = 0, du+1, du+1+dv+1
            # arc 0 of u <-> arc 0 of v ; arc 1 of v <-> arc 0 of t
            N, D, offs = solve_local([du, dv, dt], ells, marked, [(ou, ov), (ov+1, ot)], +1.0)
            f1 = functional(D, ou, ou) - functional(D, ou, ov)
            f2 = functional(D, ov+1, ov+1) - functional(D, ov+1, ot)
            # restrict to ker f1 within the solution space
            c = f1 @ N
            K = null_space(c.reshape(1, -1), rcond=1e-10) if np.abs(c).max() > 1e-10 else np.eye(N.shape[1])
            NK = N @ K
            worst = max(worst, np.abs(f2 @ NK).max() if NK.shape[1] else 0.0); dims.append((N.shape[1], NK.shape[1]))
        print(f"  d=({du},{dv},{dt}) marked={'none' if marked is None else 'uvt'[marked]}: dims(sol, sol∩ker f1)={dims} max|f2|={worst:.1e}")
