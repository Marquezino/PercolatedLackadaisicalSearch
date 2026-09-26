import sys; sys.path.insert(0,'.')
import numpy as np
from lqw import *
# Claim (Kollar-Novotny-Kiss-Jex 2014): asymptotic vertex distribution is stationary for ANY initial state,
# because rho_as(t+1) = U_K rho_as U_K^T for every K, incl. K=empty where U = C R is block-diagonal in vertices.
# Test: exact channel on 3x3 torus, ell=4/9, p=0.3, from a LOCALIZED initial state with a generic coin, and from a random state.
A = ArcGraph(torus2d(3), (1,1), 4/9)
Phi = A.channel_superop(0.3)
M = Phi.copy()
for _ in range(14): M = M @ M
diag = np.arange(A.D)*A.D + np.arange(A.D)
rng = np.random.default_rng(3)
def vertex_dist(r): return np.bincount(A.arc_vertex, weights=r[diag], minlength=A.N)
for name, psi in [("localized at (0,0), random coin", None), ("random global state", rng.standard_normal(A.D))]:
    if psi is None:
        psi = np.zeros(A.D); arcs = np.nonzero(A.arc_vertex == 0)[0]; psi[arcs] = rng.standard_normal(len(arcs))
    psi = psi / np.linalg.norm(psi)
    r = M @ np.outer(psi, psi).ravel()
    r2 = Phi @ r; r3 = Phi @ r2
    # is the full asymptotic state period-2?  and is the vertex distribution stationary?
    print(f"{name}: ||rho(T+2)-rho(T)||={np.linalg.norm(r3-r):.1e}  ||rho(T+1)-rho(T)||={np.linalg.norm(r2-r):.2e}   max|P_v(T+1)-P_v(T)|={np.abs(vertex_dist(r2)-vertex_dist(r)).max():.1e}   P_w(T)={vertex_dist(r)[A.marked]:.6f}")
