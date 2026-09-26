import sys, time; sys.path.insert(0,'.')
import numpy as np, networkx as nx
from scipy.sparse.linalg import LinearOperator, lobpcg, eigsh
from lqw import *
t0=time.time()
def hdr(s): print(f"\n=== {s} === [{time.time()-t0:.0f}s]", flush=True)

# ---- Literature control (Mares-Novotny-Stefanak-Jex 2022): oracle-free flip-flop Grover walk with an unpaired loop
# at every vertex (= our model with ell=1 and NO oracle): common eigenstates: 1 (lambda=+1), |E| (lambda=-1);
# attractors: fixed points = 1 + |E|^2 + 1 (identity), (-1)-attractors = 2|E|.  Expected 3x3 torus: 326 and 36.
hdr("Literature control: oracle-free, ell=1, 3x3 torus (expect fixed points 1+18^2+1=326, (-1)-attractors 36)")
class NoOracle(ArcGraph):
    def oracle(self, psi): return psi.copy()
A = NoOracle(torus2d(3), (1,1), 1.0)
print("fixed points, (-1)-attractors =", A.attractor_dims(tol=1e-7))
g = nx.Graph([(0,1),(1,2),(2,0),(2,3)])   # triangle with pendant: |E|=4 -> expect 18 and 8
A = NoOracle(g, 0, 1.0); print("triangle+pendant (|E|=4): expect (18, 8) ->", A.attractor_dims(tol=1e-7))

# ---- Direct irreducibility test on the complement 'rest' = (T+ ⊕ T-)^perp, for larger lattices.
# dim{X on rest : U_K X U_K^T = ±X for all K} via smallest eigenvalues of L±(X) = sum_i (2X ∓ U_i X U_i^T ∓ U_i^T X U_i).
# Irreducible  <=>  null dim of L+ is exactly 1 (the identity on rest) and null dim of L- is 0.
def rest_basis(A):
    Tp = A.trapped(+1); Tm = A.trapped(-1)
    P = np.eye(A.D) - Tp@Tp.T - Tm@Tm.T
    u,s,vt = np.linalg.svd(P); r = int(np.sum(s>1e-8))
    return u[:, :r], Tp.shape[1], Tm.shape[1]
def irreducibility(A, label, k=6):
    Q, dp, dm = rest_basis(A); r = Q.shape[1]
    gens = [Q.T @ U @ Q for U in A.generators()]
    # sanity: rest is invariant -> Q^T U Q orthogonal
    inv_err = max(np.abs(G.T@G - np.eye(r)).max() for G in gens)
    def make(sign):
        def mv(x):
            X = x.reshape(r, r); Y = 2*len(gens)*X
            for G in gens: Y = Y - sign*(G @ X @ G.T) - sign*(G.T @ X @ G)
            return Y.ravel()
        return LinearOperator((r*r, r*r), matvec=mv, dtype=float)
    out = {}
    for sign, name in [(+1, 'L+'), (-1, 'L-')]:
        L = make(sign)
        rng = np.random.default_rng(0)
        X0 = rng.standard_normal((r*r, k))
        if sign > 0: X0[:, 0] = np.eye(r).ravel()   # seed with the known null vector
        vals, vecs = lobpcg(L, X0, largest=False, tol=1e-9, maxiter=400)
        out[name] = np.sort(vals)
    print(f"{label}: D={A.D} dimT+={dp} dimT-={dm} dim(rest)={r} (rest invariance err {inv_err:.1e})\n"
          f"   smallest eigenvalues of L+: {np.round(out['L+'],7)}  -> null dim {int(np.sum(out['L+']<1e-6))} (expect 1)\n"
          f"   smallest eigenvalues of L-: {np.round(out['L-'],7)}  -> null dim {int(np.sum(out['L-']<1e-6))} (expect 0)", flush=True)

hdr("Irreducibility on the complement, larger lattices (crux check)")
irreducibility(ArcGraph(torus2d(4), (2,2), 4/16), "4x4 torus (already known: count 843)")
irreducibility(ArcGraph(torus2d(6), (3,3), 4/36), "6x6 torus")
irreducibility(ArcGraph(hypercube(5), tuple([0]*5), 5/32), "hypercube n=5")
irreducibility(ArcGraph(cycle(30), 0, 2/30), "cycle N=30")
irreducibility(ArcGraph(torus2d(8), (4,4), 4/64), "8x8 torus")
irreducibility(ArcGraph(hypercube(6), tuple([0]*6), 6/64), "hypercube n=6")
irreducibility(ArcGraph(triangular_torus(6), (3,3), 6/36), "triangular 6x6")
print("done", time.time()-t0)
