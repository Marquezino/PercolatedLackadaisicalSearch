import sys, time; sys.path.insert(0,'.')
import numpy as np, networkx as nx
from lqw import *
t0=time.time()
def coin_mats(A):
    """C0 = coin with all loops present, C1[v] = coin with loop of v absent (dense D x D)."""
    I = np.eye(A.D); C0 = np.column_stack([A.coin(I[:,j]) for j in range(A.D)])
    return C0
def local_idx(A, v): return np.nonzero(A.arc_vertex == v)[0]
def channel_loops(A, p, q):
    """Exact averaged channel with edge failure p and independent loop failure q per vertex (row-major vec)."""
    D=A.D; I=np.eye(D)
    R = np.diag(np.where(A.marked_mask, -1.0, 1.0))
    C0 = coin_mats(A)
    # coin with loop absent at v: block at v uses Grover-d on arcs, -1 on loop
    Cabs = {}
    for v in range(A.N):
        lp = np.ones(A.N, bool); lp[v]=False
        w = A.w.copy(); w[2*A.E:][~lp]=0.0; n2 = A.norm2 - np.where(lp,0.0,A.ell_v)
        Cabs[v] = np.column_stack([A.coin(I[:,j], w, n2) for j in range(D)])
    EC = (1-q)*C0 + q*sum(Cabs[v]-C0 for v in range(A.N))/1.0  # careful: E[C] = C0 + q*sum_v (Cabs_v - C0) since blocks independent
    EC = C0 + q*sum(Cabs[v]-C0 for v in range(A.N))
    M = np.kron(EC, EC)
    # correct diagonal-vertex blocks: E[C_v ⊗ C_v] = (1-q) C0_v⊗C0_v + q Cabs_v⊗Cabs_v
    for v in range(A.N):
        loc = local_idx(A, v)
        rows = (loc[:,None]*D + loc[None,:]).ravel()
        Bv0 = np.kron(C0[np.ix_(loc,loc)], C0[np.ix_(loc,loc)]); Bv1 = np.kron(Cabs[v][np.ix_(loc,loc)], Cabs[v][np.ix_(loc,loc)])
        M[np.ix_(rows, rows)] = (1-q)*Bv0 + q*Bv1
    M = M @ np.kron(R, R)
    for e in range(A.E):
        perm = np.arange(D); perm[2*e], perm[2*e+1] = 2*e+1, 2*e
        big = (perm[:,None]*D + perm[None,:]).ravel()
        M = (1-p)*M[big,:] + p*M
    return M, C0, Cabs, R
def limit(M, A, nsq=16):
    X = M.copy()
    for _ in range(nsq): X = X @ X
    psi0=A.psi0(); r = X @ np.outer(psi0,psi0).ravel(); diag=np.arange(A.D)*A.D+np.arange(A.D)
    return float(np.sum(r[diag][A.marked_mask])), r
def attractor_dims_gens(gens, D, tol=1e-7):
    Mp = np.zeros((D*D,D*D)); Mm = np.zeros((D*D,D*D))
    for U in gens:
        G = np.kron(U,U); Mp += 2*np.eye(D*D)-G-G.T; Mm += 2*np.eye(D*D)+G+G.T
    return int(np.sum(np.abs(np.linalg.eigvalsh(Mp))<tol)), int(np.sum(np.abs(np.linalg.eigvalsh(Mm))<tol))
for name, G, wv, ell in [("4-cycle", cycle(4), 0, 0.5), ("3x3 torus", torus2d(3), (1,1), 4/9), ("4x4 torus", torus2d(4), (2,2), 4/16)]:
    A = ArcGraph(G, wv, ell); D=A.D
    M, C0, Cabs, R = channel_loops(A, 0.3, 0.1)
    # sanity: q=0 reproduces the edge-only channel
    M0,_,_,_ = channel_loops(A, 0.3, 0.0); print(f"{name}: q=0 channel matches edge-only channel: {np.abs(M0 - A.channel_superop(0.3)).max():.1e}")
    P, r = limit(M, A)
    # generators of the loop-failure channel: U_full, U_full-e, and U_full with loop absent at v
    S_full = np.column_stack([A.shift(np.eye(D)[:,j], np.ones(A.E,bool)) for j in range(D)])
    gens = [S_full@C0@R] + [A.unitary(np.array([i!=e for i in range(A.E)])) for e in range(A.E)] + [S_full@Cabs[v]@R for v in range(A.N)]
    dp, dm = attractor_dims_gens(gens, D)
    # loop-free trapped states avoiding w: T- vectors with zero loop components and zero at w
    Tm = A.trapped(-1)
    # subspace of T- with zero loops & zero at w: null space of constraints on coefficients
    Cst = np.vstack([Tm[2*A.E:,:], Tm[A.marked_mask,:]])
    u,s,vt = np.linalg.svd(Cst); rank = int(np.sum(s>1e-10)); dimTfree = Tm.shape[1]-rank
    drest = D - dimTfree
    pred = (np.sum(A.marked_mask))*(1 - 0.0)/drest   # Tr(Pi_w Pi_rest')/dim(rest') with Tr(Pi_rest' rho0)=1 (psi0 ⟂ loop-free trapped states? check)
    Tfree = Tm @ vt[rank:].T if dimTfree>0 else np.zeros((D,0))
    ov = float(np.sum((Tfree.T @ A.psi0())**2)) if dimTfree>0 else 0.0
    pred = (np.sum(A.marked_mask))*(1-ov)/drest
    print(f"   loop-failure channel (p=0.3, q=0.1): exact limit P={P:.6f}; uniform 1/N={1/A.N:.6f}; fixed points={dp} (pred 1+{dimTfree}^2={1+dimTfree**2}); (-1)-attractors={dm}; dim loop-free trapped states avoiding w={dimTfree}; overlap of psi0 with them={ov:.2e}; predicted (d_w+1)(1-ov)/dim(rest')={pred:.6f}", flush=True)
    P2,_ = limit(channel_loops(A, 0.3, 0.02)[0], A); print(f"   q=0.02: exact limit {P2:.6f} (q-independence check)")
print("elapsed", time.time()-t0)
