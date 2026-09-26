import sys; sys.path.insert(0,'.')
import numpy as np
from lqw import *
# Noiseless (p=0) time average of P_t = sum over eigenspaces of U_full of || Pi_w Q_k psi0 ||^2 where Q_k projects on the eigenspace.
for name, G, wv in [("4x4 torus", torus2d(4), (2,2)), ("8x8 torus", torus2d(8), (4,4)), ("16x16 torus", torus2d(16), (8,8)), ("cycle 64", cycle(64), 0), ("hypercube 8", hypercube(8), tuple([0]*8))]:
    d = G.degree(wv); N = G.number_of_nodes(); A = ArcGraph(G, wv, d/N)
    U = A.unitary(np.ones(A.E, bool)); lam, V = np.linalg.eig(U)
    psi0 = A.psi0(); c = np.linalg.solve(V, psi0)      # coefficients in the (possibly non-orthogonal within degenerate spaces? U is orthogonal so V can be chosen orthonormal) basis
    # group eigenvalues (unitary -> normal -> eigenvectors orthonormal within numerical eig? not guaranteed). Use Schur-free approach: cluster eigenvalues and project.
    ang = np.angle(lam); order = np.argsort(ang); lam=lam[order]; V=V[:,order]
    groups=[]; i=0
    while i < len(lam):
        j=i
        while j+1 < len(lam) and abs(lam[j+1]-lam[i])<1e-8: j+=1
        groups.append((i,j+1)); i=j+1
    total=0.0
    for (a,b) in groups:
        Q,_ = np.linalg.qr(V[:,a:b]); comp = Q @ (Q.conj().T @ psi0); total += float(np.sum(np.abs(comp[A.marked_mask])**2))
    cf = A.closed_form()['P']
    print(f"{name}: noiseless time-average of P_t = {total:.4f}; percolated limit P_inf = {cf:.4f}; uniform = {1/N:.4f}; #eigenvalue clusters={len(groups)}")
