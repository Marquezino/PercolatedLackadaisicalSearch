"""The subspaces T+, T-, T_free, the closed forms, the attractor counts and the
noiseless time average.  Definitions are Section 3 of agent-spec.md, procedures
are Sections 6.3, 6.4 and 6.5.  Adapted from verification-code/lqw.py.

No plotting here.
"""
import numpy as np

# Three separate tolerances, each fixed by agent-spec.md, not one reused value:
# 6.3 null space 1e-10 (here), 6.4 attractor count 1e-7 (attractor_dims),
# 6.5 eigenvalue clustering 1e-8 (noiseless_time_average).
SVD_RTOL = 1e-10


def _null_space(A, rtol=SVD_RTOL):
    """Orthonormal basis of the null space of A, by SVD with a relative tolerance."""
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    u, s, vt = np.linalg.svd(A)
    tol = rtol * max(1.0, s.max() if s.size else 1.0)
    rank = int(np.sum(s > tol))
    return vt[rank:].T


def sym_basis(A):
    """Basis of the edge-symmetric states, D x (|E| + N): one column per edge
    (1 on both of its arcs) and one per loop."""
    B = np.zeros((A.D, A.E + A.N))
    for e in range(A.E):
        B[2 * e, e] = 1.0
        B[2 * e + 1, e] = 1.0
    for v in range(A.N):
        B[2 * A.E + v, A.E + v] = 1.0
    return B


def local_constraints(A, v, kind):
    """Rows (as D-vectors) of the linear constraints at vertex v.
    kind = 'perp': psi_v orthogonal to s_v (1 row).
    kind = 'par' : psi_v proportional to s_v (d_v rows)."""
    arcs = np.nonzero(A.arc_vertex == v)[0]
    rows = []
    if kind == 'perp':
        r = np.zeros(A.D)
        r[arcs] = A.w[arcs]
        rows.append(r)
    else:
        a0 = arcs[0]
        for a in arcs[1:]:
            r = np.zeros(A.D)
            r[a] = A.w[a0]
            r[a0] = -A.w[a]
            rows.append(r)
    return rows


def trapped(A, sign):
    """Orthonormal basis (D x m) of T+ (sign = +1) or T- (sign = -1)."""
    B = sym_basis(A)
    rows = []
    for v in range(A.N):
        if v == A.marked:
            rows += local_constraints(A, v, 'perp' if sign > 0 else 'par')
        else:
            rows += local_constraints(A, v, 'par' if sign > 0 else 'perp')
    V = B @ _null_space(np.array(rows) @ B)
    if V.shape[1] == 0:
        return V
    q, _ = np.linalg.qr(V)
    return q


def t_free(A, Tm=None):
    """Orthonormal basis of T_free: the vectors of T- whose loop components are
    all zero and whose local components at w are all zero."""
    if Tm is None:
        Tm = trapped(A, -1)
    if Tm.shape[1] == 0:
        return Tm
    constraints = np.vstack([Tm[2 * A.E:, :], Tm[A.marked_mask, :]])
    ns = _null_space(constraints)
    if ns.shape[1] == 0:
        return np.zeros((A.D, 0))
    q, _ = np.linalg.qr(Tm @ ns)
    return q


def closed_form(A):
    """P_closed = Tr(Pi_w [Pi+ rho0 Pi+ + Pi- rho0 Pi- + Tr(Pi_rest rho0) Pi_rest/dim]),
    reported as the three terms t1, t2, t3.

    Pi_rest is never formed densely: the two traces it needs are obtained from
    Tr(Pi_rest rho0) = 1 - ||Pi+ psi0||^2 - ||Pi- psi0||^2 and
    Tr(Pi_rest Pi_w) = (d_w + 1) - sum_j ||(T+_j)|_w||^2 - sum_j ||(T-_j)|_w||^2.
    """
    Tp = trapped(A, +1)
    Tm = trapped(A, -1)
    psi0 = A.psi0()
    mask = A.marked_mask

    cp = Tp.T @ psi0
    cm = Tm.T @ psi0
    t1 = float(np.sum((Tp @ cp)[mask] ** 2)) if Tp.shape[1] else 0.0
    t2 = float(np.sum((Tm @ cm)[mask] ** 2)) if Tm.shape[1] else 0.0

    drest = A.D - Tp.shape[1] - Tm.shape[1]
    w_rest = 1.0 - float(cp @ cp) - float(cm @ cm)
    tr_rest_w = (A.deg[A.marked] + 1.0)
    tr_rest_w -= float(np.sum(Tp[mask, :] ** 2)) + float(np.sum(Tm[mask, :] ** 2))
    t3 = w_rest * tr_rest_w / drest if drest > 0 else 0.0

    return dict(P=t1 + t2 + t3, t1=t1, t2=t2, t3=t3,
                dimTp=Tp.shape[1], dimTm=Tm.shape[1], dimrest=drest)


def loop_closed_form(A):
    """P_loop = (d_w + 1)(1 - ||Pi_free psi0||^2) / (D - dim T_free)."""
    Tf = t_free(A)
    psi0 = A.psi0()
    overlap = float(np.sum((Tf.T @ psi0) ** 2)) if Tf.shape[1] else 0.0
    drest = A.D - Tf.shape[1]
    return dict(P=(A.deg[A.marked] + 1.0) * (1.0 - overlap) / drest,
                dimTfree=Tf.shape[1], overlap=overlap)


def generators(A, loop=False):
    """U_E and U_{E-e} for every edge: their products give every U_K, because
    U_{E-e} U_E^T = P_e and U_empty = C R.  With loop = True, add S_E C_v' R for
    every vertex v (Section 6.4.4)."""
    full = np.ones(A.E, dtype=bool)
    gens = [A.unitary(full)]
    for e in range(A.E):
        k = full.copy()
        k[e] = False
        gens.append(A.unitary(k))
    if loop:
        present = np.ones(A.N, dtype=bool)
        for v in range(A.N):
            lp = present.copy()
            lp[v] = False
            gens.append(A.unitary(full, lp))
    return gens


def attractor_dims(gens, D, tol=1e-7):
    """(fixed points, (-1)-attractors): the null-space dimensions of
    M+ = sum_i (2I - G_i - G_i^T) and M- = sum_i (2I + G_i + G_i^T), G_i = U_i (x) U_i."""
    D2 = D ** 2
    Mp = np.zeros((D2, D2))
    Mm = np.zeros((D2, D2))
    for U in gens:
        G = np.kron(U, U)
        Mp -= G
        Mp -= G.T
        Mm += G
        Mm += G.T
    # the 2I per generator, added on the diagonal instead of as |gens| dense copies
    Mp.flat[::D2 + 1] += 2 * len(gens)
    Mm.flat[::D2 + 1] += 2 * len(gens)
    ep = np.linalg.eigvalsh(Mp)
    em = np.linalg.eigvalsh(Mm)
    return int(np.sum(np.abs(ep) < tol)), int(np.sum(np.abs(em) < tol))


def noiseless_time_average(A, cluster_tol=1e-8):
    """The noiseless time average P_0bar = sum_k ||Pi_w Q_k psi0||^2, with Q_k the
    projectors onto the eigenspaces of U = U_E (eigenvalues clustered at 1e-8).

    The eigenvalues of the orthogonal U lie on the unit circle, so sorting them by
    phase is a sort on a circle: an eigenvalue at -1 has representatives at both
    -pi and +pi, and a degenerate eigenspace there is split across the two ends of
    the sorted array.  (That is not hypothetical: U_E on the 4x4 torus has a
    29-fold eigenvalue at -1.)  The scan below is linear, so the array is first
    rotated to begin just after the widest gap between circularly consecutive
    eigenvalues; no true cluster can then be cut in two.
    """
    U = A.unitary(np.ones(A.E, dtype=bool))
    lam, V = np.linalg.eig(U)
    order = np.argsort(np.angle(lam))
    lam, V = lam[order], V[:, order]

    n = len(lam)
    gaps = np.abs(np.roll(lam, -1) - lam)      # gap k separates lam[k] from lam[k+1 mod n]
    start = (int(np.argmax(gaps)) + 1) % n
    lam, V = np.roll(lam, -start), np.roll(V, -start, axis=1)

    psi0 = A.psi0()
    total = 0.0
    blocks = np.zeros((A.D, A.D), dtype=complex)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(lam[j + 1] - lam[i]) < cluster_tol:
            j += 1
        Q, _ = np.linalg.qr(V[:, i:j + 1])
        blocks += Q @ Q.conj().T
        comp = Q @ (Q.conj().T @ psi0)
        total += float(np.sum(np.abs(comp[A.marked_mask]) ** 2))
        i = j + 1

    # The eigenspace projectors must resolve the identity; they do not if the
    # clustering ever split or merged one, which would silently corrupt P_0bar.
    err = float(np.abs(blocks - np.eye(A.D)).max())
    if err > 1e-8:
        raise RuntimeError(f'eigenspace projectors do not sum to the identity '
                           f'(max deviation {err:.2e}): the clustering at '
                           f'cluster_tol = {cluster_tol:g} is wrong for this graph')
    return total
