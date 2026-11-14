"""The subspaces T+, T-, T_free, the closed forms, the attractor counts and the
noiseless time average.  Definitions are Section 3 of agent-spec.md, procedures
are Sections 6.3, 6.4 and 6.5.  Adapted from verification-code/lqw.py.

No plotting here.
"""
import numpy as np
import scipy.linalg

# Three separate tolerances, each fixed by agent-spec.md, not one reused value:
# 6.3 null space 1e-10 (here), 6.4 attractor count 1e-7 (attractor_dims),
# 6.5 eigenvalue clustering 1e-8 (noiseless_time_average).
SVD_RTOL = 1e-10


def _null_space(A, rtol=SVD_RTOL):
    """Orthonormal basis of the null space of a matrix, by SVD.

    A : (m, n) array of constraint rows.  Singular values above
    rtol * max(1, largest) count as nonzero.  Returns an (n, k) array whose
    columns span {x : A x = 0}; k = 0 gives a (n, 0) array, not an error."""
    if A.shape[0] == 0:
        return np.eye(A.shape[1])
    try:
        u, s, vt = np.linalg.svd(A)
    except np.linalg.LinAlgError:
        # numpy's SVD (LAPACK gesdd) can fail to converge on a well-conditioned
        # matrix: it does on the 10-cube's T- constraints at beta = 1/4.  The
        # older gesvd algorithm is the same factorisation, slower but robust.
        # It is not used throughout because on the 10-cube's T+ constraints it
        # takes 266 s against 72 s; where both converge they agree to 1e-14.
        u, s, vt = scipy.linalg.svd(A, lapack_driver='gesvd')
    tol = rtol * max(1.0, s.max() if s.size else 1.0)
    rank = int(np.sum(s > tol))
    return vt[rank:].T


def sym_basis(A):
    """Basis of the edge-symmetric states (equal amplitude on an edge's two arcs).

    A : ArcGraph.  Returns a (D, |E| + N) array: one column per edge, carrying 1
    on both of its arcs, and one per loop.  Every subspace below is searched
    inside this span, since T+ and T- are edge-symmetric by definition."""
    B = np.zeros((A.D, A.E + A.N))
    for e in range(A.E):
        B[2 * e, e] = 1.0
        B[2 * e + 1, e] = 1.0
    for v in range(A.N):
        B[2 * A.E + v, A.E + v] = 1.0
    return B


def local_constraints(A, v, kind):
    """The linear constraints that place a state's local vector at one vertex.

    A : ArcGraph.  v : int, a vertex index.  kind : 'perp' for "psi_v orthogonal
    to s_v", one row, the coin vector restricted to v; or 'par' for "psi_v
    proportional to s_v", d_v rows of the form w_a psi_b - w_b psi_a = 0 against
    a fixed reference component a.  Proportionality includes the zero vector, so
    both kinds are linear and the solution set is a subspace.

    Returns a list of (D,) arrays, to be stacked into a constraint matrix."""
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
    """Orthonormal basis of T+ or T-, the two explicit trapped subspaces.

    A : ArcGraph.  sign : +1 for T+, edge-symmetric states proportional to s_v at
    every unmarked vertex and orthogonal to s_w at w; -1 for T-, orthogonal at
    every unmarked vertex and proportional at w.  Each is the null space of its
    constraints within the edge-symmetric span, orthonormalised by QR.

    Returns a (D, m) array, m = dim of the subspace.  On the graphs here
    dim T- = |E| - d_w + 1 and dim T+ = the number of components of G - w
    (check C10)."""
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
    """Orthonormal basis of T_free, the subspace that survives loop failure.

    These are the vectors of T- with all loop components zero and all local
    components at w zero, so they neither feel a failing loop nor touch the
    marked vertex.  They set the loop-failure limit: P_loop is fixed by how much
    of the state space is left once they are removed.

    A : ArcGraph.  Tm : a T- basis already computed, to save recomputing it.
    Returns a (D, m) array; m = 6 and 14 on the 3x3 and 4x4 tori (check C11)."""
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

    The three terms are the stationary state's three pieces: t1 and t2 are the
    coherent contributions trapped in T+ and T-, t3 the share of a complement on
    which the dynamics washes the state out to the maximally mixed one.

    A : ArcGraph.  Returns a dict with P (their sum), the terms t1, t2, t3, and
    the dimensions dimTp, dimTm, dimrest -- all floats except the three ints.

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
    """The loop-failure limit P_loop = (d_w+1)(1 - ||Pi_free psi0||^2)/(D - dim T_free).

    With loops failing, T+ and T- stop being trapped and only T_free survives, so
    the state spreads over everything else: the marked vertex then holds its
    share (d_w + 1) of that complement.

    A : ArcGraph.  Returns a dict with P, dimTfree, and overlap = the weight of
    psi0 on T_free, which is 0 here because psi0 is proportional to s_v at every
    vertex while T_free is orthogonal to it."""
    Tf = t_free(A)
    psi0 = A.psi0()
    overlap = float(np.sum((Tf.T @ psi0) ** 2)) if Tf.shape[1] else 0.0
    drest = A.D - Tf.shape[1]
    return dict(P=(A.deg[A.marked] + 1.0) * (1.0 - overlap) / drest,
                dimTfree=Tf.shape[1], overlap=overlap)


def generators(A, loop=False):
    """Generators of the group whose common fixed points are the attractors.

    U_E and U_{E-e} for every edge suffice, because U_{E-e} U_E^T = P_e recovers
    each single-edge swap and U_empty = C R, so products of these give every U_K.

    A : ArcGraph.  loop : True also adds S_E C_v' R for every vertex, the
    generators the loop-failure dynamics brings in (Section 6.4.4).  Returns a
    list of 1 + |E| dense (D, D) arrays, or 1 + |E| + N with loop = True."""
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
    """Count the matrices X with U X U^T = X, and those with U X U^T = -X.

    Both counts are null-space dimensions: X is fixed by every generator exactly
    when it is annihilated by M+ = sum_i (2I - G_i - G_i^T), with G_i = U_i (x) U_i,
    and the (-1)-attractors likewise for M-.  Both are positive semidefinite, so
    the dimension is the number of eigenvalues at zero.

    gens : the list from `generators`.  D : int, the state dimension.  tol :
    float, the cut below which an eigenvalue counts as zero (the gap to the next
    one is about ten orders of magnitude on these graphs, so the count is not
    sensitive to it).  Returns the pair of ints.

    Works in D^2 x D^2, so it is for small graphs: at D = 80 it holds three
    328 MB matrices and takes about a minute."""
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


#: Section 6.5 caps the dense Schur decomposition of U_E at the 16x16 torus.
MAX_NOISELESS_D = 1280


def noiseless_time_average(A, cluster_tol=1e-8):
    """The noiseless (p = 0) time average of P_t, without simulating any steps.

    Averaged over time, the interference between different eigenvalues of U
    cancels, leaving P_0bar = sum_k ||Pi_w Q_k psi0||^2 with Q_k the projector
    onto the k-th eigenspace.  A : ArcGraph.  cluster_tol : float, how close two
    eigenvalues must be to count as one degenerate eigenvalue.  Returns a float;
    raises ValueError if A.D > 1280 (Section 6.5), and RuntimeError if U is not
    diagonalised by its Schur form, if cluster_tol leaves no clean gap on the
    unit circle, or if the eigenspaces found do not resolve the identity.

    The eigenvalues of the orthogonal U lie on the unit circle, so sorting them by
    phase is a sort on a circle: an eigenvalue at -1 has representatives at both
    -pi and +pi, and a degenerate eigenspace there is split across the two ends of
    the sorted array.  (That is not hypothetical: U_E on the 4x4 torus has a
    29-fold eigenvalue at -1.)  The scan below is linear, so the array is first
    rotated to begin just after the widest gap between circularly consecutive
    eigenvalues; no true cluster can then be cut in two.
    """
    if A.D > MAX_NOISELESS_D:
        raise ValueError(
            f'noiseless_time_average would run a {A.D} x {A.D} Schur '
            f'decomposition for D = {A.D}; agent-spec.md Section 6.5 caps '
            f'this at D <= {MAX_NOISELESS_D}.')
    U = A.unitary(np.ones(A.E, dtype=bool))

    # Why the Schur form, and not numpy.linalg.eig (spec Section 6.5, amended
    # 2026-11-01).
    #
    # P_0bar needs, for every eigenvalue of U, an orthonormal basis of its
    # eigenspace.  The complex Schur form writes U = Z T Z^dagger with Z unitary
    # and T upper triangular, the eigenvalues on T's diagonal.  U is real
    # orthogonal, so it is normal (U U^T = U^T U = I), and the Schur form of a
    # normal matrix has T diagonal.  Then U = Z diag(lam) Z^dagger: this is the
    # spectral decomposition itself, the columns of Z are eigenvectors, and
    # nothing about the eigenspaces is lost.  Z is built from a sequence of
    # unitary rotations, so its columns are orthonormal to machine precision, also
    # inside an eigenspace of large multiplicity.
    #
    # numpy.linalg.eig is written for general matrices and does not use that U is
    # normal.  Inside a degenerate eigenspace any basis is a valid answer, and eig
    # may return vectors that are nearly parallel; no orthonormalisation can then
    # recover the eigenspace.  That is what happened on the 16x16 torus at
    # beta = 1: the eigenvalue -1 has multiplicity 509 there, and eig's
    # eigenvectors for it were linearly dependent to 1e-13.  On every graph of T1
    # the two methods agree to 1e-12 (check C13).
    T, Z = scipy.linalg.schur(U.astype(complex), output='complex')
    # T is diagonal only because U is normal; check it rather than assume it.
    off_diagonal = float(np.abs(T - np.diag(np.diag(T))).max())
    if off_diagonal > 1e-10:
        raise RuntimeError(f'Schur form of U is not diagonal (largest off-diagonal '
                           f'entry {off_diagonal:.2e}): U is not orthogonal')
    lam, V = np.diag(T), Z               # eigenvalues, and orthonormal eigenvectors
    order = np.argsort(np.angle(lam))
    lam, V = lam[order], V[:, order]

    n = len(lam)
    gaps = np.abs(np.roll(lam, -1) - lam)      # gap k separates lam[k] from lam[k+1 mod n]
    if n > 1 and float(gaps.max()) < cluster_tol:
        diam = float(np.abs(lam[:, None] - lam[None, :]).max())
        if diam >= cluster_tol:
            raise RuntimeError(
                f'largest gap between circularly consecutive eigenvalues '
                f'({gaps.max():.2e}) is below cluster_tol = {cluster_tol:g}: '
                f'no clean place to cut the unit circle')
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
        Q = V[:, i:j + 1]                 # orthonormal already: columns of Z
        blocks += Q @ Q.conj().T
        comp = Q @ (Q.conj().T @ psi0)
        total += float(np.sum(np.abs(comp[A.marked_mask]) ** 2))
        i = j + 1

    # The eigenspace projectors must resolve the identity; they do not if the
    # eigenvectors were not orthonormal, which would silently corrupt P_0bar.
    err = float(np.abs(blocks - np.eye(A.D)).max())
    if err > 1e-8:
        raise RuntimeError(f'eigenspace projectors do not sum to the identity '
                           f'(max deviation {err:.2e}): the clustering at '
                           f'cluster_tol = {cluster_tol:g} is wrong for this graph')
    return total
