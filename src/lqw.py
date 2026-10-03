"""Lackadaisical quantum-walk search under dynamic broken-link noise: the model
and both engines (state-vector Monte Carlo; exact percolation-averaged channel).

Adapted from verification-code/lqw.py, which was matched to the published code of
Vieira, Maculan and Marquezino, Quantum Inf. Process. 25:183 (2026) to 2e-16 on
identical broken-link masks.  Every convention below is fixed by Section 3 of
agent-spec.md:

  - one real amplitude per arc u->v and one per vertex loop; arc 2e = u->v and
    arc 2e+1 = v->u for edge e = (u, v) in the order of G.edges(); the loop of
    vertex v is index 2|E| + v;
  - one step is oracle, then coin, then shift;
  - the oracle flips the sign of every local component of w, the loop included;
  - a broken edge leaves both its arcs alone; the loop never moves;
  - the coin vector at v is (1, ..., 1, sqrt(ell_v)), the loop last.

notebooks/explainer.ipynb works the indexing, one Monte Carlo step and the channel
construction below through by hand, on graphs small enough to check by eye.

No plotting here.
"""
import numpy as np
import networkx as nx


class ArcGraph:
    """The arc/loop state space of one graph with one marked vertex.

    A state is a real vector of length D = 2|E| + N: one amplitude per arc and
    one per vertex loop, indexed as in the module docstring.  Every method below
    takes and returns plain numpy arrays in that indexing.

    Parameters
    ----------
    G : networkx.Graph
        Connected simple graph.  Vertex order is `list(G.nodes())` and edge order
        is `G.edges()`; both orders fix the indexing, so they must not be changed.
    marked : node of G
        The marked vertex w, given as the node object itself (for a torus, the
        tuple (x, y)), not as an integer index.
    ell : float or dict
        The self-loop weight.  A float applies the same weight at every vertex
        (ell = beta d / N on a regular graph); a dict {node: weight} gives one per
        vertex (ell_v = d_v / N on an irregular graph).
    oracle_on : bool
        The Section 3 oracle switch.  False makes the oracle the identity and is
        used by check C6 only; no artifact uses it.

    Attributes
    ----------
    N, E, D : int
        Number of vertices, edges, and state components (D = 2E + N).
    arc_vertex : int array, shape (D,)
        The vertex each component belongs to (the tail, for an arc).
    partner : int array, shape (D,)
        The component a flip-flop shift swaps with; a loop is its own partner.
    deg : float array, shape (N,)
        Vertex degrees, not counting the loop.
    ell_v : float array, shape (N,)
        The loop weight per vertex.
    w : float array, shape (D,)
        The unnormalised coin vector |s_v>: 1 on arcs, sqrt(ell_v) on loops.
    norm2 : float array, shape (N,)
        ||s_v||^2 = d_v + ell_v per vertex, the coin's normalisation.
    marked : int
        Index of w among the vertices.
    marked_mask : bool array, shape (D,)
        True on the local components of w, which is where P_t is read off.
    is_loop : bool array, shape (D,)
        True on the loop components.
    """

    def __init__(self, G, marked, ell, oracle_on=True):
        self.nodes = list(G.nodes())
        idx = {v: i for i, v in enumerate(self.nodes)}
        self.N = N = len(self.nodes)
        self.edges = [(idx[u], idx[v]) for u, v in G.edges()]
        self.E = E = len(self.edges)
        self.D = D = 2 * E + N
        # Both index arrays, written out straight from the convention: edge e = (u, v)
        # owns arc 2e = u->v, which belongs to u and which the shift swaps with arc
        # 2e+1 = v->u, belonging to v.  On the triangle with a pendant, whose edges
        # come in the order [(0, 1), (0, 2), (1, 2), (2, 3)]:
        #
        #   index      0     1     2     3     4     5     6     7    8   9  10  11
        #   component 0->1  1->0  0->2  2->0  1->2  2->1  2->3  3->2   loops 0, 1, 2, 3
        #   vertex     0     1     0     2     1     2     2     3    0   1   2   3
        #   partner    1     0     3     2     5     4     7     6    8   9  10  11
        #
        # Section 2 of notebooks/explainer.ipynb works that table out by hand.  This
        # runs once per graph, so the plain loop costs nothing.
        av = np.empty(D, dtype=int)
        partner = np.empty(D, dtype=int)
        for e, (u, v) in enumerate(self.edges):
            av[2 * e], av[2 * e + 1] = u, v
            partner[2 * e], partner[2 * e + 1] = 2 * e + 1, 2 * e
        for v in range(N):
            av[2 * E + v] = v
            partner[2 * E + v] = 2 * E + v      # a loop is its own partner: it never moves
        self.arc_vertex = av
        self.partner = partner
        self.deg = np.bincount(av[:2 * E], minlength=N).astype(float)
        if np.isscalar(ell):
            self.ell_v = np.full(N, float(ell))
        else:
            self.ell_v = np.array([ell[v] for v in self.nodes], dtype=float)
        w = np.ones(D)
        w[2 * E:] = np.sqrt(self.ell_v)
        self.w = w                            # unnormalised local |s_v> components
        self.norm2 = self.deg + self.ell_v    # ||w_local||^2 per vertex
        self.marked = idx[marked]
        self.marked_mask = av == self.marked
        self.is_loop = np.zeros(D, dtype=bool)
        self.is_loop[2 * E:] = True
        self.oracle_on = oracle_on

    # --- operators on state vectors ---
    def psi0(self):
        """The initial state: |s_v>/sqrt(N) at every vertex, as a (D,) array."""
        return self.w / np.sqrt(self.norm2[self.arc_vertex]) / np.sqrt(self.N)

    def oracle(self, psi):
        """R psi: flip the sign of every local component of w, the loop included.
        Returns a new (D,) array; psi is not modified.  With oracle_on = False
        this is the identity."""
        if not self.oracle_on:
            return psi.copy()
        out = psi.copy()
        out[self.marked_mask] *= -1
        return out

    def coin(self, psi, w=None, norm2=None):
        """C psi, the Grover coin C_v = 2|s_v><s_v| - I in every local space.

        All vertices are done at once: `bincount` sums w * psi over the components
        of each vertex, giving the unnormalised projection <s_v|psi_v>, and
        `proj[arc_vertex]` broadcasts that one number per vertex back onto its
        components, where the reflection 2 w proj - psi is applied.

        psi : (D,) array.  w, norm2 : the coin vector and its per-vertex squared
        norm, defaulting to this graph's; pass the pair returned by
        `loop_coin_weights` to apply the coin with some loops absent.
        Returns a new (D,) array."""
        if w is None:
            w, norm2 = self.w, self.norm2
        proj = np.bincount(self.arc_vertex, weights=w * psi, minlength=self.N) / norm2
        return 2 * w * proj[self.arc_vertex] - psi

    def loop_coin_weights(self, loop_present):
        """The (w, norm2) pair for a step in which some loops have failed.

        loop_present : bool array, shape (N,).  Where it is False the loop weight
        is set to 0 and ell_v is dropped from the norm, so the coin at that vertex
        reflects about |g_v> = (1, ..., 1, 0)/sqrt(d_v): the arcs mix among
        themselves and the loop amplitude is simply negated (Section 3, "Loop
        failure").  Returns two arrays of shape (D,) and (N,), for `coin`."""
        w = self.w.copy()
        w[2 * self.E:][~loop_present] = 0.0
        norm2 = self.norm2 - np.where(loop_present, 0.0, self.ell_v)
        return w, norm2

    def shift(self, psi, intact):
        """S_K psi: swap the two arcs of every intact edge, leave the rest alone.

        psi : (D,) array.  intact : bool array, shape (E,), True on the edges that
        did not break this step.  Loops never move.  Returns a new (D,) array."""
        out = psi.copy()
        m = np.repeat(intact, 2)
        idx = np.nonzero(m)[0]
        out[idx] = psi[self.partner[idx]]
        return out

    def step(self, psi, intact, loop_present=None):
        """One full step U_K psi = S_K C R psi, in that order.

        psi : (D,) array.  intact : bool array, shape (E,).  loop_present : bool
        array of shape (N,) for a step with loop failures, or None for the usual
        coin.  Returns a new (D,) array."""
        psi = self.oracle(psi)
        if loop_present is None:
            psi = self.coin(psi)
        else:
            psi = self.coin(psi, *self.loop_coin_weights(loop_present))
        return self.shift(psi, intact)

    def success(self, psi):
        """P_t: the summed squared local components of w. Returns a float."""
        return float(np.sum(psi[self.marked_mask] ** 2))

    def unitary(self, intact, loop_present=None):
        """The dense (D, D) matrix of U_K = S_K C R, built column by column by
        stepping each basis vector.  Arguments are those of `step`."""
        I = np.eye(self.D)
        return np.column_stack([self.step(I[:, j], intact, loop_present)
                                for j in range(self.D)])

    def coin_matrix(self, loop_present=None):
        """The dense (D, D) matrix of the coin, optionally with some loops absent
        (loop_present as in `loop_coin_weights`).  Block diagonal by vertex."""
        I = np.eye(self.D)
        args = () if loop_present is None else self.loop_coin_weights(loop_present)
        return np.column_stack([self.coin(I[:, j], *args) for j in range(self.D)])

    def oracle_matrix(self):
        """The dense (D, D) matrix of R: diagonal, -1 on the local components of w
        and +1 elsewhere; the identity when oracle_on is False."""
        if not self.oracle_on:
            return np.eye(self.D)
        return np.diag(np.where(self.marked_mask, -1.0, 1.0))

    # --- engine 1: state-vector Monte Carlo ---
    def run_mc(self, p, T, rng, p_loop=0.0, rng_loop=None, norm_every=1000, norm_tol=1e-9):
        """One Monte Carlo run: T steps, with noise freshly drawn at each one.

        p : float, the probability that an edge is broken (drawn per edge, per
        step).  T : int, the number of steps.  rng : a numpy Generator for the
        edges, e.g. `numpy.random.default_rng(seed)`; run r of a point uses
        seed + r.  p_loop : float, the probability that a vertex's loop is
        absent for a step; 0 skips that draw entirely.  rng_loop : a second
        Generator for the loops, required when p_loop > 0; run r uses
        `default_rng([seed + r, 1])` (Section 3).  Keeping the loops out of
        `rng` is what makes run r see the same broken edges at every p_loop.

        Returns a (T,) float array of P_t, one entry per step, read after the
        shift.  Raises RuntimeError if the norm drifts from 1 by more than
        norm_tol, checked every norm_every steps, and ValueError if p_loop > 0
        comes without rng_loop."""
        if p_loop != 0.0 and rng_loop is None:
            raise ValueError('p_loop > 0 needs its own generator, rng_loop (Section 3)')
        psi = self.psi0()
        P = np.empty(T)
        for t in range(T):
            intact = rng.random(self.E) >= p
            lp = None if p_loop == 0.0 else (rng_loop.random(self.N) >= p_loop)
            psi = self.step(psi, intact, lp)
            P[t] = self.success(psi)
            if norm_every and (t + 1) % norm_every == 0:
                dev = abs(np.linalg.norm(psi) - 1.0)
                if dev > norm_tol:
                    raise RuntimeError(
                        f'norm deviates from 1 by {dev:.2e} at step {t + 1}')
        return P

    # --- engine 2: exact percolation-averaged channel (small graphs only) ---
    def _apply_edge_factors(self, M, p):
        """M <- (1 - p) M[perm_e, :] + p M for every edge; the factors commute."""
        D = self.D
        for e in range(self.E):
            perm = np.arange(D)
            perm[2 * e], perm[2 * e + 1] = 2 * e + 1, 2 * e      # the arc swap P_e
            # vec is row-major, so row D*i + j of M carries the pair (i, j).  Sending
            # that row to the one for (P_e i, P_e j) applies P_e (x) P_e on the left,
            # i.e. M <- (P_e (x) P_e) M as a row permutation rather than a product.
            big = (perm[:, None] * D + perm[None, :]).ravel()
            M = (1 - p) * M[big, :] + p * M
        return M

    #: Section 6.2.5 forbids the dense channel past this dimension: the
    #: superoperator is D^2 x D^2, quartic in D (D = 80 is already 328 MB).
    MAX_DENSE_D = 100

    def _check_dense(self, what):
        """Refuse to build a superoperator the spec rules out, with the size."""
        if self.D > self.MAX_DENSE_D:
            raise ValueError(
                f'{what} would build a {self.D ** 2} x {self.D ** 2} matrix '
                f'({(self.D ** 2) ** 2 * 8 / 1e9:.3g} GB) for D = {self.D}; '
                f'agent-spec.md Section 6.2.5 forbids the dense channel past '
                f'D = {self.MAX_DENSE_D}. Use the Monte Carlo engine, or the '
                f'closed form in src/attract.py, for a graph this size.')

    def channel_superop(self, p):
        """The exact percolation-averaged channel Phi = E_K[U_K (x) U_K].

        Acts on row-major vec(rho), under vec(A rho B^T) = (A (x) B) vec(rho).
        Built from M0 = C R (the all-broken step, where S is the identity) by
        mixing one edge in at a time; the edge factors commute, so their order
        does not matter.

        p : float, the edge-failure probability.  Returns a dense (D^2, D^2) real
        array -- 328 MB at D = 80.  Raises ValueError for D > MAX_DENSE_D."""
        self._check_dense('channel_superop')
        CR = self.unitary(np.zeros(self.E, dtype=bool))   # S = I, so this is C R
        return self._apply_edge_factors(np.kron(CR, CR), p)

    def loop_channel_superop(self, p, p_loop):
        """Phi with independent edge failure p and loop failure p_loop per vertex.

        E[C (x) C] has blocks E[C_v] (x) E[C_u] for u != v and
        (1 - p_loop) C_v (x) C_v + p_loop C_v' (x) C_v' for u = v, where C_v' is
        the coin with the loop of v absent; then Phi = E[S (x) S] E[C (x) C] (R (x) R).

        p, p_loop : floats, the edge- and loop-failure probabilities.  Returns a
        dense (D^2, D^2) real array; at p_loop = 0 it reproduces
        `channel_superop` exactly (check C12).  Raises ValueError for
        D > MAX_DENSE_D.
        """
        self._check_dense('loop_channel_superop')
        D = self.D
        C0 = self.coin_matrix()
        present = np.ones(self.N, dtype=bool)
        Cabs = {}
        for v in range(self.N):
            lp = present.copy()
            lp[v] = False
            Cabs[v] = self.coin_matrix(lp)

        # C is block diagonal by vertex and the loops fail independently, so
        # E[C] = C0 + p_loop * sum_v (Cabs_v - C0): each term touches only block v.
        EC = C0 + p_loop * sum(Cabs[v] - C0 for v in range(self.N))
        # kron(E[C], E[C]) is E[C (x) C] only OFF the diagonal, where the two slots
        # sit at different vertices and are independent.  The same-vertex blocks are
        # correlated -- one draw decides both -- so each is overwritten below with
        # its true mixture (1 - p_loop) C_v (x) C_v + p_loop C_v' (x) C_v'.
        M = np.kron(EC, EC)
        for v in range(self.N):
            loc = np.nonzero(self.arc_vertex == v)[0]
            rows = (loc[:, None] * D + loc[None, :]).ravel()
            B0 = np.kron(C0[np.ix_(loc, loc)], C0[np.ix_(loc, loc)])
            B1 = np.kron(Cabs[v][np.ix_(loc, loc)], Cabs[v][np.ix_(loc, loc)])
            M[np.ix_(rows, rows)] = (1 - p_loop) * B0 + p_loop * B1
        R = self.oracle_matrix()
        M = M @ np.kron(R, R)
        return self._apply_edge_factors(M, p)

    def _diag_index(self):
        """Row-major positions of rho's diagonal within vec(rho)."""
        return np.arange(self.D) * self.D + np.arange(self.D)

    def success_from_vec(self, r):
        """P_t read off a vectorised density matrix r = vec(rho), as a float."""
        return float(np.sum(r[self._diag_index()][self.marked_mask]))

    def exact_dynamics(self, p, T, Phi=None):
        """Iterate the averaged channel from rho0, reading P_t at every step.

        p : float, the edge-failure probability.  T : int, the number of steps.
        Phi : a channel already built, to save rebuilding it.  Returns a (T,)
        float array.  One (D^2, D^2) matrix-vector product per step, so this is
        for small graphs and short runs; `exact_limit` is the way to the
        stationary regime."""
        if Phi is None:
            Phi = self.channel_superop(p)
        psi0 = self.psi0()
        r = np.outer(psi0, psi0).ravel()
        out = np.empty(T)
        for t in range(T):
            r = Phi @ r
            out[t] = self.success_from_vec(r)
        return out

    def exact_limit(self, Phi, nsq=16):
        """The long-time limit, by repeated squaring rather than iteration.

        Phi is squared nsq times, giving Phi^(2^nsq) -- 65536 steps by default --
        and applied to vec(rho0).  The asymptotic state is period-2 in general
        while the vertex distribution is not (check C9), so P is read at that
        even step and again after one further application of Phi.

        Returns the pair (P_even, P_odd) of floats, which agree to about 1e-15 on
        every T1 row.  Costs nsq dense (D^2, D^2) products, about 24 s at D = 80."""
        M = Phi.copy()
        for _ in range(nsq):
            M = M @ M
        psi0 = self.psi0()
        r = M @ np.outer(psi0, psi0).ravel()
        even = self.success_from_vec(r)
        odd = self.success_from_vec(Phi @ r)
        return even, odd


# ---------- graph builders ----------
# Each builder returns a networkx graph whose node objects are what `ArcGraph`
# expects as `marked`: an int for the cycle and the path, (x, y) for the torus,
# a tuple of bits for the hypercube.

def cycle(n):
    """The n-cycle; N = n, marked vertex 0 by convention."""
    return nx.cycle_graph(n)


def torus2d(L):
    """The L x L torus (periodic square lattice); N = L^2, degree 4,
    marked vertex (L//2, L//2) by convention."""
    return nx.grid_2d_graph(L, L, periodic=True)


def hypercube(n):
    """The n-cube; N = 2^n, degree n, marked vertex the all-zeros tuple."""
    return nx.hypercube_graph(n)


def path4():
    """The path 0-1-2-3, an irregular graph; marked at vertex 1 in T1."""
    return nx.path_graph(4)


def two_triangles():
    """Two triangles joined through vertex 6, which is the marked vertex."""
    return nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (6, 0), (6, 3)])


#: the edge list Section 4 pins for random_regular(3, 6, seed=0)
RANDOM_REGULAR_6_EDGES = [(0, 1), (0, 4), (0, 5), (1, 2), (1, 4),
                          (2, 3), (2, 5), (3, 4), (3, 5)]


def random_regular6():
    """random_regular(3, 6, seed=0), with the edge list of Section 4 asserted:
    arc indexing follows the order of G.edges(), so the order matters."""
    G = nx.random_regular_graph(3, 6, seed=0)
    edges = [tuple(sorted(e)) for e in G.edges()]
    if edges != RANDOM_REGULAR_6_EDGES:
        raise RuntimeError(
            f'networkx gives {edges} for random_regular(3, 6, seed=0); '
            f'Section 4 pins {RANDOM_REGULAR_6_EDGES}')
    return G


def tail_mean(P, frac=0.1):
    """The plateau: the mean of P_t over the last 10% of a run."""
    k = max(1, int(len(P) * frac))
    return float(np.mean(P[-k:]))
