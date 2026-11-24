# Spec: Long-time success probability of lackadaisical quantum-walk search under dynamic broken-link noise

## 1. Objective

Measure the long-time success probability of the lackadaisical quantum-walk search under dynamic broken-link noise, on finite graphs with up to 1024 vertices, to 1e-3 in Monte Carlo runs and to 1e-10 in exact channel computations, as a function of the self-loop weight, the graph, the edge-failure rate and a self-loop failure rate. Compare each measurement with a closed-form expression built from two explicit subspaces. Measure the dimension of the fixed-point space of the averaged dynamics and the noiseless time average of the success probability.

## 2. What this produces, in priority order

| ID | Figure or table | What it measures | Priority | From task | Fallback form |
|---|---|---|---|---|---|
| T1 | Table on six small graphs, plus two loop-failure rows | Subspace dimensions, fixed-point count, closed form, exact limit, their difference to 1e-10; the noiseless time average of P_t on the regular rows | P0 | S1 | Four regular rows |
| F1 | Plateau against β = ℓN/d on two lattices with exact curves and the curve β/(1+β)² | Plateau at ten values of β, standard error over 8 runs, to 1e-3; the exact closed form at the same β | P0 | S2 | Torus only, plus a table |
| F2 | Coherent peak and plateau against the loop-failure rate on the 16×16 torus | Both quantities at eight values of p_loop, 32 runs; plateau to 3e-3, coherent peak to 0.025 (bootstrap); the exact loop-failure limit. Every plateau with p_loop > 0 is relaxed (amended 2026-11-09, S7). *Precision provisional (2026-10-02), to be revisited before the co-author pass.* | P0 | S3 | Table of the eight points |
| F5 | Time trace on the 16×16 torus, β = 1, p = 0.01 (added 2026-11-01) | Run-averaged P_t of the 32 S3 runs at p_loop = 0, and the noiseless P_t, for t = 1 to 6000; P_closed, P̄₀ and 1/N as reference lines | P1 | S6 | none |

> One claim per artifact. One panel unless panels compare the same axes across conditions. Five series at most, including the theory curve. No insets, twin axes, 3-D, animation or interactivity. Library defaults for everything visual. Units on both axes and the right scale are the only styling that matters now. About fifty lines of drawing code per artifact. A table is a fully acceptable artifact and is the better one for six numbers or fewer.

Nothing outside this table gets produced. If an entry turns out to be impossible or uninformative, stop and report that. Do not substitute something else for it.

## 3. Background and conventions, self-contained

### The model

Let G = (V, E) be a finite connected simple graph with N = |V| vertices. One vertex w is marked. The state has one real amplitude per **arc** and one per **loop**:

- For every edge {u, v} there are two arcs, u→v and v→u. The arc u→v belongs to the **local space** of u (its tail).
- For every vertex v there is one loop, the **stay component** of v, which belongs to the local space of v.

The dimension is D = 2|E| + N. The local space of v has dimension d_v + 1. The word **local components of v** means its d_v arcs and its loop together.

One step applies, in this order: **oracle**, then **coin**, then **shift**.

- **Oracle** R: multiply every local component of w by −1.
- **Coin** C: in the local space of each vertex v apply C_v = 2|s_v⟩⟨s_v| − I with |s_v⟩ = (1, …, 1, √ℓ_v)/√(d_v + ℓ_v), the loop last. **Coin-with-oracle** means C' = C R; it is a reflection in every local space, with the sign flipped at w.
- **Shift** S_K for a set K ⊆ E of intact edges: for every edge in K swap the amplitudes of its two arcs; for every edge not in K leave both arcs unchanged. Loops are always unchanged. The swap of one edge's two arcs is written P_e.

One step with configuration K is U_K = S_K C R. The averaged dynamics is Φ(ρ) = Σ_K π_K U_K ρ U_Kᵀ with π_K = (1−p)^|K| p^(|E|−|K|), p the probability that an edge is broken. All operators are real.

**Initial state** ψ₀: at every vertex v the local vector |s_v⟩/√N, i.e. 1/√(N(d_v+ℓ_v)) on every arc and √ℓ_v/√(N(d_v+ℓ_v)) on every loop.

**Success probability** at step t: P_t = sum of the squared local components of w after the shift of step t.

**Loop failure** (S3 only): at every step each vertex independently has its loop absent with probability p_loop. At such a vertex the coin uses |g_v⟩ = (1, …, 1, 0)/√d_v in place of |s_v⟩; the loop amplitude is then multiplied by −1 and does not mix with the arcs. The shift is unchanged.

**Oracle switch** (test C6 only): the oracle may be disabled in tests, so that R = I. No artifact uses this switch.

### The subspaces

- **Edge-symmetric** states: equal amplitude on the two arcs of every edge; any loop values.
- **T₊**: edge-symmetric states whose local vector is proportional to |s_v⟩ at every unmarked v and orthogonal to |s_w⟩ at w. "Proportional" includes the zero vector, so T₊ is a subspace.
- **T₋**: edge-symmetric states whose local vector is orthogonal to |s_v⟩ at every unmarked v and proportional to |s_w⟩ at w.
- **rest**: the orthogonal complement of T₊ ⊕ T₋.
- **T_free** (S1 loop-failure rows only): the vectors of T₋ whose loop components are all zero and whose local components at w are all zero.

### The closed forms

With Π₊, Π₋, Π_rest the orthogonal projectors and ρ₀ = ψ₀ψ₀ᵀ:

P_closed = Tr(Π_w [Π₊ρ₀Π₊ + Π₋ρ₀Π₋ + Tr(Π_rest ρ₀) Π_rest/dim(rest)]), reported as three terms t1, t2, t3.

Loop-failure closed form: P_loop = (d_w + 1)(1 − ‖Π_free ψ₀‖²)/(D − dim T_free).

Noiseless time average: with U = U_E (all edges intact) and Q_k the projectors onto its eigenspaces (eigenvalues clustered at 1e-8), P̄₀ = Σ_k ‖Π_w Q_k ψ₀‖².

### Terms

| Term | Means here, and only this |
|---|---|
| arc | a directed edge u→v; never a loop |
| loop, stay component | the self-loop amplitude of a vertex |
| local components of v | the d_v arcs out of v and the loop of v |
| plateau | the mean of P_t over the last 10% of a run |
| coherent window | the first ⌈2 L log₂ N⌉ steps on an L×L torus; the first ⌈2 √N log₂ N⌉ steps otherwise |
| coherent peak | the maximum over the coherent window of the run-averaged P_t |
| exact limit | P at even and at odd steps after applying Φ^(2^16) to vec(ρ₀), both reported |
| fixed point | a matrix X with U_K X U_Kᵀ = X for every K ⊆ E |
| (−1)-attractor | a matrix X with U_K X U_Kᵀ = −X for every K ⊆ E |
| β | ℓ N / d on a d-regular graph |

### Conventions

| Convention | Fixed as |
|---|---|
| Order of operators in one step | oracle, then coin, then shift |
| Oracle | sign flip of all local components of w, loop included |
| Broken edge | shift acts as the identity on its two arcs |
| Loop under the shift | always identity |
| Coin vector | (1, …, 1, √ℓ_v), loop last |
| Amplitudes | real |
| Arc indexing | edge e = (u, v) in the order of `networkx` `G.edges()`; arc 2e is u→v, arc 2e+1 is v→u; loop of vertex v is index 2|E| + v |
| Vertex indexing | the order of `list(G.nodes())` |
| Marked vertex | torus L×L: (L//2, L//2); cycle: vertex 0; hypercube: the all-zeros tuple; P4: vertex 1; two-triangles graph: vertex 6; random regular graph: vertex 0 |
| Loop weight on regular graphs | ℓ = β d/N |
| Loop weight on irregular graphs | ℓ_v = d_v/N |
| Noise rate p | probability that an edge is broken; drawn as `rng.random(|E|) < p`, so p = 1 breaks every edge |
| Random numbers | `numpy.random.default_rng(seed)`; run r of a point uses seed + r. The edge draws of run r come from `default_rng(seed + r)`; the loop draws (S3 only) from a second generator, `default_rng([seed + r, 1])`, so that run r sees the same broken edges at every p_loop, p_loop = 0 included (amended for S3c) |
| Standard error | over independent runs; for the coherent peak, the standard deviation of the peak over 300 bootstrap resamples of the runs |
| Deferred artifacts | F3 and T4 are not built; Sections 6.6, 6.7 and their blocks in Section 10 are kept for a possible revision and are out of scope now |

Inherited from `verification-code/lqw.py`, which was matched to the published code of Vieira, Maculan and Marquezino, Quantum Inf. Process. 25:183 (2026), `github.com/Marquezino/NoiseLackadaisicalQW`, to 2e-16 on identical broken-link masks. That match is the authority on any doubt.

### Sources

- Coined walks, Grover coin, flip-flop shift: Ambainis, Kempe, Rivosh, SODA 2005.
- Lackadaisical walk: Wong, J. Phys. A 48, 435304 (2015); Rhodes, Wong, Quantum Inf. Process. 19, 334 (2020).
- Broken-link noise: Vieira, Maculan, Marquezino, Quantum Inf. Process. 25:183 (2026), Sec. 3.
- Attractors of random unitary operations: Novotný, Alber, Jex, Cent. Eur. J. Phys. 8, 1001 (2010), Theorems IV.1 and IV.3.
- Asymptotic state as unitary part plus maximally mixed complement: Kollár, Novotný, Kiss, Jex, New J. Phys. 16, 023002 (2014), eq. (18).
- Trapped states on general graphs: Mareš, Novotný, Štefaňák, Jex, Phys. Rev. A 105, 062417 (2022), Sec. II.
- Interpolated walk and its +1 eigenvector: Krovi, Magniez, Ozols, Roland, Algorithmica 74, 851 (2016), Prop. 19; Høyer, Yu, Quantum Inf. Comput. 20, 1137 (2020), Lemma 9.

## 4. Inputs and parameters

| Parameter | Meaning | Range | Default |
|---|---|---|---|
| graph | cycle(n), torus2d(L), hypercube(n), path(4), two_triangles (edges (0,1),(1,2),(0,2),(3,4),(4,5),(3,5),(6,0),(6,3)), random_regular(3, 6, seed=0) (edges (0,1),(0,4),(0,5),(1,2),(1,4),(2,3),(2,5),(3,4),(3,5), connected) | per task | — |
| β | scaled loop weight | F1: {1/8, 1/4, 1/2, 3/4, 1, 3/2, 2, 3, 4, 8}; T1 regular rows: {1/2, 1, 2}; F3 sweep: 21 log-spaced values in [1/4, 4] | 1 |
| p | edge failure probability | Monte Carlo 0.01; exact channel 0.3 | 0.01 |
| p_loop | loop failure probability | {0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1} | 0 |
| T | steps per run | 6000 (F1); F2 by p_loop (amended 2026-11-09, S7): 6000 at 0; 20000000 at 1e-4; 6667000 at 3e-4; 2000000 at 1e-3; 667000 at 3e-3; 200000 at 1e-2; 30000 at 3e-2 and 0.1; 20000 (control C7) | 6000 |
| runs | independent runs per point | 8 (F1); 32 (F2) | 8 |
| seed | base seed | recorded | 12345 |

## 5. Tasks, in priority order

| # | Task | Priority | Produces | Needs decided first | Done when |
|---|---|---|---|---|---|
| S1 | Adapt `verification-code/lqw.py` into `src/`; write every Section 7 check as a test; compute T1 | P0 | T1 | The published repository must be cloned into `pubrepo/` for check C4 (see Section 7) | `make test` green; `out/t1.tex` and `out/t1.csv` with all rows of Section 10 |
| S1b | Explainer notebook for `src/lqw.py` and `src/attract.py`: the model, both engines and the closed form; with the arc-index simplification and the test rationales of Section 15 | P0 | `notebooks/explainer.ipynb` | — | The notebook runs top to bottom from a clean kernel; every check in `tests/` states why it exists; `make test` green, the notebook check included |
| S2 | Monte Carlo collapse on the 16×16 torus and the 10-cube; exact closed form on both at the same β; draw F1 | P0 | F1 | — | `out/f1.pdf` from `data/proc/f1.csv`; every point within 3 SE of the exact value |
| S2b | Explainer notebook for S2: `scripts/run_s2.py`, `figures/fig_f1.py` and the large-graph closed form; the four passages of Section 15.1 | P0 | `notebooks/s2_explainer.ipynb` | — | The notebook runs top to bottom from a clean kernel; `make test` green, its notebook check included |
| S3 | Loop-failure sweep, 32 runs; exact limit for the 16×16 torus; draw F2 | P0 | F2 | — | `out/f2.pdf`; peak and plateau from the same runs; the p_loop = 0.1 point within 3 SE of the exact limit |
| S3b | Explainer notebook for S3: `scripts/run_s3.py`, `figures/fig_f2.py`, the loop-failure coin and the loop-failure limit; the four passages of Section 15.1 | P0 | `notebooks/s3_explainer.ipynb` | — | The notebook runs top to bottom from a clean kernel; `make test` green, its notebook check included |
| S3c | Draw loop failures from their own generator (Section 3, *Random numbers*; Section 6.1, step 6) so that every F2 point shares run r's edge history; write the S2 raw files atomically, as `run_s3.py` does; recompute the S3 runs with p_loop > 0 and redraw F2; update `s3_explainer.ipynb` to the new numbers | P0 | F2 (redrawn) | — | `make test` green, including two S3c checks in `tests/test_s3c.py`: a run at p_loop > 0 small enough that no loop fails reproduces the p_loop = 0 run exactly, and an interrupted S2 write leaves no file behind; every p_loop = 0 file in `data/raw/s2/` and `data/raw/s3/` unchanged; `out/f2.pdf` redrawn; the p_loop = 0.1 point within 3 SE of the exact limit |
| S6 | Time trace F5 (added 2026-11-01): the noiseless P_t to t = 6000, P̄₀ and P_closed on the 16×16 torus at β = 1, and the run average of the 32 S3 runs at p_loop = 0 (Section 6.8); draw F5. Section 6.5 moves to the Schur form | P1 | F5 | — | `make test` green, C13 and C14 included; `out/f5.pdf` from `data/proc/f5.csv`; every P̄₀ of T1 unchanged to 1e-12 |
| S7 | F2's plateaus at full relaxation (added 2026-11-09): the five points p_loop = 1e-4 to 1e-2 are run to the T of Section 4, with the seeds of S3, into `data/raw/s3long/`; the files of `data/raw/s3/` stay as they are. A long run stores only its first 256 steps of P_t and the means of P_t over 1000 equal consecutive blocks, since a full series would take gigabytes; the plateau is the mean of the last 100 blocks, which is exactly the mean over the last 10% of the steps | P0 | F2 | — | `make test` green, C15 included; `out/f2.pdf` from the new `data/proc/f2.csv` |
| S8 | Split T1's printed version (added 2026-11-13): the regular rows stay in `out/t1_short.tex`, the two loop-failure rows go to a new `out/t1_loop.tex` (Section 10, T1), and the LaTeX outputs print \|difference\| as a×10⁻ᵇ | P1 | T1 (re-rendered) | — | `make test` green, the T1 table tests included; `out/t1_short.tex` and `out/t1_loop.tex` from `data/proc/t1.csv`; no number of `data/proc/t1.csv` changed |

Every task runs the same four steps:

1. State the approach before editing anything: name the files the task will touch and the order of the work. Then wait for the owner's reply.
2. Write the Section 7 checks this task needs first, as runnable tests, and watch them fail. Then write the code that makes them pass.
3. Finish with `make test` green and the task's artifact in `out/`.
4. Append a block to `progress.md`, then stop. Start the next task in a new session.

Work top down. Do not start S3 because S2 is blocked; report that S2 is blocked. The reference implementation already produces every artifact in raw form: adapt it, do not rewrite it, and do not change any convention in Section 3.

## 6. Algorithms

### 6.1 State-vector Monte Carlo (S2, S3)

1. Build the arc index of Section 3. Store, per index, its vertex and its partner (a loop is its own partner).
2. Store the coin weight vector w (1 on arcs, √ℓ_v on loops) and, per vertex, n_v = d_v + ℓ_v.
3. Oracle: multiply the local components of w by −1.
4. Coin: a_v = Σ_{local components of v} w ψ / n_v via `numpy.bincount(vertex, weights=w*ψ)`; set ψ ← 2 w a_{vertex} − ψ.
5. Shift: draw intact = (`rng.random(|E|)` ≥ p); for every arc of an intact edge take the partner's value; leave the rest.
6. Loop failure: draw present = (`rng_loop.random(N)` ≥ p_loop), from the second generator of Section 3, *Random numbers*, so the edge draws of step 5 do not depend on p_loop; for absent loops set the weight entry to 0 and n_v to d_v in step 4 for that step only.
7. Record P_t after every step. Check the norm every 1000 steps; abort if it deviates from 1 by more than 1e-9.
8. Plateau: mean of P_t over the last ⌊T/10⌋ steps; standard error over runs. Coherent peak: maximum over the coherent window of the run-averaged P_t; uncertainty by 300 bootstrap resamples of the runs.

### 6.2 Exact averaged channel (S1)

1. Build M₀ = C R (all edges broken) by applying one step to each basis vector.
2. Φ = M₀ ⊗ M₀ (row-major vec: vec(A ρ Bᵀ) = (A ⊗ B) vec(ρ)).
3. For every edge e, with perm_e the permutation of the D² row indices induced by P_e: Φ ← (1 − p) Φ[perm_e, :] + p Φ. The factors commute.
4. Exact limit: square Φ sixteen times; apply to vec(ρ₀); read P; apply Φ once more; read P again. Report both.
5. Do not build Φ for D > 100 (D = 80 is 330 MB).
6. Loop-failure channel (T1's loop-failure rows): E[C ⊗ C] has blocks E[C_v] ⊗ E[C_u] for u ≠ v and (1 − p_loop) C_v ⊗ C_v + p_loop C_v' ⊗ C_v' for u = v, where C_v' is the coin with the loop of v absent; build it as kron(E[C], E[C]) and then overwrite each vertex's diagonal block; then Φ = E[S ⊗ S] · E[C ⊗ C] · (R ⊗ R). Check that p_loop = 0 reproduces step 3 exactly.

### 6.3 Subspaces and closed forms (S1, S2, S3)

1. Edge-symmetric basis B: one column per edge (1 on both arcs), one per loop.
2. Constraint rows at v: "orthogonal to s_v" is the row w restricted to the local components of v; "proportional to s_v" is the d_v rows w_a ψ_b − w_b ψ_a = 0 for local components b ≠ a with a fixed.
3. T₊ = null space of (proportional at unmarked, orthogonal at w) · B; T₋ = null space of (orthogonal at unmarked, proportional at w) · B. `numpy.linalg.svd`, relative tolerance 1e-10; orthonormalise by QR.
4. T_free: within T₋, the null space of the rows "loop components" and "local components of w".
5. Closed forms as in Section 3. For D = 11264 (10-cube) do not form Π_rest densely: t3 = Tr(Π_rest ρ₀) · [ (d_w+1) − ‖T̂₊|_w‖² − Σ_j ‖(T₋_j)|_w‖² ] / dim(rest), with Tr(Π_rest ρ₀) = 1 − ‖Π₊ψ₀‖² − ‖Π₋ψ₀‖².

### 6.4 Fixed-point count (S1, D ≤ 100)

1. Generators: U_E (all intact) and U_{E∖e} for every edge e. Their products generate every U_K, because U_{E∖e} U_Eᵀ = P_e and U_∅ = C R.
2. M₊ = Σ_i (2I − G_i − G_iᵀ) and M₋ = Σ_i (2I + G_i + G_iᵀ), G_i = U_i ⊗ U_i. Fixed points = null space of M₊; (−1)-attractors = null space of M₋.
3. Count eigenvalues below 1e-7 with `numpy.linalg.eigvalsh`.
4. Loop-failure rows: add the generators S_E C_v' R for every vertex v.

### 6.5 Noiseless time average (S1)

Complex Schur form U_E = Z T Z† (`scipy.linalg.schur`, `output='complex'`). U_E is orthogonal, hence normal, so T is diagonal: its diagonal holds the eigenvalues and the columns of the unitary Z are orthonormal eigenvectors. Cluster the eigenvalues at 1e-8; Q_k projects onto the span of a cluster's columns of Z; P̄₀ = Σ_k ‖Π_w Q_k ψ₀‖². D ≤ 1280. *(Amended 2026-11-01. The method was `numpy.linalg.eig` with QR per cluster. It fails on the 16×16 torus, where the eigenvalues −1 and +1 of U_E have multiplicities 509 and 255 and eig's eigenvectors inside those eigenspaces are numerically dependent; no QR recovers them. Both methods agree on every graph of T1 to 1e-12.)*

### 6.6 Optimal β (deferred; F3 not built)

1. Plateau optimum: evaluate the closed form on the 16×16 torus at 61 values of β in [0.9, 1.1]; report the arg-max to 0.005. It does not depend on p.
2. Peak optimum: for each p, sweep 21 log-spaced β in [1/4, 4], 8 runs, T = 6000; the arg-max over β of the coherent peak, refined by a three-point parabola in log β through the maximum and its neighbours; uncertainty by bootstrap over runs (300 resamples). If the arg-max is at a grid edge, report the edge and flag it.

### 6.7 Relaxation time (deferred; T4 not built)

1. Where D ≤ 100: eigenvalues of Φ by `numpy.linalg.eigvals`; the relaxation time is −1/ln|λ₂| with λ₂ the largest modulus strictly below 1 (exclude eigenvalues within 1e-9 of ±1).
2. Where D > 100: fit A e^(−t/τ) + P_∞ to the run-averaged P_t over t ≥ 2 × coherent window, with P_∞ fixed at the closed form; report τ.
3. On the 4×4 torus do both and report both.

### 6.8 Time trace (S6)

1. Noiseless P_t: apply U_E to ψ₀ one step at a time, t = 1, …, 6000, reading P after each step.
2. Run average: the mean over the 32 runs of the P_t stored in `data/raw/s3/ploop0_r*.npz` (p = 0.01, p_loop = 0, T = 6000). No new Monte Carlo.
3. Reference values: P_closed (Section 6.3), P̄₀ (Section 6.5), the uniform level 1/N.
4. Outputs: `data/proc/f5.csv`, one row per step (t, noiseless P_t, run-averaged P_t), and `data/proc/f5_lines.csv`, the three reference values.

## 7. Correctness checks, mandatory

Each check ships as a test in `tests/`, named `test_c<k>_...`. `make test` runs them all. No number is believed while any test is red.

| # | Check | Expected | Tolerance | Blocking |
|---|---|---|---|---|
| C1 | U_K orthogonal for five random K on the 3×3 torus | U_KᵀU_K = I | 1e-12 | yes |
| C2 | Exact channel unital and trace-preserving on the 4-cycle | Φ vec(I) = vec(I); vec(I)ᵀΦ = vec(I)ᵀ | 1e-12 | yes |
| C3 | **Invariance control.** p = 1: the shift is the identity and C R ψ₀ = ψ₀ with the sign flipped at w, so P_t = 1/N for every t, in both engines | 1/N | 1e-14 | yes |
| C4 | Match to the published code: clone `github.com/Marquezino/NoiseLackadaisicalQW` into `pubrepo/`; import `pubrepo/src/noisylack.py`; replace its `generate_adjacency` by an iterator that returns pre-drawn (L,L,L,L) boolean arrays; convert each array to this code's edge mask; 16×16 torus, ℓ = 4/N, p = 0.05, 300 steps, single run | identical P_t | 1e-12 | yes |
| C5 | Vertex transitivity: closed form on the 3×3 torus for marked (0,0) and (1,2) | equal | 1e-12 | yes |
| C6 | **Literature control.** Oracle switch off, ℓ = 1: fixed points 1 + |E|² + 1 and (−1)-attractors 2|E| (Mareš et al. 2022). 3×3 torus: 326, 36. Triangle plus pendant vertex (edges (0,1),(1,2),(2,0),(2,3)): 18, 8 | exact integers | — | yes |
| C7 | Monte Carlo vs closed form, 4×4 torus, β = 1, p = 0.1, T = 20000, 8 runs | 0.283974 | within 3 SE; SE below 2e-3 | yes |
| C8 | 4-cycle, β = 1: T₊ normalised to 1 on its eight arcs equals (1 on the eight arcs, 0.70711 on the three unmarked loops, −2.82843 on the marked loop); the +1 term equals 9/49 | as stated | 1e-10 | yes |
| C9 | 3×3 torus, p = 0.3, initial state = the basis vector of arc index 0: after Φ^(2^16), the full state differs between consecutive steps by more than 1e-3 in Frobenius norm while the vertex distribution differs by less than 1e-10 | as stated | as stated | yes |
| C10 | dim T₋ = |E| − d_w + 1 and dim T₊ = number of components of G − w on P4 (both markings), the 4-cycle, the 3×3 torus and the two-triangles graph | exact integers | — | yes |
| C11 | Loop-failure channel on the 3×3 and 4×4 tori, p = 0.3, p_loop = 0.1: fixed points 1 + dim T_free² with dim T_free = 6 and 14; exact limits 5/39 and 5/66; the same limits at p_loop = 0.02 | as stated | 1e-10 | yes |
| C12 | Loop-failure channel with p_loop = 0 equals the edge-only channel | identical matrices | 1e-14 | yes |
| C13 | Noiseless time average two ways (added 2026-11-01). On the 16×16 torus at β = 1, P̄₀ by Section 6.5 against the mean of the noiseless P_t over its first 100000 steps. On the 4×4 torus at β = 1, P̄₀ against its T1 value | equal; 0.449523631468 | 1e-4 (measured: the mean is off by 1e-3 after 6000 steps and 9e-6 after 100000); 1e-10 | yes |
| C14 | F5's data hold what F5 claims (added 2026-11-01). The run average equals the mean of the 32 p_loop = 0 files of `data/raw/s3/`; the noiseless P_t equals that of U_E^t ψ₀, by the dense matrix, for the first 300 steps; P_closed equals S2's value in `data/raw/s2/exact_torus_point_b1.npz`; P̄₀ equals Section 6.5; the uniform level is 1/256 | equal | 1e-12; 1e-12; 1e-12; 1e-10; exact | yes |
| C15 | F2's long runs (added 2026-11-09). Each long run starts as the S3 run of the same p_loop and seed; the last 100 of 1000 blocks give the tail mean of the full series; the plateaus of `data/proc/f2.csv` are the means of those blocks, and at p_loop = 0, 0.03, 0.1 are those of `data/raw/s3/`; its fixed-time column is the mean over steps 5401 to 6000 of the S3 runs; for each long point the mean of the last 100 blocks agrees with that of the 100 before it; every plateau with p_loop > 0 lies near P_loop | first 256 steps identical; tail means equal; last-window drift and distance from P_loop within 3 SE | 1e-12 for the tail means | yes |

## 8. Outputs

```
data/raw/<task>/<run-id>.npz      per-run P_t, parameters, seed
data/proc/<artifact-id>.csv       aggregates with standard errors
out/<artifact-id>.pdf | .tex | .csv
out/<artifact-id>.provenance.txt  script, data file, seed, commit
```

Raw data is never edited by hand. Every processed file is regenerable from raw by one script.

## 9. How the code is laid out, and how each artifact is made

```
src/lqw.py        model and both engines, adapted from verification-code/lqw.py. No plotting
src/attract.py    subspaces, closed forms, counts, noiseless average, relaxation
scripts/run_s1.py run_s2.py run_s3.py run_s6.py   one runnable script per task
figures/tab_t1.py fig_f1.py fig_f2.py fig_f5.py   one script per artifact
tests/            the Section 7 checks, the notebook checks of Section 15, and the S3c checks
notebooks/explainer.ipynb   the readable walk-through of the model, the two engines and
                  the closed form. Hand-written, small instances, not an artifact. Tracked
notebooks/s2_explainer.ipynb s3_explainer.ipynb   the same for S2 and S3 (Section 15.1). Tracked
notebooks/primer.ipynb   the first notebook to read (Section 15.2). Tracked
verification-code/  the session-zero independent implementation and its logs. Tracked, frozen, never edited
pubrepo/          the published repository, cloned, read-only, used by C4 only. Not tracked
Makefile          make test; make t1 f1 f2 f5; make all
.venv/            the project virtual environment, created from requirements.txt. Not tracked
.gitignore        pubrepo/, out/, roadmap.md, progress.md, __pycache__/, .venv/
```

`verification-code/` is committed once, in the first commit, exactly as it stands, and is then left alone. It is the record that the numbers were reproduced from the model description by code that had never seen the published implementation; editing it later destroys that meaning. New work goes in `src/`, and S1 adapts from it by copying, not by moving.

Computing and drawing are separate programs. One script per artifact. Tables generated as LaTeX and CSV, never typed. Each artifact records its provenance in a sidecar file. The ugly version first, at the smallest size. Standard `matplotlib` only. One exception (owner, 2026-11-09): the legends of F1 and F2 draw their symbol without the error bar, because the bars are smaller than the markers and the default symbol would show one the plot does not.

## 10. Figures and tables, one block each

**T1** — rows: 4-cycle (w = 0) at β ∈ {1/2, 1, 2}; 3×3 torus at β ∈ {1/2, 1, 2}; 4×4 torus at β ∈ {1/2, 1, 2}; random 3-regular graph on 6 vertices at β = 1; P4 marked at vertex 1, ℓ_v = d_v/4; two-triangles graph, ℓ_v = d_v/7; loop-failure rows: 3×3 torus and 4×4 torus at β = 1, p_loop = 0.1. Columns: graph, N, |E|, d_w, β, dim T₊, dim T₋, fixed points, dim T₊² + dim T₋² + 1, P_closed, P_exact (even), |difference|, t1, t2, t3, P̄₀ (regular rows only; loop-failure rows show dim T_free and P_loop instead of dim T₊, dim T₋ and P_closed). Digits: probabilities to 6 decimals; difference in scientific notation with 1 digit. Script `figures/tab_t1.py`. The same script also writes `out/t1_short.tex`, the version printed in the paper: the same rows, with the columns graph, β, dim T₊, dim T₋, fixed points, dim T₊² + dim T₋² + 1, P_closed and |difference| copied cell for cell from the full table; the paper points to `data/proc/t1.csv` for the rest. It is a second rendering of T1, not a separate artifact (amended 2026-10-03). Labels (amended 2026-10-31): the fixed-points column is headed dim Fix, the dimension of the fixed-point space, and the random 3-regular graph's row is labelled "triangular prism", which it is; the data file keeps its own names. Split (amended 2026-11-13, S8): `out/t1_short.tex` holds the twelve regular rows only, and the two loop-failure rows go to `out/t1_loop.tex`, printed in the paper's self-loop section, with the columns graph, dim T_free, fixed points, 1 + dim T_free², P_loop and |difference|, copied cell for cell from the full table; β, p and p_loop, equal in both rows, go in its caption. Like `t1_short.tex`, it is a rendering of T1, not a separate artifact. In the LaTeX outputs the difference is printed as a×10⁻ᵇ ($2.9\times10^{-12}$); `out/t1.csv` keeps 2.9e-12. `out/t1.tex` and `out/t1.csv` keep all fourteen rows. Fallback: the four regular rows at β = 1.

**F1** — x-axis: β, log scale, 1/8 to 8. y-axis: plateau, linear, 0 to 0.3. Series: Monte Carlo markers with error bars for the 16×16 torus and the 10-cube; the exact closed-form curve for each (61 log-spaced β); the curve β/(1+β)². Five series. Error bars: standard error over 8 runs. Measures: plateau to 1e-3; exact values to 1e-6. Priority P0, main text. Script `figures/fig_f1.py`. Fallback: torus only, plus a table.

**F2** — x-axis: p_loop, log scale 1e-4 to 0.1, with the p_loop = 0 point at the left edge, drawn at 3e-5 with its tick labelled 0, since 1e-4 is itself a data point. y-axis: probability, log scale, 1e-3 to 1 (amended 2026-10-02: on a linear axis the two reference lines, near 0.004, merge with the horizontal axis). Series: coherent peak (bootstrap error bars), plateau (standard error over 32 runs) and, added 2026-11-09, the plateau at fixed time, the mean of P_t over steps 5401 to 6000 of the S3 runs at every p_loop (standard error over 32 runs); reference lines: the uniform level 1/256 and the loop-failure exact limit (d_w+1)/(D − dim T_free) for the 16×16 torus. T as in Section 4, about 2000/p_loop for the five points from 1e-4 to 1e-2 (amended 2026-11-09: T was 6000 or 30000, and those five plateaus were still decaying). The decay is not a single exponential and slows down late: runs to t p_loop = 4000 at p_loop = 3e-3 and 1e-2 flatten only at t p_loop of about 1500, so the last 10% of the steps start at 1800. Measures: plateau to 3e-3 (standard error over 32 runs); coherent peak to 0.025 (standard deviation over 300 bootstrap resamples). Provisional (2026-10-02): to be revisited before the co-author pass; tightening it means raising the run count in `scripts/run_s3.py`, which keeps the existing runs. Priority P0. Script `figures/fig_f2.py`. Fallback: table of the eight points.

**F5** (added 2026-11-01) — x-axis: step t, log scale, 1 to 6000. y-axis: success probability, linear, 0 to 1. Series: the noiseless P_t (p = 0); the run-averaged P_t of the 32 S3 runs at p_loop = 0 (16×16 torus, β = 1, p = 0.01); reference lines P_closed, P̄₀ and the uniform level 1/256. Five series. No error band: the claim is the shape, a coherent peak and then a plateau, and the plateau's uncertainty is F2's p_loop = 0 point. Priority P1, an exception to the register's displacement rule. Scripts `scripts/run_s6.py` (compute, Section 6.8) and `figures/fig_f5.py` (draw). Fallback: none.

**F3 (deferred, do not build)** — rows: p ∈ {0.01, 0.1, 0.3}. Columns: exact plateau optimum β* (to 0.005, same in every row), peak optimum β_peak with bootstrap uncertainty, the coherent peak at β_peak. Digits: 3 for β, 3 for probabilities. Script `figures/tab_f3.py`. Fallback: one row.

**T4 (deferred, do not build)** — rows: 4×4 torus (gap and fit), 8×8 torus (fit), 16×16 torus (fit); columns: p ∈ {0.01, 0.1, 0.3}; entries: relaxation time in steps, two significant digits, with the fit's standard error. Script `figures/tab_t4.py`. Fallback: two sizes, one p.

## 11. Scale and resources

Largest Monte Carlo instance: 10-cube, D = 11264, T = 6000, 80 runs for F1, about ten minutes; F2's five long points of S7, 32 runs each, 945 million steps, about 50 minutes on ten cores. Largest dense exact instance: D = 80 (330 MB). Largest eigenproblem: D = 1280 for the noiseless average, seconds. Everything runs on one machine with 16 GB.

**Approval threshold**: any script expected to run longer than 30 minutes, any instance with D > 20000, or any dense matrix above 2 GB, is not launched without asking.

## 12. Reproducibility

Seeds recorded per run. Environment pinned in `requirements.txt` (numpy 2.β, scipy 1.17, networkx 3.6, matplotlib, and nbclient, nbformat and ipykernel for the Section 15 notebook check). The pins are enforced by a project virtual environment, not merely declared: `python3 -m venv .venv`, then `.venv/bin/python3 -m pip install -r requirements.txt`, and every `make` target is run from it (`source .venv/bin/activate`, or `make test PYTHON=.venv/bin/python3`). Without it the code runs against whatever the machine's shared environment happens to hold, and a version moving under a quoted number would not be noticed. `make all` regenerates every artifact from raw data.

## 13. Acceptance criteria

`make test` passes from a clean checkout with every Section 7 entry represented; every sweep covers its stated range; every artifact in Section 2 exists in `out/`, made by `make`; `make all` runs clean from an empty `out/`; `progress.md` has a block per finished task.

## 14. Out of scope

No artifact outside Section 2. No extra panel, series, lattice, or parameter value. No refactoring beyond the current task. No plotting abstraction and no restyling. No change to the model or to any convention in Section 3. No silent parameter change. No multiple marked vertices, static percolation, continuous-time walks, or other search algorithms. If something in this spec appears wrong or impossible, stop and report it. Adding an artifact requires an amendment to the roadmap's register, which is not the agent's decision to make.

## 15. The explainer notebooks

`notebooks/explainer.ipynb` exists so that a quantum-walk reader can understand the model and the code before opening `src/`. It is documentation, not an artifact, and the register in Section 2 does not govern it.

It is exempt from the artifact discipline: it is written by hand rather than generated, carries no provenance sidecar, and is not built by `make all`. Its code is written for reading, not for speed or reuse, and need not match `src/` in structure. It runs only on instances small enough to execute in seconds, and agrees with `src/` to 1e-3, no more. Where it simplifies, it says so in prose.

It covers the model, both engines and the closed form, i.e. `src/lqw.py` and `src/attract.py`. It does not restate Section 3: where a convention matters it points at Section 3 and shows one worked example instead of repeating the rule.

Three passages carry the weight, because they are where a reader of `src/` gets stuck. The arc and loop indexing, worked by hand on one small graph until the index of every component, and its partner under the shift, is visible. One Monte Carlo step written out vertex by vertex, slow and explicit, and shown to agree with `src/`. And the averaged channel built first as the plain sum over all 2^|E| broken-link configurations of a 4-cycle, then shown to equal the edge-by-edge construction `src/` uses.

S1b may also simplify the arc-index bookkeeping in `src/lqw.py` wherever a plainer form costs nothing at run time; the construction of `partner`, which happens once, is the known offender. The vectorised coin stays as it is: it is what makes the 10-cube affordable in S2, and the notebook carries its readable twin instead. This is the only exception to Section 14's ban on refactoring outside the current task, and it extends no further than the indexing.

Every file in `tests/` that holds a check opens with a short paragraph saying why that check exists: what it would catch, and what is wrong if it goes red. Shared setup such as `tests/_ctx.py` carries no check and needs none.

The checks are not equally strong, and a reader must be able to tell them apart without deriving it. C1 and C2 do reject many wrong implementations, but they constrain the operators only up to the order in which those are applied: any composition of a permutation, a reflection and a sign flip is orthogonal, and its channel unital and trace preserving, whatever the order and whichever vertex is marked. C4 is the only check that can see the order of oracle, coin and shift, since C3 cannot either: at p = 1 the initial state is already the coin's fixed point, so the two orderings agree there.

Where the expected values come from differs too, and matters more than it looks. C4 takes its from the published implementation and C6 its from published counts, so those two can fail against the outside world. C10 derives its own inside the test, from the components of G − w, by a route that shares no code with the subspace construction it checks. The remaining checks compare this code against literals fixed in Section 7, which were produced by this code and its frozen sibling in `verification-code/`: they establish internal consistency, not external correctness, and Section 13's "no number is believed while any test is red" should be read in that light.

One test, `tests/test_notebook.py`, executes the notebook from a clean kernel and checks two or three of its numbers against `src/` at 1e-3. It is not one of the Section 7 checks and carries no C number; Section 7's "no number is believed while any test is red" is unaffected by it.

### 15.1 The S2 and S3 notebooks

`notebooks/s2_explainer.ipynb` and `notebooks/s3_explainer.ipynb` do for S2 and S3 what `explainer.ipynb` does for S1: they let a quantum-walk reader who does not program understand what `scripts/run_s2.py`, `scripts/run_s3.py`, `figures/fig_f1.py` and `figures/fig_f2.py` compute, and how far to trust F1 and F2, before opening the scripts. Everything said above about `explainer.ipynb` holds for them too: documentation, not artifacts; hand-written; no provenance sidecar; not built by `make all`; code written for reading; agreement with `src/` to 1e-3; simplifications said in prose; Section 3 pointed at, not restated. They assume `explainer.ipynb` has been read and do not repeat it. Their own computations run on instances small enough to execute in seconds; to show the full-size runs they may read the committed files in `data/raw/s2/` and `data/raw/s3/`, which they never write. They add nothing to `src/`, `scripts/` or `figures/`.

Four passages carry the weight in each, because they are where six cold readers of the S2 and S3 code got stuck.

`s2_explainer.ipynb`:

1. Why β = ℓN/d, and what the curve β/(1+β)² is. On a d-regular graph with G − w connected (so that T₊ is one-dimensional, by C10; true of every torus and hypercube) and ℓ = βd/N, the +1 term of the closed form is t1 = β(N−1)²/(N + β(N−1))² (Krovi, Magniez, Ozols, Roland, Prop. 19, through the Høyer–Yu isometry; Section 3, Sources), which tends to β/(1+β)². Shown numerically against `closed_form` on small regular graphs, first at the same ℓ and then at the same β, and with the gap between the finite-N curves and β/(1+β)² on the two F1 lattices.
2. The closed form on the F1 lattices: t1, t2, t3 and the dimensions of T₊, T₋ and rest, read from `data/raw/s2/`; the t3 shortcut of Section 6.3, step 5, computed both densely and by the two trace identities on a small graph. Stated plainly: above D = 100 no fixed-point count is possible, so on the 16×16 torus and the 10-cube the claim that nothing beyond T₊ and T₋ survives is tested only by the Monte Carlo agreement.
3. Trajectory against channel. On a small graph: the exact channel limit, the run-average of P_t at a fixed late step, and the tail mean of single runs, side by side, so that the plateau is seen to estimate the channel's long-time value; why the period-2 part of that limit does not make P alternate. Then one full-size P_t trace per lattice from `data/raw/s2/`, with the tail window marked, to show whether the run has relaxed by then.
4. The statistics of F1: the standard error over 8 runs, what "within 3 SE" means with 8 runs, what the 20 z-values in `data/proc/f1.csv` should look like if all is well, and the effect of run r of every point sharing the seed 12345 + r.

`s3_explainer.ipynb`:

1. The loop-absent coin worked by hand at one vertex, as the reflection about |g_v⟩, shown to agree with `loop_coin_weights` and `coin`; what the sign flip of the loop amplitude means.
2. Why loop failure leaves only T_free trapped, shown on a small torus by checking which states the loop-absent coins leave fixed; the dimension of T_free counted on the 3×3, 4×4 and 16×16 tori; the arithmetic of the loop-failure limit on the 16×16 torus, (d_w+1)/(D − dim T_free) = 5/1026, and why it lies above 1/N.
3. The plateau at finite T. The run-averaged P_t against t at each p_loop, from `data/raw/s3/`, against the exact loop-failure limit, so that the reader sees which points of F2 have relaxed to that limit within T and which are a value on a decay still under way; and why T changes at p_loop = 1e-3.
4. The coherent window and the coherent peak: the window on a P_t trace, the peak as the maximum of the run-averaged P_t, the bootstrap of Section 6.1 written out in words and by hand, why a maximum is biased upward, and why the bootstrap spread is nearly the same at every p_loop.

`tests/test_notebook.py` executes each notebook from a clean kernel and checks two or three of its numbers against `src/` or `data/` at 1e-3, as for `explainer.ipynb`. These are not Section 7 checks and carry no C numbers.

### 15.2 The primer notebook

`notebooks/primer.ipynb` is the first notebook to read, for a reader who knows coined quantum walks on regular graphs but not lackadaisical walks, broken links or irregular graphs. It covers the lackadaisical walk, why its state space is a direct sum of one block per vertex rather than coin ⊗ position, the observations of the published paper and the trapped state that explains them, and the loop-absent coin as one changed block. Everything said above about the explainer notebooks holds for it. `tests/test_notebook_primer.py` executes it and checks three of its numbers against `src/` at 1e-3.
