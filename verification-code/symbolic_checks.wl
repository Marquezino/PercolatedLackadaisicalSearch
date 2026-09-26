(* Symbolic checks run in Mathematica on 2026-09-17/18. Evaluate top to bottom. *)

(* 1. Exact +1 term on a d-regular graph with N vertices, loop weight ell, and its large-N limit. *)
normT2 = d N + (N - 1) ell + d^2/ell;
overlap = (N - 1) (d + ell)/Sqrt[N (d + ell)];
normTw2 = d + d^2/ell;
t1 = Simplify[overlap^2 normTw2/normT2^2];
t1x = Simplify[t1 /. ell -> x d/N];
Print[{Simplify[t1], Limit[t1x, N -> Infinity, Assumptions -> {x > 0, d > 0}],
  Simplify[t1x - x (N - 1)^2/(N + x (N - 1))^2], Series[t1x, {N, Infinity, 1}] // Normal // Simplify}];
(* Output obtained: t1 = d ell (N-1)^2 / ((d + ell (N-1))^2 N); limit x/(1+x)^2; difference 0;
   expansion x/(1+x)^2 - 2x/(N (1+x)^3). *)

(* 2. Local kill test for the Mares et al. (arXiv:2202.09582, App. A) template with weighted loops and an oracle.
   Vertex of degree d has d paired arcs then one loop arc. *)
coin[d_, l_, marked_] := Module[{phi = Append[ConstantArray[1, d], Sqrt[l]], G},
  G = 2 Outer[Times, phi, phi]/(d + l) - IdentityMatrix[d + 1]; If[marked, -G, G]];
swap[D_, a_, b_] := Module[{P = IdentityMatrix[D]}, P[[{a, b}]] = P[[{b, a}]]; P];
constraints[degs_, ls_, marked_, edges_, lam_] := Module[{blocks, C, D, rows},
  blocks = MapThread[coin[#1, #2, #3] &, {degs, ls, marked}];
  C = BlockDiagonalMatrix[blocks] // Normal; D = Length[C];
  rows = {KroneckerProduct[C, C] - lam IdentityMatrix[D^2]};
  Do[With[{P = swap[D, e[[1]], e[[2]]]}, AppendTo[rows, KroneckerProduct[P, P] - IdentityMatrix[D^2]]], {e, edges}];
  {Join @@ rows, D}];
f[D_, i_, j_] := Module[{v = ConstantArray[0, D^2]}, v[[(i - 1) D + j]] = 1; v];
(* Test A: two vertices of degree 2, lambda = -1, edge = arc 1 of u (index 1) <-> arc 1 of v (index 4).
   Reports {dim of solution space, values of X[1,1]-X[1,4] on a basis}. Expected: all zero for every lu, lv. *)
testA[marked_] := Module[{A, D, ns, fun},
  {A, D} = constraints[{2, 2}, {lu, lv}, marked, {{1, 4}}, -1];
  ns = NullSpace[A]; fun = f[D, 1, 1] - f[D, 1, 4]; {Length[ns], Simplify[fun . # & /@ ns]}];
Print[{testA[{False, False}], testA[{True, False}], testA[{False, True}]}];
(* Output obtained: {{6,{0,0,0,0,0,0}}, {8,{0,...}}, {8,{0,...}}}: the identity holds for all lu, lv. *)

(* Test B (lambda = +1 propagation along u-v-t, degrees 2,2,2) exceeded a 280 s limit when run as a full symbolic
   null space. Suggested route: substitute random rational values for lu, lv, lt and use exact arithmetic, or
   reduce to the block form of Mares et al. eqs. A21-A26 before solving. The numerical version
   (check7_local.py, Test B) holds to 1e-15 in every case tried. *)
testB[marked_] := Module[{A, D, ns, f1, f2, c, K},
  {A, D} = constraints[{2, 2, 2}, {lu, lv, lt}, marked, {{1, 4}, {5, 7}}, +1];
  ns = NullSpace[A]; f1 = f[D, 1, 1] - f[D, 1, 4]; f2 = f[D, 5, 5] - f[D, 5, 7];
  c = Simplify[f1 . # & /@ ns]; K = NullSpace[{c}];
  {Length[ns], Length[K], Simplify[(f2 . (#.ns)) & /@ K] // DeleteDuplicates}];
