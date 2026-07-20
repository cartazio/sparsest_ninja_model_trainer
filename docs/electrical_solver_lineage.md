# Electrical solver lineage and G8 choice

## Do not conflate these algorithms

1. **Spielman--Teng** is the original recursive nearly-linear SDD/Laplacian solver
   program, using support graphs, sparsification, and recursive preconditioning.
2. **KOSZ** (Kelner--Orecchia--Sidford--Zhu, 2013) is the simple cycle-toggling
   nearly-linear solver. It is simpler than Spielman--Teng, but it still requires a
   low-stretch spanning tree. It therefore does not remove G8's tree-construction problem.
3. **Kyng--Sachdeva** (2016) gives randomized approximate Gaussian elimination for
   Laplacians. Its point for G8 is explicit: no low-stretch tree, recursive sparsifier, or
   expander construction is required.
4. **Gao--Kyng--Spielman AC/AC2** is the later robust/practical approximate-elimination
   formulation used by `Laplacians.jl` and by the vendored Rust implementation.

Primary references:

- KOSZ: <https://arxiv.org/abs/1301.6628>
- Kyng--Sachdeva: <https://arxiv.org/abs/1605.02353>
- Gao--Kyng--Spielman: <https://arxiv.org/abs/2303.00709>
- Spielman's `Laplacians.jl`: <https://github.com/danspielman/Laplacians.jl>
- Rust AC/AC2 implementation: <https://github.com/aai-institute/approx-chol>

## Implementation law

At each G8 collection, the packed undirected functional graph is converted to a symmetric
Laplacian CSR matrix. One randomized approximate-Cholesky factor is built and reused as a
PCG preconditioner for both:

- the input-to-output terminal-flow solve; and
- every Johnson--Lindenstrauss resistance-sketch right-hand side.

The PCG state is a grounded reduced system, while the factor represents a singular full
Laplacian. Before applying the factor, code restores the missing ground-node residual so
the right-hand side sums to zero. After application, it subtracts the returned ground
potential. This is the grounded inverse induced by the full Laplacian pseudoinverse.

Convergence is accepted only after recomputing the physical residual
`||b - L phi||_2 / ||b||_2`; a small recurrence residual alone is not evidence.

CLI choices:

- `--g8_solver cg`: symmetric normalized CG, no elimination factor;
- `--g8_solver ac`: standard approximate Cholesky;
- `--g8_solver ac2 --g8_ac_k K`: AC2 with split/merge multiplicity `K`.

## First real raw-conductance probe

Run artifact: `output/g8/gemma4_1m_g8_ac2_raw_25_fair.log`.

- model shape: Gemma-4 31B text body;
- active/ambient: 1,000,000 / 29,286,727,680;
- corpus: real science/science-fiction/fantasy byte corpus;
- graph: 19,642 nodes and 771,116 edges;
- conductance clipping: disabled (`--g8_conductance_span 0`);
- solver: AC2(2);
- factorization: 585.1 ms, 19,641 elimination steps;
- terminal solve: 15 PCG iterations;
- four resistance-sketch solves: 40 PCG iterations total;
- verified physical relative residual: `9.934e-7`;
- electrical solve region: 464.9 ms;
- reverse-oriented electrical current: `3.715e-2`.

The solve result is positive: approximate elimination removes the raw graph's numerical
blocker. The reverse-current result is also substantive. Raw conductances create far more
current opposing stored neural edge orientation than the one-decade viscous arm. The causal
sampler excludes those reverse edges, so support remains forward, but viscosity appears to
regularize directional alignment as well as condition number. That needs an AC2 raw-versus-
clipped replicated arm, not a verbal conclusion.

Factor randomness is derived from the collection RNG state without advancing it. Thus the
`cg`, `ac`, and `ac2` solver arms retain identical path draws and resistance-sketch signs.
