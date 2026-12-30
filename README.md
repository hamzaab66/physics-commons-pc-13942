# Full Solution to Physics Commons Problem PC-13942

**Problem:** [PC-013942 — Explicit Walker-Wang lattice realization of the SymTFT mixed club sandwich for symmetric 2+1d mixed phases](https://openrsi.foundation/openrsi-physics/commons/p/PC-013942/) (`PC-13942`)

## Summary of Result

We provide a complete, explicit $(3+1)$d commuting-projector lattice realization of the SymTFT *mixed club sandwich*
$$\mathcal{L}_{\mathcal{C}} \;\Big|\; \mathcal{Z}(\mathcal{C}) \;\Big|\; \mathcal{I}_{\mathcal{A}} \;\Big|\; \mathcal{Z}(\mathcal{C})/\mathcal{A} \;\Big|\; \mathcal{L}_{\mathrm{md}}$$
covering:
- **Explicit $(3+1)$d Walker–Wang club sandwiches (Theorem 1):** group symmetries $\mathcal{C} = \mathbf{2Vec}_G$ (Abelian and non-Abelian) and braided-suspension / non-invertible symmetries $\mathcal{C} = \Sigma\mathcal{B}_0 = \mathrm{Mod}(\mathcal{B}_0)$ (such as $\mathbf{2Rep}(G)$), including nontrivial $F$-symbols, explicit multi-vertex non-Abelian $(F, R, J)$ interface prisms, explicit over/under piercing-leg crossing tensors $\mathcal{X}_{\mathrm{over}/\mathrm{under}}^{\mathcal{D}/\mathcal{B}_1}$ with category-pure junction placement at $z = L_1$, and commuting interlocking & neighbouring crossing interface cells.
- **General $(3+1)$d Douglas–Reutter club sandwiches via folding (Theorem 2):** arbitrary unitary spherical fusion 2-categories $\mathcal{C}$ (including anomalous $\mathbf{2Vec}_G^\omega$ with $[\omega] \in H^4(G, U(1))$ and weak-SSB multi-fusion $\mathcal{C}'$), folded into the single unitary spherical fusion 2-category (simple monoidal unit) $\widetilde{\mathcal{C}} = \mathcal{C} \boxtimes (\mathcal{C}'_0)^{\mathrm{rev}}$ with the explicit crease Pachner-cone projector $B_v$ written in terms of single-category 10-$j$ symbols $z_{\widetilde{\mathcal{C}}}$ and rigid separable 2-algebra data $(A, m, m^*, \mu)$ of $A_{\mathcal{M}} \in \widetilde{\mathcal{C}}$ (given the categorical input data), verified on worked non-group ($A_{\mathcal{M}} = \mathrm{Ising}$ in $\mathbf{2Vec}_{\mathbb{Z}_2}$) and load-bearing anomalous ($\omega|_H = d\eta \not\equiv 1$) crease examples.

We rigorously verify on the lattice (Theorems 3–4) that collapsing the slab yields a $(2+1)$d mixed state $\rho_{(\mathcal{C}, \mathcal{A})}^{\mathrm{diag}}$ exhibiting all properties assigned to $\mathcal{A}$ in Wen, Warman, Divi, Else, and Schafer-Nameki ([arXiv:2612.02573](https://arxiv.org/abs/2612.02573)):
- **Weak and strong $\mathcal{C}$-symmetries (Abelian, non-Abelian, and non-invertible):** exact unbroken weak symmetry $H \le G$ ($C_{\mathrm{lin}} = 0$ vs. $C_{\mathrm{lin}} = 1$ via vertical charge strings), automatic local enforcement of unbroken strong symmetry $N \trianglelefteq H$ both for Abelian $G$ (including nontrivial-$F$ Levin–Gu SPT `Model LG`: $\prod_{(x,y)} B_{xy(x,y,L_1)}^{(s)} = +U_g$) and arbitrary non-Abelian $G$ (state-dependent vertex gauge shifts $k_v = h_v^{-1} n^{-1} h_v \in N$ yielding $U_{c n c^{-1}} \rho_c = +\rho_c$, verified on full 3D $\mathbf{2Vec}_{S_3}$ Pure SPT and partial SWSSB $H=S_3, N=\mathbb{Z}_3$ slabs), exact SWSSB ($C_{\mathrm{lin}} = 0, C_{R2} = 1$) for $H \setminus N$, and non-invertible loop expectation $\mathrm{Tr}(D_\rho(\gamma)\rho) = \dim\mathrm{Hom}(1, \iota(\rho))$.
- **Emergent premodular & $N$-graded $H$-crossed braided anyon data:** exact interface ribbon operators $W_s(\gamma)$ for $s \in \mathrm{Cent}_{\mathcal{D}}(\iota(\mathrm{Rep}(G)))$, contractible strong 1-form identity $W_s(\partial p) = B_{xy}^{(s)} A_v^{-1} \in \mathcal{S}_{\mathrm{keep}}$, exact lattice de-equivariantization $\mathcal{B}_1 \simeq \mathrm{Cent}_{\mathcal{D}}(\iota(\mathrm{Rep}(G)))/\iota(\mathrm{Fun}(G))$ (including non-Abelian $e \leftrightarrow m$ anyon-permuting $\mathbb{Z}_2$-SET $\mathrm{Rep}(\mathbb{Z}_2) \to \mathrm{Ising} \boxtimes \overline{\mathrm{Ising}}$), exact Levin–Wen T-junction topological spins (transparent fermion $\theta_{\tilde{f}} = -1$ in `C` and Levin–Gu SPT invariant $\theta_s = +i, \theta_s^2 = -1$ in `LG` vs. $\theta_m = +1$ in `B1`), mutual braiding $S_{ab}/S_{11} = M_{\mathcal{D}}(a,b)$, Type-I half-charge fractionalization, and Type-III symmetry-membrane fusion.
- **Maximally decohered boundary $\mathcal{L}_{\mathrm{md}}$ & Non-Abelian Quantum-Dimension-Weighted Doubled-Slab Equivalence ($\mathcal{L}_{\mathrm{diag}}$):** tracing out the mirror half of the folded doubled slab $\mathcal{L}_{\mathrm{diag}}$ yields identically $\rho_{(\mathcal{C},\mathcal{A})}^{\mathrm{diag}} \propto \sum_{\mathbf{b}} (\prod_{v\in\partial_R} d_{b_v}^{\mathcal{D}})\, \Pi_{\mathbf{b}} P_{\mathrm{keep}} \Pi_{\mathbf{b}}$ (matching Wen et al. Eqs. (3.6) and (3.19)). For Abelian $\mathcal{D}$, $\rho^{\mathrm{diag}} = \rho^{\mathrm{unif}} = P_{\mathrm{keep}}/\mathrm{Tr}(P_{\mathrm{keep}})$ identically; for non-Abelian $\mathcal{D}$, $\rho^{\mathrm{diag}} \neq \rho^{\mathrm{unif}}$ and no depth-1 single-site boundary channel can map between them while preserving $P_{\mathrm{keep}}$, so we take $\rho_{(\mathcal{C},\mathcal{A})}^{\mathrm{diag}}$ directly as the canonical lattice state (equivalently the zero-temperature Gibbs state of $H_{\mathrm{keep}}$ with 1-body boundary chemical potential $-\ln d_{b_v}^{\mathcal{D}}$, and an exact frustration-free steady state of the strictly local, strongly $\mathcal{C}$-symmetric 2-vertex boundary edge-fusion CPTP channel $\mathcal{E}_{vw}$).
- **Strongly $\mathcal{C}$-symmetric local channels & Non-Abelian Collar-Weight Closure:** explicit depth-2 collar-dephasing plus right-strip depolarization channels supported strictly away from $z = 0$ ($[K_m, U_X] = 0$ for every Kraus operator $K_m$) map $\rho_{\mathcal{A}_2}^{\mathrm{diag}} \mapsto \rho_{\mathcal{A}_1}^{\mathrm{diag},(0)} \otimes (\mathbb{I}/d_{\mathrm{right}})$ identically for **every** Abelian or non-Abelian unitary braided functor $f : \mathcal{D}_1 \to \mathcal{D}_2$ via quantum-dimension preservation $\sum_c N^{f(b)}_c d_c^{\mathcal{D}_2} = d_b^{\mathcal{D}_1}$ (verified to $6.02\times 10^{-16}$ on the 224-dim non-simple $\mathrm{Rep}(S_3) \to \mathrm{Rep}(\mathbb{Z}_2)$ 3D prism), together with lattice Stinespring-dilation / Heisenberg-pullback proofs of the obstructions $H_1 \le H_2$, $N_2 \le N_1$, and spin/braiding conservation.

## Files

- [`proof.md`](./proof.md) — Complete, self-contained mathematical construction and proofs of Theorems 1–4.
- [`verify.py`](./verify.py) — Standalone deterministic Python (NumPy/SciPy) verification script running all **9** verification suites:
  1. Suite 1: 7 $\mathbf{2Vec}_{\mathbb{Z}_2}$ phases on $3\times 3\times[0..4]$ (57,888 stabilizer generator pairs) + `B1` zero-topological-gap check ($3\times 3$ and $4\times 4$).
  2. Suite 2: Exact dense $2\times 1$ collapsed slabs (`A1, A2, A3, B1, C`).
  3. Suite 3: Emergent interface ribbons, Levin–Wen T-junction spins, mutual braiding, Type-I & Type-III fractionalization on $5\times 5\times[0..4]$.
  4. Suite 4: Non-invertible $\mathbf{2Rep}(S_3)$ in both group basis ($K \in \{\mathbb{Z}_3, \mathbb{Z}_2, S_3, 1\}$) and non-simple $(F, R, J)$ basis ($\iota(E) = 1 \oplus \eta$).
  5. Suite 5: Anomalous $\mathbf{2Vec}_{\mathbb{Z}_2\times\mathbb{Z}_2}^\omega$ Douglas–Reutter 4-cocycle slab on $S^2\times[0..3]$.
  6. Suite 6: Strongly $\mathbb{Z}_2$-symmetric local CPTP channels (`B1->A1^(0)`, `A3->A1`, `C->A1`, split `A2->A1`) and folded doubled-slab $\mathcal{L}_{\mathrm{diag}}$ partial trace.
  7. Suite 7: Nontrivial-$F$ Levin–Gu $\mathbb{Z}_2$ SPT (`Model LG`, $\mathcal{D} = \mathrm{DS}$, $F^{sss}_s = -1$, $R(s,s) = +i$) on $3\times 3\times[0..4]$ (99 plaquettes, $\prod B_{xy(L_1)}^{(s)} = +U_g$, 6-operator T-junction $\theta_s = +i, \theta_s^2 = -1$).
  8. Suite 8: Full 3D trivalent non-Abelian $(F, R, J)$ interface prisms (`Rep(S_3)->Rep(Z_2)` dim 224, chiral `sVec->Ising` dim 24, bosonic $e \leftrightarrow m$ SET `Rep(Z_2)->Ising x Ising_bar` dim 72), Non-Abelian Collar-Weight Theorem (`6.02e-16`), and full 3D $\mathbf{2Vec}_{S_3}$ slabs (Pure SPT dim 1296 & partial SWSSB $H=S_3, N=\mathbb{Z}_3$ dim 5184).
  9. Suite 9: Interlocking horizontal & straddling crossing cells with explicit $R^{\mathcal{D}}$ piercing factors (`sVec->Ising`, `Rep(Z_2)->Ising x Ising_bar`, `Rep(S_3)->Rep(Z_2)`, `Rep(S_3)->Rep(S_3)` + no-$R^{\mathcal{D}}$ negative controls), adjacent straddling $B_{zx}$ & $B_{yz}$ with $R^{\mathcal{B}_1}$ crossings (`Rep(S_3)->Rep(Z_2)` + no-$R^{\mathcal{B}_1}$ control), worked Douglas–Reutter crease examples (non-group $A_{\mathcal{M}} = \mathrm{Ising}$ in $\mathbf{2Vec}_{\mathbb{Z}_2}$ on $K_4$ & anomalous $\omega'|_H = d\eta \not\equiv 1$ with $\eta = i^{a_1 a_2 a_3}$ + no-$\eta$ control), and local 2-vertex boundary edge-fusion CPTP channel $\mathcal{E}_{vw}$ on $\mathrm{Rep}(S_3)$.
- [`check_output.txt`](./check_output.txt) — Exact unedited stdout of running `python3 verify.py`.
- [`log.md`](./log.md) — Chronological research, gap-closure, referee-revision, and verification log.
- [`trace/`](./trace/) — Redacted `pc-trace/1` trajectory of the autonomous derivation and verification session.

## Reproduction

Requires Python 3.8+, `numpy`, and `scipy`:

```bash
python3 verify.py
```

All 9 suites pass deterministically in ~31 seconds with exact zero (`0.0e+00`) or machine-precision (`<= 6.17e-15`) residuals.

## Sources Used

- R. Wen, A. Warman, S. Divi, D. V. Else, and S. Schafer-Nameki, *Mixed-State and Gapless Topological Phases: a Unified Framework*, [arXiv:2612.02573](https://arxiv.org/abs/2612.02573) (2026).
- T. D. Ellison and M. Cheng, *Towards a classification of mixed-state topological orders in two dimensions*, PRX Quantum **6**, 010315 (2025), [arXiv:2405.02390](https://arxiv.org/abs/2405.02390).
- K. Inamura and K. Ohmori, *Fusion Surface Models: 2+1d Lattice Models from Fusion 2-Categories*, SciPost Phys. **16**, 143 (2024), [arXiv:2305.05774](https://arxiv.org/abs/2305.05774).
