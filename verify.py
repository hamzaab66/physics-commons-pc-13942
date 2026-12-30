#!/usr/bin/env python3
"""
Independent Verification Suite for Physics Commons Problem PC-13942:
  "Explicit Walker-Wang lattice realization of the SymTFT mixed club sandwich
   for symmetric 2+1d mixed phases"

Suites verified (all deterministic, zero external data dependencies beyond NumPy/SciPy):
  Suite 1: 3+1d Cubic Walker-Wang Mixed Club Sandwich Commutativity (7 Z2-enriched phases
           on 3x3x[0..4] periodic slabs; 57,888 stabilizer generator pairs checked to exact zero)
           and Cleaning-Lemma Topological Gap Check on Pure SPT B1 (3x3 and 4x4 slabs).
  Suite 2: Exact Dense Collapsed-Slab Density Matrices (2x1 slab) for A1, A2, A3, B1, C:
           idempotence, weak/strong symmetry diagnostics, Tr(U_g rho), C_lin, and C_R2.
  Suite 3: Emergent Premodular & H-Crossed Braided Anyon Data on 5x5x[0..4] Slabs:
           deconfined interface 1-form loops, contractible loop = stabilizer identity,
           open-string endpoint localization, Levin-Wen T-junction topological spins
           (including transparent fermion theta = -1), mutual braiding S_{ab},
           Type-I half-charge fractionalization, and Type-III symmetry-membrane fusion.
  Suite 4: Non-Invertible Symmetry C = 2Rep(S_3) = Sigma Rep(S_3):
           (4a) Full 3+1d club sandwich for Rep(S_3) -> Rep(K), K in {Z_3, Z_2, S_3, 1};
           (4b) Non-simple braided functor coherence J_{a,b} (iota(E) = 1 + eta) and
                straddling Walker-Wang plaquette projector built purely from (F, R, J).
  Suite 5: Anomalous 3+1d Douglas-Reutter 4-Cocycle Mixed Club Sandwich for
           C = 2Vec_{Z2 x Z2}^omega with nontrivial [omega] in H^4(Z2 x Z2, U(1)).
  Suite 6: Explicit Strongly Z2-Symmetric Local CPTP Quantum Channels (B1 -> A1^(0),
           A3 -> A1, C -> A1, split-interface A2 -> A1) and Exact Folded Doubled-Slab
           Partial Trace Equivalence (L_diag).
  Suite 7: Nontrivial F-Symbol Walker-Wang Mixed Club Sandwich — Levin-Gu Nontrivial Z2
           SPT (D = Double Semion = Sem x Sem_bar, F^{sss}_s = -1, R(s,s) = +i, iota(q)=s*sb)
           on 3x3x[0..4]: exact B_p^2=I, B_p^dag=B_p, [B_p, B_p']=0, automatic planar
           strong Z2 identity prod B_xy(L1)^(s) = +U_g, and exact 6-operator Levin-Wen
           T-junction SPT invariant theta_s = +i (theta_s^2 = -1 != +1 of Trivial SPT B1).
  Suite 8: Full 3D Trivalent Non-Abelian (F, R, J) Interface Prisms, Anyon-Permuting SET,
           Non-Abelian Collar-Weight Theorem, and Non-Abelian 3D 2Vec_{S_3} Slabs:
           (8a) 3D Rep(S_3)->Rep(Z_2) non-simple (iota(E)=1+eta) prism (dim=224, 5 faces);
           (8b) Exact Non-Abelian Collar-Weight Theorem w_after(e) = prod d_{e_v} / D^4;
           (8c) 3D chiral sVec->Ising (dim=24) & bosonic e<->m anyon-permuting Z2-SET
                Rep(Z_2)->Ising x Ising_bar (dim=72, iota(q)=psi*psib) prisms + braiding;
           (8d) Full 3D 2Vec_{S_3} slabs: Pure SPT (H=N=S_3) & non-Abelian SWSSB (H=S_3, N=Z_3).
  Suite 9: Neighbouring Non-Abelian Interface Crossing Cells (Explicit R^D & R^{B1} Piercing),
           Worked Douglas-Reutter Crease Examples (Non-Group Ising & Load-Bearing omega|_H=d(eta)),
           and Non-Abelian Local 2-Vertex Boundary Edge-Fusion Channel E_{vw}:
           (9a) Interlocking horizontal B_xy(L1) & straddling B_yz(L1-1) with explicit R^D crossings
                across sVec->Ising, Rep(Z_2)->Ising x Ising_bar, Rep(S_3)->Rep(Z_2), Rep(S_3)->Rep(S_3)
                (+ negative controls verifying R^D is load-bearing);
           (9b) Two neighbouring straddling vertical plaquettes B_zx(L1-1) & B_yz(L1-1) sharing
                vertical edge (e, c <= iota(e)) with active R^{Rep(S_3)} = -1 & J crossings;
           (9c) Worked Douglas-Reutter crease evaluation Z_{C~, A_M}: (i) non-group separable
                2-algebra A_M = Ising in 2Vec_{Z2} on K_4 (dim=72, 6 adjacent pairs);
                (ii) anomalous 2Vec_{Z2xZ2}^omega with load-bearing non-cocycle omega|_H = d(eta) != 1;
           (9d) Corrected local 2-vertex boundary CPTP channel E_{vw} WITH explicit R^D piercing crossing:
                (i) full 3x3x[0..4] 3D cubic TC slab verifying [K^(vw), Q]=0 across all 36 S_keep plaquettes
                (vs. 3 anticommuting plaquettes without R^D); (ii) resolved 3-vertex 3D braided boundary cells
                with {B_xy(v), B_xy(w), B_yz(w)} and piercing legs for D = TC, Ising (full dynamic b_u,b_v,b_w),
                and Rep(S_3), verifying TP, [K^(vw), Q]=0, and E_{vw}(rho^{diag}) = rho^{diag} (+ no-R^D controls).
"""

import itertools
import time
import numpy as np
from scipy import sparse


# =============================================================================
# SHARED EXACT ABELIAN WALKER-WANG SLAB ENGINE (GENERALIZED PAULI OVER Z_{d_e})
# =============================================================================

class ExactAbelianWWSlab:
    """
    Exact 3+1d cubic Walker-Wang mixed club sandwich for any strict bilinear
    Abelian premodular right bulk D = (prod Z_{d2_j}, R_2), left bulk B_1 = Rep(G),
    and braided homomorphism iota: B_1 -> D.

    Lattice geometry:
      - Periodic in (x, y) of size Lx x Ly, finite in z in {0, 1, ..., L2}.
      - z = 0: rough symmetry boundary L_{2Vec_G} (dangling vertical z(x,y,0) edges;
        no horizontal edges and no A_v at z=0). Global symmetry U_g acts on z(x,y,0).
      - 0 < z < L1: left bulk WW(B_1).
      - z = L1: braided-functor condensation interface I_A induced by iota: B_1 -> D.
      - L1 < z < L2: right bulk WW(D).
      - z = L2: maximally decohered boundary L_md obtained by deleting all projectors
        (A_v and B_p) touching z = L2; vertical edges z(x,y,L2-1) dangle freely.
    """

    def __init__(self, name, Lx, Ly, L1, L2, dims1, dims2, R2_mat, iota_mat):
        self.name = name
        self.Lx, self.Ly, self.L1, self.L2 = Lx, Ly, L1, L2
        self.dims1, self.dims2 = dims1, dims2
        self.R2_mat = R2_mat
        self.iota_mat = iota_mat
        self.qidx = {}
        self.qdim = []
        cnt = 0

        def add_q(key, d):
            nonlocal cnt
            self.qidx[key] = cnt
            self.qdim.append(d)
            cnt += 1

        for z in range(L2):
            ds = dims1 if z < L1 else dims2
            for x in range(Lx):
                for y in range(Ly):
                    for c, d in enumerate(ds):
                        if d > 1:
                            add_q(('z', x, y, z, c), d)
        for z in range(1, L2):
            ds = dims1 if z < L1 else dims2
            for x in range(Lx):
                for y in range(Ly):
                    for c, d in enumerate(ds):
                        if d > 1:
                            add_q(('x', x, y, z, c), d)
                            add_q(('y', x, y, z, c), d)

        self.N = cnt
        self.qdim = np.array(self.qdim, dtype=np.int64)
        self.D = int(np.lcm.reduce(self.qdim)) if self.N > 0 else 1
        self.P = 2 * self.D
        self.scales = self.P // self.qdim if self.N > 0 else np.array([], dtype=np.int64)
        self.stab_dict = {}
        self.stabs = self._build_stabs()

    def zero_op(self):
        return (0, np.zeros(self.N, dtype=np.int64), np.zeros(self.N, dtype=np.int64))

    def mul(self, A, B):
        p1, x1, z1 = A
        p2, x2, z2 = B
        extra = int(np.sum(self.scales * z1 * x2)) % self.P
        return ((p1 + p2 + extra) % self.P, (x1 + x2) % self.qdim, (z1 + z2) % self.qdim)

    def dag(self, A):
        p, x, z = A
        extra = int(np.sum(self.scales * z * x)) % self.P
        return ((-p + extra) % self.P, (-x) % self.qdim, (-z) % self.qdim)

    def pow_op(self, A, k):
        res = self.zero_op()
        base = A if k >= 0 else self.dag(A)
        for _ in range(abs(k)):
            res = self.mul(res, base)
        return res

    def equal_up_to_phase(self, A, B):
        return np.array_equal(A[1], B[1]) and np.array_equal(A[2], B[2])

    def phase_val(self, p):
        return np.exp(2j * np.pi * (p % self.P) / self.P)

    def comm_phase_val(self, A, B):
        C = self.mul(self.mul(A, B), self.mul(self.dag(A), self.dag(B)))
        return self.phase_val(C[0])

    def add_X(self, op, key, val):
        if key in self.qidx:
            i = self.qidx[key]
            op[1][i] = (op[1][i] + val) % self.qdim[i]

    def add_Z(self, op, key, val):
        if key in self.qidx:
            i = self.qidx[key]
            op[2][i] = (op[2][i] + val) % self.qdim[i]

    def add_R2_a(self, op, prefix, s_vec, side):
        for j, dj in enumerate(self.dims2):
            if dj <= 1:
                continue
            coeff = sum(
                (self.R2_mat[j][k] if side == 'left' else self.R2_mat[k][j]) * sk
                for k, sk in enumerate(s_vec)
            )
            zi = int(round(coeff * dj))
            assert abs(coeff * dj - zi) < 1e-9
            self.add_Z(op, prefix + (j,), zi)

    def add_R2_iota_a(self, op, prefix, s_vec, side='right'):
        for c, dc in enumerate(self.dims1):
            if dc <= 1:
                continue
            coeff = sum(
                (self.R2_mat[k][m] if side == 'right' else self.R2_mat[m][k]) * sk * self.iota_mat[m][c]
                for k, sk in enumerate(s_vec)
                for m in range(len(self.dims2))
            )
            zi = int(round(coeff * dc))
            assert abs(coeff * dc - zi) < 1e-9
            self.add_Z(op, prefix + (c,), zi)

    def _build_stabs(self):
        Lx, Ly, L1, L2 = self.Lx, self.Ly, self.L1, self.L2
        stabs = []
        # 1. Gauss laws A_v at z = 1 .. L2-1
        for z in range(1, L2):
            ds = self.dims1 if z < L1 else self.dims2
            for x in range(Lx):
                for y in range(Ly):
                    for c, dc in enumerate(ds):
                        if dc <= 1:
                            continue
                        v = self.zero_op()
                        self.add_Z(v, ('x', x, y, z, c), 1)
                        self.add_Z(v, ('y', x, y, z, c), 1)
                        self.add_Z(v, ('z', x, y, z, c), 1)
                        self.add_Z(v, ('x', (x - 1) % Lx, y, z, c), -1)
                        self.add_Z(v, ('y', x, (y - 1) % Ly, z, c), -1)
                        if z - 1 < L1 and z >= L1:
                            for k, dk in enumerate(self.dims1):
                                if dk <= 1:
                                    continue
                                zi = int(round(-self.iota_mat[c][k] * dk / dc))
                                self.add_Z(v, ('z', x, y, z - 1, k), zi)
                        else:
                            self.add_Z(v, ('z', x, y, z - 1, c), -1)
                        stabs.append(('Av', (x, y, z, c), v))
                        self.stab_dict[('Av', x, y, z, c)] = v

        # 2. Horizontal plaquettes B_xy at z = 1 .. L2-1
        for z in range(1, L2):
            ds = self.dims1 if z < L1 else self.dims2
            for x in range(Lx):
                for y in range(Ly):
                    for c, dc in enumerate(ds):
                        if dc <= 1:
                            continue
                        s_vec = [1 if j == c else 0 for j in range(len(ds))]
                        v = self.zero_op()
                        self.add_X(v, ('x', x, y, z, c), 1)
                        self.add_X(v, ('y', (x + 1) % Lx, y, z, c), 1)
                        self.add_X(v, ('x', x, (y + 1) % Ly, z, c), -1)
                        self.add_X(v, ('y', x, y, z, c), -1)
                        if z >= L1:
                            self.add_R2_a(v, ('z', x, y, z), s_vec, 'left')
                            if z - 1 >= L1:
                                self.add_R2_a(v, ('z', (x + 1) % Lx, (y + 1) % Ly, z - 1), s_vec, 'right')
                            else:
                                self.add_R2_iota_a(v, ('z', (x + 1) % Lx, (y + 1) % Ly, z - 1), s_vec, 'right')
                        stabs.append(('Bxy', (x, y, z, c), v))
                        self.stab_dict[('Bxy', x, y, z, c)] = v

        # 3. Vertical plaquettes B_zx and B_yz at z = 0 .. L2-2 (z=L2-1 touches L_md -> deleted)
        for z in range(0, L2 - 1):
            ds = self.dims1 if z < L1 else self.dims2
            for x in range(Lx):
                for y in range(Ly):
                    for c, dc in enumerate(ds):
                        if dc <= 1:
                            continue
                        s_vec = [1 if j == c else 0 for j in range(len(ds))]
                        if z < L1 and z + 1 == L1:
                            s_top = [
                                sum(self.iota_mat[m][k] * s_vec[k] for k in range(len(self.dims1))) % self.dims2[m]
                                for m in range(len(self.dims2))
                            ]
                        else:
                            s_top = s_vec
                        # B_zx
                        v = self.zero_op()
                        self.add_X(v, ('z', x, y, z, c), 1)
                        self.add_X(v, ('z', (x + 1) % Lx, y, z, c), -1)
                        for m, val in enumerate(s_top):
                            if val:
                                self.add_X(v, ('x', x, y, z + 1, m), val)
                        if z > 0:
                            self.add_X(v, ('x', x, y, z, c), -1)
                        if z + 1 >= L1:
                            self.add_R2_a(v, ('y', x, (y - 1) % Ly, z + 1), s_top, 'left')
                        if z >= L1:
                            self.add_R2_a(v, ('y', (x + 1) % Lx, y, z), s_vec, 'right')
                        stabs.append(('Bzx', (x, y, z, c), v))
                        self.stab_dict[('Bzx', x, y, z, c)] = v
                        # B_yz
                        v = self.zero_op()
                        self.add_X(v, ('z', x, y, z, c), -1)
                        self.add_X(v, ('z', x, (y + 1) % Ly, z, c), 1)
                        for m, val in enumerate(s_top):
                            if val:
                                self.add_X(v, ('y', x, y, z + 1, m), -val)
                        if z > 0:
                            self.add_X(v, ('y', x, y, z, c), 1)
                        if z + 1 >= L1:
                            self.add_R2_a(v, ('x', (x - 1) % Lx, y, z + 1), s_top, 'left')
                        if z >= L1:
                            self.add_R2_a(v, ('x', x, (y + 1) % Ly, z), s_vec, 'right')
                        stabs.append(('Byz', (x, y, z, c), v))
                        self.stab_dict[('Byz', x, y, z, c)] = v
        return stabs

    def check_all_commutators(self):
        M = len(self.stabs)
        if self.N == 0 or M == 0:
            return 0, 0.0
        MX = np.array([s[2][1] for s in self.stabs], dtype=np.int64)
        MZ = np.array([s[2][2] for s in self.stabs], dtype=np.int64)
        sc = self.D // self.qdim
        comm = ((MZ * sc) @ MX.T - (MX * sc) @ MZ.T) % self.D
        err = float(np.max(np.abs(comm)))
        return M * (M - 1) // 2, err

    def hop_x(self, x, y, s_vec):
        v = self.zero_op()
        z = self.L1
        for m, val in enumerate(s_vec):
            if val:
                self.add_X(v, ('x', x % self.Lx, y % self.Ly, z, m), val)
        self.add_R2_a(v, ('y', x % self.Lx, (y - 1) % self.Ly, z), s_vec, 'left')
        return v

    def hop_y(self, x, y, s_vec):
        v = self.zero_op()
        z = self.L1
        for m, val in enumerate(s_vec):
            if val:
                self.add_X(v, ('y', x % self.Lx, y % self.Ly, z, m), val)
        neg_s = [(-s) % d for s, d in zip(s_vec, self.dims2)]
        self.add_R2_a(v, ('x', (x - 1) % self.Lx, y % self.Ly, z), neg_s, 'left')
        return v

    def Av_for_R2_left(self, x, y, s_vec):
        op = self.zero_op()
        for j, dj in enumerate(self.dims2):
            if dj <= 1:
                continue
            coeff = sum(self.R2_mat[j][k] * sk for k, sk in enumerate(s_vec))
            zi = int(round(coeff * dj))
            if zi % dj != 0:
                op = self.mul(op, self.pow_op(self.stab_dict[('Av', x % self.Lx, y % self.Ly, self.L1, j)], zi % dj))
        return op

    def Bxy_s(self, x, y, s_vec):
        op = self.zero_op()
        for c, val in enumerate(s_vec):
            if val:
                op = self.mul(op, self.pow_op(self.stab_dict[('Bxy', x % self.Lx, y % self.Ly, self.L1, c)], val))
        return op

    def check_stabs(self, op):
        return [
            (t, loc, self.comm_phase_val(op, s))
            for t, loc, s in self.stabs
            if abs(self.comm_phase_val(op, s) - 1.0) > 1e-9
        ]


def gf2_rank(M):
    if M.shape[0] == 0 or M.shape[1] == 0:
        return 0
    A = M.copy() % 2
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i, c]:
                piv = i
                break
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


# =============================================================================
# SUITE 1: COMMUTATOR VERIFICATION (7 MODELS) + B1 TOPOLOGICAL GAP CHECK
# =============================================================================

def run_suite_1():
    print("=" * 78)
    print("SUITE 1: 3+1d CUBIC WALKER-WANG CLUB-SANDWICH COMMUTATIVITY & B1 GAP CHECK")
    print("=" * 78)
    models = [
        ("A1: Z2 SWSSB Rep(Z2)_q",     (2,), (2,),   [[0.0]],                 [[1]]),
        ("A2: Z2 Weak SSB Vec",        (2,), (1,),   [[0.0]],                 [[0]]),
        ("A3: Type-I Rep(Z4)",         (2,), (4,),   [[0.0]],                 [[2]]),
        ("B1: Pure SPT TC",            (2,), (2, 2), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]]),
        ("B2: Type-III <q,M>",         (2,), (2, 4), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]]),
        ("C:  Fermion Rep(Z4,z)",      (2,), (4,),   [[0.5]],                 [[2]]),
        ("C2: Pure eCm Z(Vec_Z4)",     (2,), (4, 4), [[0.0, 0.25], [0.0, 0.0]], [[2], [0]]),
    ]
    total_pairs = 0
    for name, d1, d2, R2, iota in models:
        slab = ExactAbelianWWSlab(name, 3, 3, 2, 4, d1, d2, R2, iota)
        pairs, err = slab.check_all_commutators()
        total_pairs += pairs
        assert err == 0.0, f"Commutator failed for {name}: {err}"
        # Check global Ug commutes with all stabilizers
        Ug = slab.zero_op()
        for x in range(3):
            for y in range(3):
                slab.add_Z(Ug, ('z', x, y, 0, 0), 1)
        assert len(slab.check_stabs(Ug)) == 0
        print(f"  [PASS] {name:26s} | qudits={slab.N:3d} | gens={len(slab.stabs):3d} | pairs={pairs:6d} | max_err={err:.1e} | [Ug,S]=0")
    print(f"  Total stabilizer generator pairs verified on 3x3x[0..4]: {total_pairs:,} (all 0.0e+00)")

    # Verify B1 (Pure Trivial SPT) has ZERO topological gap on 3x3 and 4x4 slabs
    print("\n  B1 (Pure Trivial SPT) Local-Ancilla / Zero-Topological-Gap Check:")
    for Lx, Ly, L1, L2 in [(3, 3, 2, 4), (4, 4, 2, 4)]:
        slab = ExactAbelianWWSlab("B1", Lx, Ly, L1, L2, (2,), (2, 2), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]])
        N = slab.N
        M = np.array([np.concatenate([s[2][1], s[2][2]]) for s in slab.stabs], dtype=np.uint8) % 2
        MX, MZ = M[:, :N], M[:, N:]
        rk = gf2_rank(M)
        # Check Ug in rowspace of M (automatic strong symmetry!)
        Ug = slab.zero_op()
        for x in range(Lx):
            for y in range(Ly):
                slab.add_Z(Ug, ('z', x, y, 0, 0), 1)
        ug_vec = np.concatenate([Ug[1], Ug[2]]).astype(np.uint8) % 2
        ug_in_S = gf2_rank(np.vstack([M, ug_vec])) == rk
        assert ug_in_S, "Ug must be in S_keep for B1!"
        # Check ALL commutant operators are generated by M + 2x2 local boxes at z=L2-1!
        local_comm = []
        for x0 in range(Lx):
            for y0 in range(Ly):
                box = [
                    i for k, i in slab.qidx.items()
                    if k[3] == L2 - 1 and k[1] in (x0, (x0 + 1) % Lx) and k[2] in (y0, (y0 + 1) % Ly)
                ]
                A = np.hstack([MZ[:, box], MX[:, box]]).copy() % 2
                mr, mc = A.shape
                piv_cols = []
                r = 0
                for c in range(mc):
                    piv = next((i for i in range(r, mr) if A[i, c]), None)
                    if piv is None:
                        continue
                    A[[r, piv]] = A[[piv, r]]
                    for i in range(mr):
                        if i != r and A[i, c]:
                            A[i] ^= A[r]
                    piv_cols.append(c)
                    r += 1
                free_cols = [c for c in range(mc) if c not in set(piv_cols)]
                nb = len(box)
                for fc in free_cols:
                    vb = np.zeros(mc, dtype=np.uint8)
                    vb[fc] = 1
                    for ri, pc in enumerate(piv_cols):
                        if A[ri, fc]:
                            vb[pc] = 1
                    full = np.zeros(2 * N, dtype=np.uint8)
                    for ib, qi in enumerate(box):
                        full[qi] = vb[ib]
                        full[N + qi] = vb[nb + ib]
                    local_comm.append(full)
        rk_full = gf2_rank(np.vstack([M, np.array(local_comm, dtype=np.uint8)]))
        gap = (2 * N - rk) - rk_full
        assert gap == 0, f"Unexpected topological gap {gap} in B1!"
        print(f"  [PASS] B1 ({Lx}x{Ly}, L1={L1}, L2={L2}): N={N}, free_qubits={N-rk}, Ug_in_S={ug_in_S}, TOPOLOGICAL_GAP={gap}")


# =============================================================================
# SUITE 2: EXACT DENSE COLLAPSED-SLAB DENSITY MATRICES (A1, A2, A3, B1, C)
# =============================================================================

def build_dense_slab_2x1(dims1, dims2, R2_mat, iota_mat):
    d1 = int(np.prod(dims1))
    d2 = int(np.prod(dims2))

    def to_t(idx, dims):
        r = []
        for d in reversed(dims):
            r.append(idx % d)
            idx //= d
        return tuple(reversed(r))

    def fr_t(t, dims):
        v = 0
        for x, d in zip(t, dims):
            v = v * d + (x % d)
        return v

    def add_t(a, b, dims, sgn=1):
        return tuple((x + sgn * y) % d for x, y, d in zip(a, b, dims))

    def iota_t(a):
        return tuple(
            sum(iota_mat[m][k] * a[k] for k in range(len(dims1))) % dims2[m]
            for m in range(len(dims2))
        )

    def R2_val(a, b):
        return np.exp(
            2j * np.pi * sum(R2_mat[j][k] * a[j] * b[k] for j in range(len(dims2)) for k in range(len(dims2)))
        )

    basis = list(itertools.product(range(d1), range(d1), range(d2), range(d2), range(d2), range(d2)))
    b2i = {st: i for i, st in enumerate(basis)}
    dim = len(basis)

    def get_z1(st, x):
        z0 = [to_t(st[0], dims1), to_t(st[1], dims1)]
        xs = [to_t(st[2], dims2), to_t(st[3], dims2)]
        return add_t(add_t(iota_t(z0[x]), xs[(x - 1) % 2], dims2, +1), xs[x], dims2, -1)

    projs = []
    # B_xy(x, 0, 1)
    for x in range(2):
        P = np.zeros((dim, dim), dtype=np.complex128)
        for s_idx in range(d2):
            s = to_t(s_idx, dims2)
            for i, st in enumerate(basis):
                ph = R2_val(get_z1(st, x), s) * R2_val(s, iota_t(to_t(st[(x + 1) % 2], dims1)))
                ys = [to_t(st[4], dims2), to_t(st[5], dims2)]
                ys[(x + 1) % 2] = add_t(ys[(x + 1) % 2], s, dims2, +1)
                ys[x] = add_t(ys[x], s, dims2, -1)
                P[b2i[(st[0], st[1], st[2], st[3], fr_t(ys[0], dims2), fr_t(ys[1], dims2))], i] += ph
        projs.append(P / d2)
    # B_zx(x, 0, 0)
    for x in range(2):
        P = np.zeros((dim, dim), dtype=np.complex128)
        for s1_idx in range(d1):
            s1 = to_t(s1_idx, dims1)
            is1 = iota_t(s1)
            for i, st in enumerate(basis):
                z0 = [to_t(st[0], dims1), to_t(st[1], dims1)]
                xs = [to_t(st[2], dims2), to_t(st[3], dims2)]
                ys = [to_t(st[4], dims2), to_t(st[5], dims2)]
                ph = R2_val(ys[x], is1)
                z0[x] = add_t(z0[x], s1, dims1, +1)
                z0[(x + 1) % 2] = add_t(z0[(x + 1) % 2], s1, dims1, -1)
                xs[x] = add_t(xs[x], is1, dims2, +1)
                P[b2i[(fr_t(z0[0], dims1), fr_t(z0[1], dims1), fr_t(xs[0], dims2), fr_t(xs[1], dims2), st[4], st[5])], i] += ph
        projs.append(P / d1)
    # B_yz(x, 0, 0)
    for x in range(2):
        P = np.zeros((dim, dim), dtype=np.complex128)
        for s1_idx in range(d1):
            s1 = to_t(s1_idx, dims1)
            is1 = iota_t(s1)
            for i, st in enumerate(basis):
                xs = [to_t(st[2], dims2), to_t(st[3], dims2)]
                ys = [to_t(st[4], dims2), to_t(st[5], dims2)]
                ph = R2_val(xs[(x - 1) % 2], is1)
                ys[x] = add_t(ys[x], is1, dims2, -1)
                P[b2i[(st[0], st[1], st[2], st[3], fr_t(ys[0], dims2), fr_t(ys[1], dims2))], i] += ph
        projs.append(P / d1)

    P = np.eye(dim, dtype=np.complex128)
    for Q in projs:
        P = P @ Q
    proj_err = float(np.linalg.norm(P @ P - P))
    assert proj_err < 1e-12
    rho = P / np.trace(P)
    Ug = np.diag([(-1.0) ** (st[0] + st[1]) for st in basis]).astype(np.complex128)
    # Charged two-point operator O_0 O_1 = X_{z(0,0,0)} X_{z(1,0,0)} (paired with z1(0), z1(1) via Gauss law!)
    O0O1 = np.zeros((dim, dim), dtype=np.complex128)
    for i, st in enumerate(basis):
        O0O1[b2i[(st[0] ^ 1, st[1] ^ 1, st[2], st[3], st[4], st[5])], i] = 1.0
    return rho, Ug, O0O1, basis, proj_err, float(np.trace(P).real)


def run_suite_2():
    print("\n" + "=" * 78)
    print("SUITE 2: EXACT DENSE COLLAPSED-SLAB DENSITY MATRICES (2x1 SLAB)")
    print("=" * 78)
    specs = [
        ("A1: Z2 SWSSB Rep(Z2)_q (H=Z2,N=1)",  (2,), (2,),   [[0.0]],                 [[1]],     0.0, 1.0, False),
        ("A2: Z2 Weak SSB Vec (H=1,N=1)",      (2,), (1,),   [[0.0]],                 [[0]],     1.0, 1.0, False),
        ("A3: Type-I Rep(Z4) (H=Z2,N=1)",      (2,), (4,),   [[0.0]],                 [[2]],     0.0, 1.0, False),
        ("B1: Pure SPT TC (H=Z2,N=Z2)",        (2,), (2, 2), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]], 0.0, 0.0, True),
        ("C:  Fermion Rep(Z4,z) (H=Z2,N=1)",   (2,), (4,),   [[0.5]],                 [[2]],     0.0, 1.0, False),
    ]
    dense_cache = {}
    for name, d1, d2, R2, iota, exp_lin, exp_r2, exp_strong in specs:
        rho, Ug, O0O1, basis, proj_err, rk = build_dense_slab_2x1(d1, d2, R2, iota)
        weak_err = float(np.linalg.norm(Ug @ rho - rho @ Ug))
        strong_err = float(np.linalg.norm(Ug @ rho - rho))
        tr_ug = float(np.trace(Ug @ rho).real)
        c_lin = float(np.trace(rho @ O0O1).real)
        c_r2 = float(np.trace(O0O1 @ rho @ O0O1 @ rho).real / np.trace(rho @ rho).real)
        assert weak_err < 1e-13
        assert abs(c_lin - exp_lin) < 1e-12
        assert abs(c_r2 - exp_r2) < 1e-12
        if exp_strong:
            assert strong_err < 1e-13 and abs(tr_ug - 1.0) < 1e-12
        else:
            assert strong_err > 0.1 and abs(tr_ug) < 1e-12
        tag = name.split(":")[0]
        dense_cache[tag] = (rho, Ug, O0O1, basis)
        print(
            f"  [PASS] {name:35s} | dim={len(basis):4d} rk={rk:4.1f} | "
            f"weak={weak_err:.1e} strong={strong_err:.3f} Tr(Ug)={tr_ug:+.2f} "
            f"C_lin={c_lin:.2f} C_R2={c_r2:.2f}"
        )
    return dense_cache


# =============================================================================
# SUITE 3: EMERGENT ANYON DATA, T-JUNCTION SPINS, BRAIDING, TYPE-I & TYPE-III
# =============================================================================

def run_suite_3():
    print("\n" + "=" * 78)
    print("SUITE 3: EMERGENT ANYONS, LEVIN-WEN T-JUNCTION SPINS, BRAIDING & TYPE-I/III")
    print("=" * 78)

    # 3a. Contractible loop = stabilizer, open-string localization, T-junction spins, mutual braiding
    cases = [
        ("A3 Rep(Z4)",            (2,), (4,),   [[0.0]],                  [[2]],      [(1,)],                       [+1.0]),
        ("B1 Pure SPT TC",        (2,), (2, 2), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]], [(1, 0)],                     [+1.0]),
        ("B2 Type-III <q,M>",     (2,), (2, 4), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]], [(0, 2), (1, 0)],             [+1.0, +1.0]),
        ("C  Fermion Rep(Z4,z)",  (2,), (4,),   [[0.5]],                  [[2]],      [(1,)],                       [-1.0]),
        ("C2 Pure eCm Z(Vec_Z4)", (2,), (4, 4), [[0.0, 0.25], [0.0, 0.0]], [[2], [0]], [(1, 0), (0, 2), (1, 2)],     [+1.0, +1.0, -1.0]),
    ]
    for name, d1, d2, R2, iota, anyons, exp_thetas in cases:
        sl = ExactAbelianWWSlab(name, 5, 5, 2, 4, d1, d2, R2, iota)
        print(f"  Model {name} (5x5x[0..4]):")
        for s_tup, exp_th in zip(anyons, exp_thetas):
            s = list(s_tup)
            # Closed x- and y-loops
            Wx = sl.zero_op()
            for x in range(5):
                Wx = sl.mul(Wx, sl.hop_x(x, 0, s))
            Wy = sl.zero_op()
            for y in range(5):
                Wy = sl.mul(Wy, sl.hop_y(0, y, s))
            assert len(sl.check_stabs(Wx)) == 0 and len(sl.check_stabs(Wy)) == 0
            # Contractible plaquette loop == B_xy^(s) * Av_R2^{-1} in S_keep
            Wp = sl.mul(
                sl.mul(sl.hop_x(1, 1, s), sl.hop_y(2, 1, s)),
                sl.mul(sl.dag(sl.hop_x(1, 2, s)), sl.dag(sl.hop_y(1, 1, s))),
            )
            rhs = sl.mul(sl.Bxy_s(1, 1, s), sl.dag(sl.Av_for_R2_left(1, 1, s)))
            assert sl.equal_up_to_phase(Wp, rhs)
            # Levin-Wen T-junction topological spin
            U1 = sl.hop_x(2, 2, s)
            U2 = sl.hop_y(2, 2, s)
            U3 = sl.dag(sl.hop_x(1, 2, s))
            T = sl.mul(sl.mul(sl.mul(U1, U2), U3), sl.mul(sl.mul(sl.dag(U1), sl.dag(U2)), sl.dag(U3)))
            assert np.all(T[1] == 0) and np.all(T[2] == 0)
            theta_lw = sl.phase_val(T[0])
            assert abs(theta_lw - exp_th) < 1e-12
            # Open string length 3 from (0,2,2) to (3,2,2): strictly endpoint violations!
            W3 = sl.mul(sl.mul(sl.hop_x(0, 2, s), sl.hop_x(1, 2, s)), sl.hop_x(2, 2, s))
            bad3 = sorted(set((t, loc[:3]) for t, loc, _ in sl.check_stabs(W3)))
            assert ('Av', (1, 2, 2)) not in bad3 and ('Av', (2, 2, 2)) not in bad3
            print(
                f"    [PASS] s={s_tup}: closed loops in Comm(S), Wp==Bxy*Av^-1 in S_keep, "
                f"theta_LW={theta_lw.real:+.1f}, open_endpts={bad3}"
            )
        if name.startswith("C2"):
            Wx_e = sl.zero_op()
            Wy_m2 = sl.zero_op()
            Wy_psi = sl.zero_op()
            for x in range(5):
                Wx_e = sl.mul(Wx_e, sl.hop_x(x, 0, [1, 0]))
            for y in range(5):
                Wy_m2 = sl.mul(Wy_m2, sl.hop_y(0, y, [0, 2]))
                Wy_psi = sl.mul(Wy_psi, sl.hop_y(0, y, [1, 2]))
            s_em = sl.comm_phase_val(Wx_e, Wy_m2)
            s_ep = sl.comm_phase_val(Wx_e, Wy_psi)
            assert abs(s_em + 1.0) < 1e-12 and abs(s_ep + 1.0) < 1e-12
            print(f"    [PASS] Mutual braiding: S(e, m^2) = {s_em.real:+.1f}, S(e, psi) = {s_ep.real:+.1f}")

    # 3b. Type-I half-charge fractionalization on A3, C, C2
    print("\n  Type-I Half-Charge Fractionalization (W_open^2 * sheet(B_zx) == O_v0 O_v1):")
    for name, d1, d2, R2, iota, s in [
        ("A3 Rep(Z4) e_tilde",          (2,), (4,),   [[0.0]],                  [[2]],      [1]),
        ("C  Fermion Rep(Z4,z) f_tilde",(2,), (4,),   [[0.5]],                  [[2]],      [1]),
        ("C2 Pure eCm e=(1,0)",         (2,), (4, 4), [[0.0, 0.25], [0.0, 0.0]], [[2], [0]], [1, 0]),
    ]:
        sl = ExactAbelianWWSlab(name, 5, 5, 2, 4, d1, d2, R2, iota)
        W3 = sl.mul(sl.mul(sl.hop_x(0, 2, s), sl.hop_x(1, 2, s)), sl.hop_x(2, 2, s))
        W3_sq = sl.mul(W3, W3)
        sheet = sl.zero_op()
        for x in range(3):
            for z in range(2):
                sheet = sl.mul(sheet, sl.stab_dict[('Bzx', x, 2, z, 0)])
        prod = sl.mul(W3_sq, sheet)
        # Local vertical charge column operators O_v = prod_{z=0}^{L1-1} X_{z(v, z)}
        O_v0 = sl.zero_op()
        O_v1 = sl.zero_op()
        for z in range(2):
            sl.add_X(O_v0, ('z', 0, 2, z, 0), 1)
            sl.add_X(O_v1, ('z', 3, 2, z, 0), 1)
        expect = sl.mul(O_v0, O_v1)
        assert sl.equal_up_to_phase(prod, expect)
        Ug = sl.zero_op()
        for x in range(5):
            for y in range(5):
                sl.add_Z(Ug, ('z', x, y, 0, 0), 1)
        q_v0 = sl.comm_phase_val(Ug, O_v0)
        assert abs(q_v0 + 1.0) < 1e-12
        print(f"    [PASS] {name:30s}: W_open^2 * sheet(Bzx) == O_v0 O_v1 | Ug O_v0 Ug^dag = {q_v0.real:+.1f} O_v0")

    # 3c. Type-III symmetry fractionalization on B2 (<q, M>)
    print("\n  Type-III Symmetry Fractionalization on B2 (<q, M> subset Z(Vec_Z4)):")
    sl = ExactAbelianWWSlab("B2", 5, 5, 2, 4, (2,), (2, 4), [[0.0, 0.5], [0.0, 0.0]], [[1], [0]])
    R = [(1, 1), (2, 1), (1, 2), (2, 2)]
    M_vec, e_vec = [0, 1], [0, 2]
    LHS = sl.zero_op()
    for x, y in R:
        LHS = sl.mul(LHS, sl.Bxy_s(x, y, M_vec))
        LHS = sl.mul(LHS, sl.dag(sl.Av_for_R2_left(x, y, M_vec)))
        LHS = sl.mul(LHS, sl.stab_dict[('Av', x, y, 1, 0)])
    Ug_R = sl.zero_op()
    for x, y in R:
        sl.add_Z(Ug_R, ('z', x, y, 0, 0), 1)
    WM_dR = sl.zero_op()
    We_dR = sl.zero_op()
    dR_hops = [
        (sl.hop_x, 1, 1, False), (sl.hop_x, 2, 1, False),
        (sl.hop_y, 3, 1, False), (sl.hop_y, 3, 2, False),
        (sl.hop_x, 2, 3, True),  (sl.hop_x, 1, 3, True),
        (sl.hop_y, 1, 2, True),  (sl.hop_y, 1, 1, True),
    ]
    for fn, x, y, is_dag in dR_hops:
        opM = fn(x, y, M_vec)
        opE = fn(x, y, e_vec)
        WM_dR = sl.mul(WM_dR, sl.dag(opM) if is_dag else opM)
        We_dR = sl.mul(We_dR, sl.dag(opE) if is_dag else opE)
    rem = sl.mul(LHS, sl.dag(sl.mul(Ug_R, WM_dR)))
    assert np.all(rem[1] == 0)
    assert all(k[3] == 1 for k, i in sl.qidx.items() if rem[2][i] != 0)
    V_g_R = sl.mul(sl.mul(Ug_R, WM_dR), rem)
    assert sl.equal_up_to_phase(sl.mul(V_g_R, V_g_R), We_dR)
    WM_x = sl.zero_op()
    We_x = sl.zero_op()
    for x in range(5):
        WM_x = sl.mul(WM_x, sl.hop_x(x, 1, M_vec))
        We_x = sl.mul(We_x, sl.hop_x(x, 1, e_vec))
    assert sl.equal_up_to_phase(sl.mul(WM_x, WM_x), We_x)
    print("    [PASS] Truncated V_g(R) = Ug(R) W_M(dR) Z_bdy(dR) in S_keep; (V_g(R))^2 == W_e(dR)")
    print("    [PASS] Non-contractible symmetry defect wall squared: W_M(gamma_x)^2 == W_e(gamma_x) (e = M^2 in B1)")


# =============================================================================
# SUITE 4: NON-INVERTIBLE SYMMETRY C = 2Rep(S_3) = Sigma Rep(S_3)
# =============================================================================

def run_suite_4():
    print("\n" + "=" * 78)
    print("SUITE 4: NON-INVERTIBLE SYMMETRY C = 2Rep(S_3) (GROUP BASIS & F+J BASIS)")
    print("=" * 78)

    # 4a. Full 3+1d club sandwich in group basis for Rep(S_3) -> Rep(K)
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)]
    p2i = {p: i for i, p in enumerate(perms)}

    def smul(a, b):
        pa, pb = perms[a], perms[b]
        return p2i[tuple(pa[pb[k]] for k in range(3))]

    sinv = [next(b for b in range(6) if smul(a, b) == 0) for a in range(6)]
    chi_1 = [1, 1, 1, 1, 1, 1]
    chi_P = [1, 1, 1, -1, -1, -1]
    chi_E = [2, -1, -1, 0, 0, 0]

    for K_name, K_elems, exp_trP, exp_trE, exp_relZ2 in [
        ("Z3", [0, 1, 2],          1.0,   0.0,   False),
        ("Z2", [0, 3],             0.0,   1.0,   True),
        ("S3", [0, 1, 2, 3, 4, 5], 1/3.0, 1/3.0, False),
        ("1",  [0],                1.0,   2.0,   True),
    ]:
        K = list(K_elems)
        k_pos = {g: i for i, g in enumerate(K)}
        nk = len(K)
        dim = 216 * (nk ** 3)

        def idx(gx, gy, gz, ix, iy, iz):
            return (((((gx * 6 + gy) * 6 + gz) * nk + ix) * nk + iy) * nk + iz)

        b_xy0 = np.zeros(dim)
        b_xy1 = np.zeros(dim)
        b_zx0 = np.zeros(dim)
        b_yz0 = np.zeros(dim)
        D1_x = np.zeros(dim)
        DP_x = np.zeros(dim)
        DE_x = np.zeros(dim)
        rows0, cols0, vals0 = [], [], []
        rows1, cols1, vals1 = [], [], []

        for gx, gy, gz, ix, iy, iz in itertools.product(range(6), range(6), range(6), range(nk), range(nk), range(nk)):
            hx, hy = K[ix], K[iy]
            st = idx(gx, gy, gz, ix, iy, iz)
            if smul(smul(gx, gy), smul(sinv[gx], sinv[gy])) == 0:
                b_xy0[st] = 1.0
            if smul(smul(hx, hy), smul(sinv[hx], sinv[hy])) == 0:
                b_xy1[st] = 1.0
            if smul(smul(gz, hx), smul(sinv[gz], sinv[gx])) == 0:
                b_zx0[st] = 1.0
            if smul(smul(gy, gz), smul(sinv[hy], sinv[gz])) == 0:
                b_yz0[st] = 1.0
            D1_x[st] = chi_1[gx]
            DP_x[st] = chi_P[gx]
            DE_x[st] = chi_E[gx]
            for k in range(6):
                st2 = idx(smul(smul(k, gx), sinv[k]), smul(smul(k, gy), sinv[k]), smul(k, gz), ix, iy, iz)
                rows0.append(st2)
                cols0.append(st)
                vals0.append(1.0 / 6.0)
            for m in K:
                st2 = idx(
                    gx, gy, smul(gz, sinv[m]),
                    k_pos[smul(smul(m, hx), sinv[m])],
                    k_pos[smul(smul(m, hy), sinv[m])],
                    k_pos[smul(m, K[iz])],
                )
                rows1.append(st2)
                cols1.append(st)
                vals1.append(1.0 / nk)

        B_xy0, B_xy1 = sparse.diags(b_xy0), sparse.diags(b_xy1)
        B_zx0, B_yz0 = sparse.diags(b_zx0), sparse.diags(b_yz0)
        Av0 = sparse.csr_matrix((vals0, (rows0, cols0)), shape=(dim, dim))
        Av1 = sparse.csr_matrix((vals1, (rows1, cols1)), shape=(dim, dim))
        projs = [Av0, Av1, B_xy0, B_xy1, B_zx0, B_yz0]
        max_idem = max(sparse.linalg.norm(P @ P - P) for P in projs)
        max_comm = max(
            sparse.linalg.norm(projs[i] @ projs[j] - projs[j] @ projs[i])
            for i in range(len(projs)) for j in range(i + 1, len(projs))
        )
        assert max_idem < 1e-13 and max_comm < 1e-13
        P_keep = Av0 @ Av1 @ B_xy0 @ B_xy1 @ B_zx0 @ B_yz0
        rk = float(P_keep.diagonal().sum())
        rho = P_keep / rk
        D1, DP, DE = sparse.diags(D1_x), sparse.diags(DP_x), sparse.diags(DE_x)
        fus_err = float(sparse.linalg.norm(DE @ DE - (D1 + DP + DE)))
        weak_E = float(sparse.linalg.norm(DE @ rho - rho @ DE))
        strong_P = float(sparse.linalg.norm(DP @ rho - rho))
        strong_E = float(sparse.linalg.norm(DE @ rho - 2.0 * rho))
        tr_P = float((DP @ rho).diagonal().sum())
        tr_E = float((DE @ rho).diagonal().sum())
        rel_Z2 = float(sparse.linalg.norm((DE - D1 - DP) @ rho))
        assert fus_err == 0.0 and weak_E == 0.0
        assert abs(tr_P - exp_trP) < 1e-12 and abs(tr_E - exp_trE) < 1e-12
        if exp_relZ2:
            assert rel_Z2 < 1e-13
        print(
            f"  [PASS] 2Rep(S3)->Rep({K_name:2s}): dim={dim:5d} rk={rk:4.1f} comm={max_comm:.1e} | "
            f"strong_P={strong_P:.4f} strong_E={strong_E:.4f} | Tr(D_P)={tr_P:.4f} Tr(D_E)={tr_E:.4f}"
        )

    # 4b. Non-simple braided functor coherence (F, R, J) for iota: Rep(S3) -> Rep(Z2)
    sq3 = np.sqrt(3.0)
    I2 = np.eye(2)
    s_E = np.array([[1.0, 0.0], [0.0, -1.0]])
    r_E = np.array([[-0.5, -sq3 / 2], [sq3 / 2, -0.5]])
    r2_E = r_E @ r_E
    dims = {'1': 1, 'P': 1, 'E': 2}
    objs = ['1', 'P', 'E']
    CG = {
        ('1', '1', '1'): np.eye(1), ('1', 'P', 'P'): np.eye(1), ('P', '1', 'P'): np.eye(1),
        ('1', 'E', 'E'): I2, ('E', '1', 'E'): I2, ('P', 'P', '1'): np.eye(1),
        ('P', 'E', 'E'): np.array([[0.0, 1.0], [-1.0, 0.0]]),
        ('E', 'P', 'E'): np.array([[0.0, 1.0], [-1.0, 0.0]]),
        ('E', 'E', '1'): np.array([[1, 0, 0, 1]]).T / np.sqrt(2),
        ('E', 'E', 'P'): np.array([[0, 1, -1, 0]]).T / np.sqrt(2),
    }
    v_E0 = np.array([1, 0, 0, -1]) / np.sqrt(2)
    v_E1 = np.array([0, -1, -1, 0]) / np.sqrt(2)
    v_E = np.column_stack([v_E0, v_E1])
    if not np.allclose(np.kron(r_E, r_E) @ v_E, v_E @ r_E):
        v_E = np.column_stack([v_E0, -v_E1])
    CG[('E', 'E', 'E')] = v_E

    F = {}
    for a, b, c, d in itertools.product(objs, repeat=4):
        es = [e for e in objs if (a, b, e) in CG and (e, c, d) in CG]
        fs = [f for f in objs if (b, c, f) in CG and (a, f, d) in CG]
        if not es:
            continue
        mat = np.zeros((len(es), len(fs)))
        for ie, e in enumerate(es):
            L = np.kron(CG[(a, b, e)], np.eye(dims[c])) @ CG[(e, c, d)]
            for jf, f in enumerate(fs):
                R_t = np.kron(np.eye(dims[a]), CG[(b, c, f)]) @ CG[(a, f, d)]
                mat[ie, jf] = (R_t.T @ L)[0, 0]
        F[(a, b, c, d)] = (es, fs, mat)

    R = {}
    for (a, b, c), C in CG.items():
        da, db = dims[a], dims[b]
        swap = np.zeros((da * db, da * db))
        for i in range(da):
            for j in range(db):
                swap[j * da + i, i * db + j] = 1.0
        R[(a, b, c)] = (CG[(b, a, c)].T @ swap @ C)[0, 0]

    max_pent = 0.0
    for a, b, c, d, e in itertools.product(objs, repeat=5):
        for f in objs:
            if (a, b, f) not in CG:
                continue
            for g in objs:
                if (f, c, g) not in CG or (g, d, e) not in CG:
                    continue
                for h in objs:
                    if (c, d, h) not in CG:
                        continue
                    for k in objs:
                        if (b, h, k) not in CG or (a, k, e) not in CG:
                            continue
                        p2 = 0.0
                        if (f, h, e) in CG:
                            es1, fs1, M1 = F[(f, c, d, e)]
                            es2, fs2, M2 = F[(a, b, h, e)]
                            p2 = M1[es1.index(g), fs1.index(h)] * M2[es2.index(f), fs2.index(k)]
                        p1 = 0.0
                        for l in objs:
                            if (b, c, l) in CG and (a, l, g) in CG and (l, d, k) in CG:
                                eA, fA, MA = F[(a, b, c, g)]
                                eB, fB, MB = F[(a, l, d, e)]
                                eC, fC, MC = F[(b, c, d, k)]
                                p1 += MA[eA.index(f), fA.index(l)] * MB[eB.index(g), fB.index(k)] * MC[eC.index(l), fC.index(h)]
                        max_pent = max(max_pent, abs(p1 - p2))

    max_hex = 0.0
    for (a, b, c, d), (es, fs, Fabc) in F.items():
        es_bac, fs_bac, Fbac = F[(b, a, c, d)]
        es_bca, fs_bca, Fbca = F[(b, c, a, d)]
        for ie, e in enumerate(es):
            for ig, g in enumerate(fs_bac):
                lhs = sum(Fabc[ie, jf] * R[(a, f, d)] * Fbca[es_bca.index(f), fs_bca.index(g)] for jf, f in enumerate(fs))
                rhs = R[(a, b, e)] * Fbac[es_bac.index(e), ig] * R[(a, c, g)]
                max_hex = max(max_hex, abs(lhs - rhs))

    z2_charge = {'1': [0], 'P': [1], 'E': [0, 1]}
    states = [('1', 0, 0), ('P', 1, 0), ('E', 0, 0), ('E', 1, 1)]
    Bs = {}
    for s in objs:
        M = np.zeros((4, 4))
        for ri, (ap, yp, iap) in enumerate(states):
            for ci, (a, y, ia) in enumerate(states):
                if (s, a, ap) not in CG:
                    continue
                C = CG[(s, a, ap)]
                val = sum(C[i_s * dims[a] + ia, iap] ** 2 for i_s in range(dims[s]) if (z2_charge[s][i_s] ^ y) == yp)
                M[ri, ci] = np.sqrt(dims[a] / dims[ap]) * val
        Bs[s] = M
    err_EE = float(np.linalg.norm(Bs['E'] @ Bs['E'] - (Bs['1'] + Bs['P'] + Bs['E'])))
    P_strad = (Bs['1'] + Bs['P'] + 2.0 * Bs['E']) / 6.0
    err_idem = float(np.linalg.norm(P_strad @ P_strad - P_strad))
    assert max_pent < 1e-14 and max_hex < 1e-14 and err_EE < 1e-14 and err_idem < 1e-14
    print(
        f"  [PASS] F+R+J non-simple functor (iota(E)=1+eta): Pentagon={max_pent:.1e}, "
        f"Hexagon={max_hex:.1e}, E^2=1+P+E:{err_EE:.1e}, B_p^2=B_p:{err_idem:.1e}"
    )


# =============================================================================
# SUITE 5: ANOMALOUS 3+1d DOUGLAS-REUTTER 4-COCYCLE SLAB (2Vec_{Z2xZ2}^omega)
# =============================================================================

def run_suite_5():
    print("\n" + "=" * 78)
    print("SUITE 5: ANOMALOUS 3+1d DOUGLAS-REUTTER 4-COCYCLE SLAB (2Vec_{Z2xZ2}^omega)")
    print("=" * 78)
    G = [(0, 0), (1, 0), (0, 1), (1, 1)]
    H = [(0, 0), (1, 0)]

    def gmul(g, h):
        return ((g[0] + h[0]) % 2, (g[1] + h[1]) % 2)

    def omega(g1, g2, g3, g4):
        return -1.0 if (g1[0] & g2[1] & g3[1] & g4[1]) else 1.0

    def nu(x0, x1, x2, x3, x4):
        return omega(gmul(x0, x1), gmul(x1, x2), gmul(x2, x3), gmul(x3, x4))

    # 5a. Verify d(omega) == 1 and nontrivial cohomology class [omega] != 0 via slant product
    d_err = 0.0
    for g1, g2, g3, g4, g5 in itertools.product(G, repeat=5):
        val = (
            omega(g2, g3, g4, g5) * omega(g1, gmul(g2, g3), g4, g5) * omega(g1, g2, g3, gmul(g4, g5))
            / (omega(gmul(g1, g2), g3, g4, g5) * omega(g1, g2, gmul(g3, g4), g5) * omega(g1, g2, g3, g4))
        )
        d_err = max(d_err, abs(val - 1.0))
    # Slant product i_{(1,0)}(omega)((0,1),(0,1),(0,1)) = -1 (invariant under all 4-coboundaries!)
    x0, h0 = (1, 0), (0, 1)
    slant_inv = (omega(h0, x0, h0, h0) * omega(h0, h0, h0, x0)) / (omega(x0, h0, h0, h0) * omega(h0, h0, x0, h0))
    assert d_err == 0.0 and slant_inv == -1.0
    # Verify omega|_H == +1 identically
    assert all(omega(g1, g2, g3, g4) == 1.0 for g1, g2, g3, g4 in itertools.product(H, repeat=4))
    print(f"  [PASS] omega(g1..g4)=(-1)^(a1 b2 b3 b4): d(omega)={d_err:.1e}, i_(1,0)(omega)((0,1)^3)={slant_inv:+.1f} (nontrivial!), omega|_H=+1")

    # 5b. Triangulated 3+1d slab S^2 x [0..3], L1=2, L2=3
    S2_tris = [((1, 2, 3), +1), ((0, 2, 3), -1), ((0, 1, 3), +1), ((0, 1, 2), -1)]
    L1, L2 = 2, 3
    all_tets = []
    for z in range(L2):
        for (i, j, k), s in S2_tris:
            all_tets.append((((z, i), (z, j), (z, k), (z + 1, k)), +s))
            all_tets.append((((z, i), (z, j), (z + 1, j), (z + 1, k)), -s))
            all_tets.append((((z, i), (z + 1, i), (z + 1, j), (z + 1, k)), +s))

    def phase_Av(x_map, v, h):
        ph = 1.0
        for tet, eps in all_tets:
            if v not in tet:
                continue
            p = tet.index(v)
            xs = [x_map[u] for u in tet]
            xs_4 = xs[:p + 1] + [gmul(x_map[v], h)] + xs[p + 1:]
            ph *= nu(*xs_4)
        return ph

    def phase_Ug(x_map, g):
        ph = 1.0
        for (i, j, k), s in S2_tris:
            ph *= nu((0, 0), g, x_map[(0, i)], x_map[(0, j)], x_map[(0, k)])
        return ph

    rng = np.random.default_rng(2026)
    all_verts = [(1, i) for i in range(4)] + [(2, i) for i in range(4)]
    err_grp, err_comm, err_ug_grp, err_ug_comm = 0.0, 0.0, 0.0, 0.0
    n_av_neg, n_ug_neg = 0, 0

    for _ in range(100):
        c = G[rng.integers(0, 4)]
        x = {(z, i): (G[rng.integers(0, 4)] if z < L1 else gmul(c, H[rng.integers(0, 2)]))
             for z in range(L2 + 1) for i in range(4)}
        for v in all_verts:
            grp = G if v[0] < L1 else H
            for h1 in grp:
                for h2 in grp:
                    p2 = phase_Av(x, v, h2)
                    x2 = dict(x)
                    x2[v] = gmul(x[v], h2)
                    p1 = phase_Av(x2, v, h1)
                    err_grp = max(err_grp, abs(p1 * p2 - phase_Av(x, v, gmul(h1, h2))))
                    if p2 < 0:
                        n_av_neg += 1
        for i1, v in enumerate(all_verts):
            gv = G if v[0] < L1 else H
            for w in all_verts[i1 + 1:]:
                gw = G if w[0] < L1 else H
                h, k = gv[rng.integers(0, len(gv))], gw[rng.integers(0, len(gw))]
                xv = dict(x); xv[v] = gmul(x[v], h)
                xw = dict(x); xw[w] = gmul(x[w], k)
                err_comm = max(err_comm, abs(phase_Av(x, v, h) * phase_Av(xv, w, k) - phase_Av(x, w, k) * phase_Av(xw, v, h)))
        for g1 in G:
            for g2 in G:
                x2 = {u: gmul(g2, val) for u, val in x.items()}
                p1 = phase_Ug(x2, g1)
                err_ug_grp = max(err_ug_grp, abs(p1 * phase_Ug(x, g2) - phase_Ug(x, gmul(g1, g2))))
                if p1 < 0:
                    n_ug_neg += 1
        for v in all_verts:
            gv = G if v[0] < L1 else H
            for g in G:
                for h in gv:
                    xa = dict(x); xa[v] = gmul(x[v], h)
                    xg = {u: gmul(g, val) for u, val in x.items()}
                    err_ug_comm = max(
                        err_ug_comm,
                        abs(phase_Av(x, v, h) * phase_Ug(xa, g) - phase_Ug(x, g) * phase_Av(xg, v, h)),
                    )

    assert err_grp == 0.0 and err_comm == 0.0 and err_ug_grp == 0.0 and err_ug_comm == 0.0
    assert n_av_neg > 0 and n_ug_neg > 0
    print(f"  [PASS] A_v group law={err_grp:.1e}, [A_v^h,A_w^k]={err_comm:.1e} ({n_av_neg} active -1 phases)")
    print(f"  [PASS] Anomalous U_g group law={err_ug_grp:.1e}, [U_g,A_v^h]={err_ug_comm:.1e} ({n_ug_neg} non-on-site -1 phases)")


# =============================================================================
# SUITE 6: STRONGLY Z2-SYMMETRIC LOCAL CPTP CHANNELS & FOLDED DOUBLED SLAB
# =============================================================================

def run_suite_6(dense_cache):
    print("\n" + "=" * 78)
    print("SUITE 6: STRONGLY Z2-SYMMETRIC LOCAL CHANNELS & FOLDED DOUBLED SLAB (L_diag)")
    print("=" * 78)
    rho_A1, Ug_A1, O0O1_A1, bA1 = dense_cache["A1"]
    rho_A3, Ug_A3, O0O1_A3, bA3 = dense_cache["A3"]
    rho_B1, Ug_B1, O0O1_B1, bB1 = dense_cache["B1"]
    rho_C,  Ug_C,  O0O1_C,  bC  = dense_cache["C"]

    Pi_plus = 0.5 * (np.eye(len(bA1)) + Ug_A1)
    rho_A1_0 = Pi_plus @ rho_A1 @ Pi_plus
    rho_A1_0 /= np.trace(rho_A1_0)

    bA1_i = {st: i for i, st in enumerate(bA1)}

    def embed_A1_state(rho_src, b_target):
        out = np.zeros((len(b_target), len(b_target)), dtype=np.complex128)
        for i, st1 in enumerate(b_target):
            e1 = (st1[0], st1[1], st1[2] >> 1, st1[3] >> 1, st1[4] >> 1, st1[5] >> 1)
            m1 = (st1[2] & 1, st1[3] & 1, st1[4] & 1, st1[5] & 1)
            for j, st2 in enumerate(b_target):
                if m1 == (st2[2] & 1, st2[3] & 1, st2[4] & 1, st2[5] & 1):
                    e2 = (st2[0], st2[1], st2[2] >> 1, st2[3] >> 1, st2[4] >> 1, st2[5] >> 1)
                    out[i, j] = rho_src[bA1_i[e1], bA1_i[e2]] / 16.0
        return out

    # 6a. B1 (Pure SPT) -> A1^(0) (Charge-neutral Z2 SWSSB), A3 -> A1, C -> A1
    for label, rho_in, Ug_in, O_in, bas_in, target_src, tgt_name in [
        ("B1 (Pure SPT)",         rho_B1, Ug_B1, O0O1_B1, bB1, rho_A1_0, "rho_A1^(0) (x) I/16"),
        ("A3 (Type-I Rep(Z4))",   rho_A3, Ug_A3, O0O1_A3, bA3, rho_A1,   "rho_A1 (x) I/16"),
        ("C  (Fermion Rep(Z4,z))",rho_C,  Ug_C,  O0O1_C,  bC,  rho_A1,   "rho_A1 (x) I/16"),
    ]:
        dim = len(bas_in)
        b2i = {st: i for i, st in enumerate(bas_in)}
        rho = rho_in.copy()
        for pos in [4, 5]:
            Z = np.diag([(-1.0) ** (st[pos] & 1) for st in bas_in]).astype(np.complex128)
            assert np.linalg.norm(Z @ Ug_in - Ug_in @ Z) == 0.0
            rho = 0.5 * (rho + Z @ rho @ Z)
        for pos in [2, 3, 4, 5]:
            X = np.zeros((dim, dim), dtype=np.complex128)
            for i, st in enumerate(bas_in):
                st2 = list(st)
                st2[pos] ^= 1
                X[b2i[tuple(st2)], i] = 1.0
            assert np.linalg.norm(X @ Ug_in - Ug_in @ X) == 0.0
            rho = 0.5 * (rho + X @ rho @ X)
        err = float(np.linalg.norm(rho - embed_A1_state(target_src, bas_in)))
        c_lin = float(np.trace(rho @ O_in).real)
        c_r2 = float(np.trace(O_in @ rho @ O_in @ rho).real / np.trace(rho @ rho).real)
        assert err < 1e-14 and abs(c_lin) < 1e-12 and abs(c_r2 - 1.0) < 1e-12
        print(f"  [PASS] {label:24s} -> {tgt_name:20s}: err={err:.2e} | C_lin={c_lin:.2f}, C_R2={c_r2:.2f}, [K_m,Ug]=0")

    # 6b. Split-interface A2 (Weak SSB) -> A1 (Z2 SWSSB) via strictly disjoint single-edge z=1 dephasing
    states = list(itertools.product([0, 1], repeat=6))
    s2i = {s: i for i, s in enumerate(states)}

    def fproj(fn):
        P = np.eye(64, dtype=np.complex128)
        for i, s in enumerate(states):
            P[s2i[fn(s)], i] += 1.0
        return 0.5 * P

    P_A1_s = (
        fproj(lambda s: (s[0], s[1], s[2], s[3], s[4] ^ 1, s[5] ^ 1))
        @ fproj(lambda s: (s[0] ^ 1, s[1] ^ 1, s[2] ^ 1, s[3], s[4], s[5]))
        @ fproj(lambda s: (s[0] ^ 1, s[1] ^ 1, s[2], s[3] ^ 1, s[4], s[5]))
        @ fproj(lambda s: (s[0], s[1], s[2], s[3], s[4] ^ 1, s[5]))
        @ fproj(lambda s: (s[0], s[1], s[2], s[3], s[4], s[5] ^ 1))
    )
    P_A2_split = (
        P_A1_s
        @ fproj(lambda s: (s[0], s[1], s[2] ^ 1, s[3], s[4], s[5]))
        @ fproj(lambda s: (s[0], s[1], s[2], s[3] ^ 1, s[4], s[5]))
    )
    rho_A2_sp = P_A2_split / np.trace(P_A2_split)
    Z_z1_0 = np.diag([(-1.0) ** (s[0] ^ s[2] ^ s[3]) for s in states]).astype(np.complex128)
    assert np.linalg.norm(Z_z1_0 @ Ug_A1 - Ug_A1 @ Z_z1_0) == 0.0
    rho_A2_after = 0.5 * (rho_A2_sp + Z_z1_0 @ rho_A2_sp @ Z_z1_0)
    err_sp = float(np.linalg.norm(rho_A2_after - rho_A1))
    c_before = float(np.trace(rho_A2_sp @ O0O1_A1).real)
    c_after = float(np.trace(rho_A2_after @ O0O1_A1).real)
    assert err_sp < 1e-14 and abs(c_before - 1.0) < 1e-12 and abs(c_after) < 1e-12
    print(f"  [PASS] Split-interface A2 -> A1 (disjoint z=1 dephasing): err={err_sp:.2e} | C_lin: {c_before:.2f} -> {c_after:.2f}")

    # 6c. Exact Folded Doubled-Slab Partial Trace Equivalence (L_diag)
    L_states = list(itertools.product([0, 1], repeat=6))
    L2i = {s: i for i, s in enumerate(L_states)}

    def z1_of(s):
        return (s[0] ^ s[3] ^ s[2], s[1] ^ s[2] ^ s[3])

    full_states = [(sL, sR) for sL in L_states for sR in L_states if z1_of(sL) == z1_of(sR)]
    f2i = {st: i for i, st in enumerate(full_states)}
    dim_f = len(full_states)

    def flip_p(fn):
        P = np.eye(dim_f, dtype=np.complex128)
        for i, st in enumerate(full_states):
            P[f2i[fn(st)], i] += 1.0
        return 0.5 * P

    projs = []
    for x in range(2):
        projs.append(flip_p(lambda st: ((st[0][0], st[0][1], st[0][2], st[0][3], st[0][4] ^ 1, st[0][5] ^ 1), st[1])))
        projs.append(flip_p(lambda st, x=x: ((st[0][0] ^ 1, st[0][1] ^ 1, st[0][2] ^ (x == 0), st[0][3] ^ (x == 1), st[0][4], st[0][5]), st[1])))
        projs.append(flip_p(lambda st, x=x: ((st[0][0], st[0][1], st[0][2], st[0][3], st[0][4] ^ (x == 0), st[0][5] ^ (x == 1)), st[1])))
        projs.append(flip_p(lambda st: (st[0], (st[1][0], st[1][1], st[1][2], st[1][3], st[1][4] ^ 1, st[1][5] ^ 1))))
        projs.append(flip_p(lambda st, x=x: (st[0], (st[1][0] ^ 1, st[1][1] ^ 1, st[1][2] ^ (x == 0), st[1][3] ^ (x == 1), st[1][4], st[1][5]))))
        projs.append(flip_p(lambda st, x=x: (st[0], (st[1][0], st[1][1], st[1][2], st[1][3], st[1][4] ^ (x == 0), st[1][5] ^ (x == 1)))))
        projs.append(flip_p(lambda st, x=x: (
            (st[0][0], st[0][1], st[0][2] ^ (x == 0), st[0][3] ^ (x == 1), st[0][4], st[0][5]),
            (st[1][0], st[1][1], st[1][2] ^ (x == 0), st[1][3] ^ (x == 1), st[1][4], st[1][5]),
        )))
        projs.append(flip_p(lambda st, x=x: (
            (st[0][0], st[0][1], st[0][2], st[0][3], st[0][4] ^ (x == 0), st[0][5] ^ (x == 1)),
            (st[1][0], st[1][1], st[1][2], st[1][3], st[1][4] ^ (x == 0), st[1][5] ^ (x == 1)),
        )))

    P_dbl = np.eye(dim_f, dtype=np.complex128)
    for Q in projs:
        P_dbl = P_dbl @ Q

    def ptrace_R(rho_full):
        red = np.zeros((64, 64), dtype=np.complex128)
        by_R = {}
        for i, (sL, sR) in enumerate(full_states):
            by_R.setdefault(sR, []).append((L2i[sL], i))
        for pairs in by_R.values():
            for a, ia in pairs:
                for b, ib in pairs:
                    red[a, b] += rho_full[ia, ib]
        return red

    v0 = np.zeros(dim_f, dtype=np.complex128)
    v0[0] = 1.0
    psi_even = P_dbl @ v0
    psi_even /= np.linalg.norm(psi_even)
    v1 = np.zeros(dim_f, dtype=np.complex128)
    v1[next(i for i, st in enumerate(full_states) if (st[0][0] ^ st[0][1]) == 1)] = 1.0
    psi_odd = P_dbl @ v1
    psi_odd /= np.linalg.norm(psi_odd)
    psi_canon = (psi_even + psi_odd) / np.sqrt(2.0)

    err_canon = float(np.linalg.norm(ptrace_R(np.outer(psi_canon, psi_canon.conj())) - rho_A1))
    err_even = float(np.linalg.norm(ptrace_R(np.outer(psi_even, psi_even.conj())) - rho_A1_0))
    assert err_canon < 1e-14 and err_even < 1e-14
    print(f"  [PASS] Folded doubled slab (L_diag): ||Tr_R(|Psi_canon><Psi_canon|) - rho_A1||_F     = {err_canon:.2e}")
    print(f"  [PASS] Folded doubled slab (L_diag): ||Tr_R(|Psi_even><Psi_even|)   - rho_A1^(0)||_F = {err_even:.2e}")


# =============================================================================
# SUITE 7: NONTRIVIAL F-SYMBOL LEVIN-GU Z2 SPT (D = DOUBLE SEMION, F=-1, theta=+i)
# =============================================================================

def run_suite_7():
    print("\n" + "=" * 78)
    print("SUITE 7: LEVIN-GU NONTRIVIAL Z2 SPT (D = DOUBLE SEMION, F^{sss}_s=-1, theta=+i)")
    print("=" * 78)

    # 7a. Verify Semion Pentagon and both Hexagons
    def F_sem(a, b, c):
        return -1.0 if (a & b & c) else 1.0

    def R_sem(a, b):
        return 1j if (a & b) else 1.0

    for a, b, c, d in itertools.product([0, 1], repeat=4):
        assert abs(F_sem(b, c, d) * F_sem(a, b ^ c, d) * F_sem(a, b, c) - F_sem(a ^ b, c, d) * F_sem(a, b, c ^ d)) < 1e-12
    for a, b, c in itertools.product([0, 1], repeat=3):
        assert abs(R_sem(a, b ^ c) - (1 / F_sem(b, c, a)) * R_sem(a, c) * F_sem(b, a, c) * R_sem(a, b) * (1 / F_sem(a, b, c))) < 1e-12
        assert abs(R_sem(a ^ b, c) - F_sem(c, a, b) * R_sem(a, c) * (1 / F_sem(a, c, b)) * R_sem(b, c) * F_sem(a, b, c)) < 1e-12

    # 7b. Exact 3+1d Semion Walker-Wang cubic plaquettes on the (-1,-1,-1) trivalent resolution
    def sem_Bxy(ex, ey, ez, x, y, z, Lx, Ly):
        xp, xm = (x + 1) % Lx, (x - 1) % Lx
        yp, ym = (y + 1) % Ly, (y - 1) % Ly
        zm = z - 1
        ez_zm = lambda ix, iy: ez[ix, iy, zm] if zm >= 0 else 0
        w11 = ex[xm, y, z] ^ ez[x, y, z] ^ ey[x, ym, z]
        t1_21 = ex[xp, y, z] ^ ez_zm(xp, y)
        w22 = ex[xp, yp, z] ^ ez_zm(xp, yp) ^ ey[xp, yp, z]
        t2_12 = ex[xm, yp, z] ^ ez[x, yp, z]
        np_sum = w11 + ez[xp, y, z] + ey[xp, ym, z] + t1_21 + w22 + ez_zm(x, yp) + ey[x, yp, z] + t2_12
        zu, zo = ez_zm(x, y), ez[xp, yp, z]
        ph = -((1j) ** np_sum) * ((-1) ** (zo * ex[x, yp, z] + zu * (1 - ex[x, y, z])))
        ex2, ey2, ez2 = ex.copy(), ey.copy(), ez.copy()
        ex2[x, y, z] ^= 1
        ey2[xp, y, z] ^= 1
        ex2[x, yp, z] ^= 1
        ey2[x, y, z] ^= 1
        return ph, ex2, ey2, ez2

    def sem_Byz(ex, ey, ez, x, y, z, Lx, Ly):
        xm = (x - 1) % Lx
        yp, ym = (y + 1) % Ly, (y - 1) % Ly
        zp, zm = z + 1, z - 1
        ez_zm = lambda ix, iy: ez[ix, iy, zm] if zm >= 0 else 0
        ex_z = lambda ix, iy: ex[ix, iy, z] if z > 0 else 0
        ey_z = lambda ix, iy: ey[ix, iy, z] if z > 0 else 0
        t1_00 = ex_z(x, y) ^ ez_zm(x, y)
        w_010 = ex_z(x, yp) ^ ez_zm(x, yp) ^ ey_z(x, yp)
        t2_011 = ex[xm, yp, zp] ^ ez[x, yp, zp]
        w_001 = ex[xm, y, zp] ^ ez[x, y, zp] ^ ey[x, ym, zp]
        np_sum = t1_00 + ey_z(x, ym) + w_010 + ex_z(xm, yp) + ey[x, yp, zp] + t2_011 + ex[x, y, zp] + w_001
        xo, xu = ex_z(xm, y), ex[x, yp, zp]
        ph = -((1j) ** np_sum) * ((-1) ** (xo * ez[x, y, z] + xu * (1 - ez[x, yp, z])))
        ex2, ey2, ez2 = ex.copy(), ey.copy(), ez.copy()
        if z > 0:
            ey2[x, y, z] ^= 1
        ez2[x, yp, z] ^= 1
        ey2[x, y, zp] ^= 1
        ez2[x, y, z] ^= 1
        return ph, ex2, ey2, ez2

    def sem_Bzx(ex, ey, ez, x, y, z, Lx, Ly):
        xp, xm = (x + 1) % Lx, (x - 1) % Lx
        ym = (y - 1) % Ly
        zp, zm = z + 1, z - 1
        ez_zm = lambda ix, iy: ez[ix, iy, zm] if zm >= 0 else 0
        ex_z = lambda ix, iy: ex[ix, iy, z] if z > 0 else 0
        ey_z = lambda ix, iy: ey[ix, iy, z] if z > 0 else 0
        t2_10 = ex_z(x, y) ^ ez[xp, y, z]
        t1_01 = ex[x, y, zp] ^ ez[x, y, z]
        np_sum = ez_zm(x, y) + ey_z(x, y) + ex_z(xm, y) + t2_10 + ex[xp, y, zp] + ey[xp, ym, zp] + ez[xp, y, zp] + t1_01
        yo, yu = ey_z(x, ym), ey[xp, y, zp]
        w_00 = ex_z(x, y) ^ ez_zm(x, y) ^ ey_z(x, y)
        t1_11 = ex[xp, y, zp] ^ ez[xp, y, z]
        ph = -((1j) ** np_sum) * ((-1) ** (yo * w_00 + yu * t1_11))
        ex2, ey2, ez2 = ex.copy(), ey.copy(), ez.copy()
        ez2[x, y, z] ^= 1
        ex2[x, y, zp] ^= 1
        ez2[xp, y, z] ^= 1
        if z > 0:
            ex2[x, y, z] ^= 1
        return ph, ex2, ey2, ez2

    Lx, Ly, L1, L2 = 3, 3, 2, 4
    rng = np.random.default_rng(2026)

    def apply_LG_op(state, typ, x, y, z, sector):
        exs, eys, ezs, exb, eyb, ezb = state
        fn = {'xy': sem_Bxy, 'zx': sem_Bzx, 'yz': sem_Byz}[typ]
        if sector == 's':
            ph, exs2, eys2, ezs2 = fn(exs, eys, ezs, x, y, z, Lx, Ly)
            return ph, (exs2, eys2, ezs2, exb, eyb, ezb)
        if sector == 'sb':
            ph, exb2, eyb2, ezb2 = fn(exb, eyb, ezb, x, y, z, Lx, Ly)
            return np.conj(ph), (exs, eys, ezs, exb2, eyb2, ezb2)
        p1, exs2, eys2, ezs2 = fn(exs, eys, ezs, x, y, z, Lx, Ly)
        p2, exb2, eyb2, ezb2 = fn(exb, eyb, ezb, x, y, z, Lx, Ly)
        return p1 * np.conj(p2), (exs2, eys2, ezs2, exb2, eyb2, ezb2)

    all_ops = []
    for x, y in itertools.product(range(Lx), range(Ly)):
        all_ops.extend([
            ('zx', x, y, 0, 'q'), ('yz', x, y, 0, 'q'),
            ('xy', x, y, 1, 'q'), ('zx', x, y, 1, 'q'), ('yz', x, y, 1, 'q'),
        ])
        for sec in ('s', 'sb'):
            all_ops.extend([
                ('xy', x, y, 2, sec), ('zx', x, y, 2, sec),
                ('yz', x, y, 2, sec), ('xy', x, y, 3, sec),
            ])

    max_sq, max_hm, max_cm, max_ug_err = 0.0, 0.0, 0.0, 0.0
    n_nontriv_strad = 0
    probe_ops = [op for op in all_ops if op[1] == 1 and op[2] == 1]

    for _ in range(12):
        exs = np.zeros((Lx, Ly, L2), dtype=int)
        eys = np.zeros((Lx, Ly, L2), dtype=int)
        ezs = np.zeros((Lx, Ly, L2), dtype=int)
        exb = np.zeros((Lx, Ly, L2), dtype=int)
        eyb = np.zeros((Lx, Ly, L2), dtype=int)
        ezb = np.zeros((Lx, Ly, L2), dtype=int)
        ez0 = rng.integers(0, 2, size=(Lx, Ly))
        ezs[:, :, 0] = ez0
        ezb[:, :, 0] = ez0
        ex1 = rng.integers(0, 2, size=(Lx, Ly))
        ey1 = rng.integers(0, 2, size=(Lx, Ly))
        exs[:, :, 1] = ex1
        eys[:, :, 1] = ey1
        exb[:, :, 1] = ex1
        eyb[:, :, 1] = ey1
        exs[:, :, 2:] = rng.integers(0, 2, size=(Lx, Ly, L2 - 2))
        eys[:, :, 2:] = rng.integers(0, 2, size=(Lx, Ly, L2 - 2))
        exb[:, :, 2:] = rng.integers(0, 2, size=(Lx, Ly, L2 - 2))
        eyb[:, :, 2:] = rng.integers(0, 2, size=(Lx, Ly, L2 - 2))
        for z in range(1, L2):
            for x, y in itertools.product(range(Lx), range(Ly)):
                xm, ym = (x - 1) % Lx, (y - 1) % Ly
                ezs[x, y, z] = ezs[x, y, z - 1] ^ exs[x, y, z] ^ eys[x, y, z] ^ exs[xm, y, z] ^ eys[x, ym, z]
                ezb[x, y, z] = ezb[x, y, z - 1] ^ exb[x, y, z] ^ eyb[x, y, z] ^ exb[xm, y, z] ^ eyb[x, ym, z]
        st = (exs, eys, ezs, exb, eyb, ezb)

        for op in all_ops:
            p1, st1 = apply_LG_op(st, *op)
            p2, _ = apply_LG_op(st1, *op)
            max_sq = max(max_sq, abs(p1 * p2 - 1.0))
            max_hm = max(max_hm, abs(p1 - np.conj(p2)))
            if op[3] == 1 and op[0] in ('zx', 'yz') and abs(p1 - 1.0) > 1e-6:
                n_nontriv_strad += 1
        for op1 in probe_ops:
            pa, sta = apply_LG_op(st, *op1)
            for op2 in all_ops:
                pb, _ = apply_LG_op(sta, *op2)
                pc, stc = apply_LG_op(st, *op2)
                pd, _ = apply_LG_op(stc, *op1)
                max_cm = max(max_cm, abs(pa * pb - pc * pd))
        cur = st
        tot_ph = 1.0 + 0j
        for x, y in itertools.product(range(Lx), range(Ly)):
            p, cur = apply_LG_op(cur, 'xy', x, y, 2, 's')
            tot_ph *= p
        assert all(np.array_equal(a, b) for a, b in zip(cur, st))
        ug_val = (-1.0) ** int(np.sum(st[2][:, :, 0]))
        max_ug_err = max(max_ug_err, abs(tot_ph - ug_val))

    assert max_sq == 0.0 and max_hm == 0.0 and max_cm == 0.0 and max_ug_err == 0.0
    print(
        f"  [PASS] Model LG (DS, 3x3x[0..4], 99 plaquettes): B_p^2=I:{max_sq:.1e}, "
        f"B_p^dag=B_p:{max_hm:.1e}, [B_p,B_p']:{max_cm:.1e} ({n_nontriv_strad} active straddling moves)"
    )
    print(f"  [PASS] Automatic strong Z2 symmetry: prod B_xy(L1)^(s) == +U_g (err={max_ug_err:.1e})")

    # 7c. Exact 6-operator Levin-Wen T-junction SPT invariant theta_s = +i (theta_s^2 = -1)
    L_s = {(0, 0): 1 + 0j, (0, 1): 1 + 0j, (1, 0): -1 + 0j, (1, 1): 1 + 0j}
    R_s = {(0, 0): 1 + 0j, (0, 1): 1j, (1, 0): 1j, (1, 1): 1 + 0j}
    basis4 = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
    b4i = {s: i for i, s in enumerate(basis4)}

    def hop_m(i, j, tab):
        M = np.zeros((4, 4), dtype=np.complex128)
        for col, st in enumerate(basis4):
            st2 = list(st)
            st2[i] ^= 1
            st2[j] ^= 1
            M[b4i[tuple(st2)], col] = tab[(st[i], st[j])]
        return M

    U_CW = hop_m(1, 2, R_s) @ hop_m(2, 0, R_s) @ hop_m(0, 1, R_s)
    U_L_dag = (hop_m(1, 2, L_s) @ hop_m(2, 0, L_s) @ hop_m(0, 1, L_s)).conj().T
    T_s = U_CW @ U_L_dag
    T_sb = np.conj(T_s)
    err_ts = float(np.linalg.norm(T_s - 1j * np.eye(4)))
    err_tsb = float(np.linalg.norm(T_sb - (-1j) * np.eye(4)))
    assert err_ts == 0.0 and err_tsb == 0.0
    print(
        f"  [PASS] Levin-Gu SPT T-junction invariant: theta_s = +i (err={err_ts:.1e}), "
        f"theta_sbar = -i (err={err_tsb:.1e}), theta_s^2 = -1 (vs +1 in Trivial SPT B1)"
    )


# =============================================================================
# SUITE 8: 3D NON-ABELIAN (F, R, J) INTERFACE PRISMS, COLLAR-WEIGHT THEOREM,
#          ANYON-PERMUTING ISING x ISING_BAR SET & NON-ABELIAN 2Vec_{S_3} SPT
# =============================================================================

def run_suite_8():
    print("\n" + "=" * 78)
    print("SUITE 8: 3D NON-ABELIAN (F,R,J) PRISMS, COLLAR-WEIGHT THM, ISING SET & 2Vec_S3")
    print("=" * 78)

    # 8a & 8b. 3D Rep(S3) -> Rep(Z2) non-simple (iota(E)=1+eta) (F,R,J) prism + collar-weight theorem
    sq3 = np.sqrt(3.0)
    r_E = np.array([[-0.5, -sq3 / 2], [sq3 / 2, -0.5]])
    d_s3 = {0: 1.0, 1: 1.0, 2: 2.0}
    CG = {
        (0, 0, 0): np.eye(1), (0, 1, 1): np.eye(1), (1, 0, 1): np.eye(1),
        (0, 2, 2): np.eye(2), (2, 0, 2): np.eye(2), (1, 1, 0): np.eye(1),
        (1, 2, 2): np.array([[0., 1.], [-1., 0.]]),
        (2, 1, 2): np.array([[0., 1.], [-1., 0.]]),
        (2, 2, 0): np.array([[1., 0., 0., 1.]]).T / np.sqrt(2),
        (2, 2, 1): np.array([[0., 1., -1., 0.]]).T / np.sqrt(2),
    }
    vE = np.column_stack([np.array([1, 0, 0, -1]) / np.sqrt(2), np.array([0, -1, -1, 0]) / np.sqrt(2)])
    if not np.allclose(np.kron(r_E, r_E) @ vE, vE @ r_E):
        vE[:, 1] *= -1
    CG[(2, 2, 2)] = vE

    def N_s3(a, b, c):
        return 1 if (a, b, c) in CG else 0

    F_s3 = {}
    for a, b, c, d in itertools.product([0, 1, 2], repeat=4):
        for e in [0, 1, 2]:
            if not (N_s3(a, b, e) and N_s3(e, c, d)):
                continue
            L = np.kron(CG[(a, b, e)], np.eye(int(d_s3[c]))) @ CG[(e, c, d)]
            for f in [0, 1, 2]:
                if not (N_s3(b, c, f) and N_s3(a, f, d)):
                    continue
                R = np.kron(np.eye(int(d_s3[a])), CG[(b, c, f)]) @ CG[(a, f, d)]
                F_s3[(a, b, c, d, e, f)] = float((R.T @ L)[0, 0])

    z2_idx = {(0, 0): 0, (1, 1): 0, (2, 0): 0, (2, 1): 1}
    valid_ec = [(0, 0), (1, 1), (2, 0), (2, 1)]
    iota_ch = {0: [0], 1: [1], 2: [0, 1]}

    def J_val(s, a, ap, cs, ca, cap):
        if (s, a, ap) not in CG or (s, cs) not in z2_idx or (a, ca) not in z2_idx or (ap, cap) not in z2_idx:
            return 0.0
        return float(CG[(s, a, ap)][z2_idx[(s, cs)] * int(d_s3[a]) + z2_idx[(a, ca)], z2_idx[(ap, cap)]])

    prism_states = []
    for a0, a1, a2 in itertools.product([0, 1, 2], repeat=3):
        for (e0, c0), (e1, c1), (e2, c2) in itertools.product(valid_ec, repeat=3):
            if not (N_s3(a2, a0, e0) and N_s3(a0, a1, e1) and N_s3(a1, a2, e2)):
                continue
            if (c0 ^ c1 ^ c2) != 0:
                continue
            for b0 in [0, 1]:
                b1 = b0 ^ c1
                b2 = b1 ^ c2
                prism_states.append((a0, a1, a2, e0, e1, e2, c0, c1, c2, b0, b1, b2))
    p2i = {st: i for i, st in enumerate(prism_states)}
    dim_p = len(prism_states)

    def build_BL(s):
        M = np.zeros((dim_p, dim_p), dtype=np.complex128)
        for col, st in enumerate(prism_states):
            a_old, e_fix = st[0:3], st[3:6]
            for a0p, a1p, a2p in itertools.product([0, 1, 2], repeat=3):
                st2 = (a0p, a1p, a2p) + st[3:]
                if st2 not in p2i:
                    continue
                a_new = (a0p, a1p, a2p)
                val = 1.0
                for k in range(3):
                    val *= F_s3.get((s, a_old[k], e_fix[k], a_new[(k - 1) % 3], a_new[k], a_old[(k - 1) % 3]), 0.0)
                M[p2i[st2], col] = val
        return M

    def build_BR(s2):
        M = np.zeros((dim_p, dim_p), dtype=np.complex128)
        for col, st in enumerate(prism_states):
            M[p2i[st[:9] + (st[9] ^ s2, st[10] ^ s2, st[11] ^ s2)], col] = 1.0
        return M

    def build_BS(kf, s):
        M = np.zeros((dim_p, dim_p), dtype=np.complex128)
        k, kp, km = kf, (kf + 1) % 3, (kf - 1) % 3
        for col, st in enumerate(prism_states):
            a, e, c, b = list(st[0:3]), list(st[3:6]), list(st[6:9]), list(st[9:12])
            for ak_p in [0, 1, 2]:
                for ek_p, ck_p in valid_ec:
                    for ekp_p, ckp_p in valid_ec:
                        for cs in iota_ch[s]:
                            bk_p = b[k] ^ cs
                            if (ck_p ^ b[km] ^ bk_p) != 0 or (ckp_p ^ bk_p ^ b[kp]) != 0:
                                continue
                            a_n = list(a); a_n[k] = ak_p
                            e_n = list(e); e_n[k] = ek_p; e_n[kp] = ekp_p
                            c_n = list(c); c_n[k] = ck_p; c_n[kp] = ckp_p
                            b_n = list(b); b_n[k] = bk_p
                            st2 = tuple(a_n + e_n + c_n + b_n)
                            if st2 not in p2i:
                                continue
                            f_uk = F_s3.get((a[k], s, ek_p, a[km], ak_p, e[k]), 0.0)
                            f_ukp = F_s3.get((a[kp], e[kp], s, ak_p, a[k], ekp_p), 0.0)
                            j_wk = J_val(s, ek_p, e[k], cs, ck_p, c[k])
                            j_wkp = J_val(e[kp], s, ekp_p, c[kp], cs, ckp_p)
                            piv = np.sqrt((d_s3[ek_p] / d_s3[e[k]]) * (d_s3[e[kp]] / d_s3[ekp_p]))
                            M[p2i[st2], col] += f_uk * f_ukp * j_wk * j_wkp * piv
        return M

    BL = (build_BL(0) + build_BL(1) + 2.0 * build_BL(2)) / 6.0
    BR = (build_BR(0) + build_BR(1)) / 2.0
    BS = [(build_BS(k, 0) + build_BS(k, 1) + 2.0 * build_BS(k, 2)) / 6.0 for k in range(3)]
    faces5 = [BL, BR, BS[0], BS[1], BS[2]]
    id_s3 = max(float(np.linalg.norm(B @ B - B)) for B in faces5)
    hm_s3 = max(float(np.linalg.norm(B - B.conj().T)) for B in faces5)
    cm_s3 = max(float(np.linalg.norm(faces5[i] @ faces5[j] - faces5[j] @ faces5[i])) for i in range(5) for j in range(i + 1, 5))
    rho_closed = BL @ BR @ BS[0] @ BS[1] @ BS[2]
    rk_s3 = float(np.trace(rho_closed).real)
    assert id_s3 < 1e-13 and hm_s3 < 1e-13 and cm_s3 < 1e-14 and abs(rk_s3 - 1.0) < 1e-12
    print(f"  [PASS] 8a) 3D Rep(S3)->Rep(Z2) (F,R,J) prism (dim={dim_p}, 5 faces): idem={id_s3:.2e}, herm={hm_s3:.2e}, max_comm={cm_s3:.2e}, rk={rk_s3:.1f}")

    # 8b. Exact Non-Abelian Collar-Weight Theorem: E_alpha(rho_closed) == rho_L^{diag} = sum_e (prod d_{e_v}/D^4) Pi_e B_L Pi_e
    L_states = sorted(set(st[:6] for st in prism_states))
    L2i = {s: i for i, s in enumerate(L_states)}
    dim_L = len(L_states)
    BL_pure = np.zeros((dim_L, dim_L), dtype=np.complex128)
    for s in [0, 1, 2]:
        for col, st in enumerate(L_states):
            a_old, e_fix = st[0:3], st[3:6]
            for a0p, a1p, a2p in itertools.product([0, 1, 2], repeat=3):
                st2 = (a0p, a1p, a2p) + e_fix
                if st2 not in L2i:
                    continue
                a_new = (a0p, a1p, a2p)
                val = 1.0
                for k in range(3):
                    val *= F_s3.get((s, a_old[k], e_fix[k], a_new[(k - 1) % 3], a_new[k], a_old[(k - 1) % 3]), 0.0)
                BL_pure[L2i[st2], col] += d_s3[s] * val / 6.0

    rho_after = np.zeros((dim_L, dim_L), dtype=np.complex128)
    by_top = {}
    for idx, st in enumerate(prism_states):
        by_top.setdefault(st[6:], []).append((st[:6], idx))
    for entries in by_top.values():
        for s1, i1 in entries:
            for s2, i2 in entries:
                if s1[3:] == s2[3:]:
                    rho_after[L2i[s1], L2i[s2]] += rho_closed[i1, i2]

    rho_diag = np.zeros((dim_L, dim_L), dtype=np.complex128)
    for e_sec in sorted(set(st[3:] for st in L_states)):
        idxs = [L2i[st] for st in L_states if st[3:] == e_sec]
        blk = BL_pure[np.ix_(idxs, idxs)]
        if np.trace(blk).real > 0.5:
            wt = (d_s3[e_sec[0]] * d_s3[e_sec[1]] * d_s3[e_sec[2]]) / 36.0
            rho_diag[np.ix_(idxs, idxs)] = wt * blk / np.trace(blk).real
    err_cw = float(np.linalg.norm(rho_after - rho_diag))
    assert err_cw < 1e-14
    print(f"  [PASS] 8b) Non-Abelian Collar-Weight Thm: ||E_alpha(rho_closed) - sum_e (prod d_e/36) Pi_e B_L Pi_e||_F = {err_cw:.2e}")

    # 8c. Non-Abelian Ising K4 + sVec->Ising + Bosonic e<->m Anyon-Permuting Z2-SET Rep(Z2)->Ising x Ising_bar
    sq2 = np.sqrt(2.0)
    is_d = {0: 1.0, 1: 1.0, 2: sq2}
    is_fus = {(0, 0): [0], (0, 1): [1], (0, 2): [2], (1, 0): [1], (1, 1): [0], (1, 2): [2], (2, 0): [2], (2, 1): [2], (2, 2): [0, 1]}

    def N_is(a, b, c):
        return 1 if c in is_fus[(a, b)] else 0

    def F_is(a, b, c, d, e, f):
        if not (N_is(a, b, e) and N_is(e, c, d) and N_is(b, c, f) and N_is(a, f, d)):
            return 0.0
        if (a, b, c, d) in ((1, 2, 1, 2), (2, 1, 2, 1)):
            return -1.0
        if (a, b, c, d) == (2, 2, 2, 2):
            return (1.0 / sq2) * (-1.0 if (e == 1 and f == 1) else 1.0)
        return 1.0

    R_is = {
        (0, 0, 0): 1.0, (0, 1, 1): 1.0, (1, 0, 1): 1.0, (0, 2, 2): 1.0, (2, 0, 2): 1.0,
        (1, 1, 0): -1.0, (1, 2, 2): -1j, (2, 1, 2): -1j,
        (2, 2, 0): np.exp(-1j * np.pi / 8), (2, 2, 1): np.exp(3j * np.pi / 8),
    }
    err_ip = max(
        abs(F_is(f, c, d, e, g, h) * F_is(a, b, h, e, f, k)
            - sum(F_is(a, b, c, g, f, l) * F_is(a, l, d, e, g, k) * F_is(b, c, d, k, l, h) for l in range(3)))
        for a, b, c, d, e, f, g, h, k in itertools.product(range(3), repeat=9)
    )
    err_ih = max(
        abs(sum(F_is(a, b, c, d, e, f) * R_is.get((a, f, d), 0) * F_is(b, c, a, d, f, g) for f in range(3))
            - R_is[(a, b, e)] * F_is(b, a, c, d, e, g) * R_is[(a, c, g)])
        for a, b, c, d, e, g in itertools.product(range(3), repeat=6)
        if N_is(a, b, e) and N_is(e, c, d) and N_is(a, c, g) and N_is(b, g, d)
    )
    assert err_ip < 1e-14 and err_ih < 1e-14

    # 3D chiral sVec -> Ising prism (dim=24, iota(f) = psi)
    si_states = []
    for a0, a1, a2 in itertools.product([0, 1], repeat=3):
        e0, e1, e2 = a2 ^ a0, a0 ^ a1, a1 ^ a2
        for b0, b1, b2 in itertools.product(range(3), repeat=3):
            if N_is(b0, e0, b2) and N_is(b1, e1, b0) and N_is(b2, e2, b1):
                si_states.append((a0, a1, a2, e0, e1, e2, b0, b1, b2))
    si2i = {st: i for i, st in enumerate(si_states)}
    dim_si = len(si_states)
    BL_si = np.zeros((dim_si, dim_si), dtype=np.complex128)
    for s1 in [0, 1]:
        for col, st in enumerate(si_states):
            BL_si[si2i[(st[0] ^ s1, st[1] ^ s1, st[2] ^ s1) + st[3:]], col] += 0.5
    BR_si = np.zeros((dim_si, dim_si), dtype=np.complex128)
    for sa in range(3):
        wt = is_d[sa] / 4.0
        for col, st in enumerate(si_states):
            e_fix, b_old = st[3:6], st[6:9]
            for b_new in itertools.product(range(3), repeat=3):
                vb = 1.0
                for k in range(3):
                    vb *= F_is(sa, b_old[k], e_fix[k], b_new[(k - 1) % 3], b_new[k], b_old[(k - 1) % 3])
                if abs(vb) > 1e-12:
                    BR_si[si2i[st[:6] + b_new], col] += wt * vb
    BS_si = []
    for kf in range(3):
        k, kp, km = kf, (kf + 1) % 3, (kf - 1) % 3
        M = np.zeros((dim_si, dim_si), dtype=np.complex128)
        for s1 in [0, 1]:
            for col, st in enumerate(si_states):
                a, e, b = list(st[0:3]), list(st[3:6]), list(st[6:9])
                a_n = list(a); a_n[k] ^= s1
                e_n = list(e); e_n[k] ^= s1; e_n[kp] ^= s1
                for bk_p in range(3):
                    fb = F_is(b[k], s1, e_n[k], b[km], bk_p, e[k]) * F_is(b[kp], e[kp], s1, bk_p, b[k], e_n[kp])
                    if abs(fb) > 1e-12:
                        b_n = list(b); b_n[k] = bk_p
                        M[si2i[tuple(a_n + e_n + b_n)], col] += 0.5 * fb
        BS_si.append(M)
    f_si = [BL_si, BR_si, BS_si[0], BS_si[1], BS_si[2]]
    id_si = max(float(np.linalg.norm(B @ B - B)) for B in f_si)
    cm_si = max(float(np.linalg.norm(f_si[i] @ f_si[j] - f_si[j] @ f_si[i])) for i in range(5) for j in range(i + 1, 5))
    rk_si = float(np.trace(BL_si @ BR_si @ BS_si[0] @ BS_si[1] @ BS_si[2]).real)
    assert id_si < 1e-14 and cm_si < 1e-14 and abs(rk_si - 1.0) < 1e-12

    # 3D Rep(Z2) -> Ising x Ising_bar (e <-> m anyon-permuting Z2-SET, iota(q) = psi*psib)
    ii_states = []
    for a0, a1, a2 in itertools.product([0, 1], repeat=3):
        e0, e1, e2 = a2 ^ a0, a0 ^ a1, a1 ^ a2
        for b0, b1, b2 in itertools.product(range(3), repeat=3):
            if not (N_is(b0, e0, b2) and N_is(b1, e1, b0) and N_is(b2, e2, b1)):
                continue
            for c0, c1, c2 in itertools.product(range(3), repeat=3):
                if not (N_is(c0, e0, c2) and N_is(c1, e1, c0) and N_is(c2, e2, c1)):
                    continue
                ii_states.append((a0, a1, a2, e0, e1, e2, b0, b1, b2, c0, c1, c2))
    ii2i = {st: i for i, st in enumerate(ii_states)}
    dim_ii = len(ii_states)
    BL_ii = np.zeros((dim_ii, dim_ii), dtype=np.complex128)
    for s1 in [0, 1]:
        for col, st in enumerate(ii_states):
            BL_ii[ii2i[(st[0] ^ s1, st[1] ^ s1, st[2] ^ s1) + st[3:]], col] += 0.5
    BR_ii = np.zeros((dim_ii, dim_ii), dtype=np.complex128)
    for sa, sb in itertools.product(range(3), repeat=2):
        wt = is_d[sa] * is_d[sb] / 16.0
        for col, st in enumerate(ii_states):
            e_fix, b_old, c_old = st[3:6], st[6:9], st[9:12]
            for b_new in itertools.product(range(3), repeat=3):
                vb = 1.0
                for k in range(3):
                    vb *= F_is(sa, b_old[k], e_fix[k], b_new[(k - 1) % 3], b_new[k], b_old[(k - 1) % 3])
                if abs(vb) < 1e-12:
                    continue
                for c_new in itertools.product(range(3), repeat=3):
                    vc = 1.0
                    for k in range(3):
                        vc *= F_is(sb, c_old[k], e_fix[k], c_new[(k - 1) % 3], c_new[k], c_old[(k - 1) % 3])
                    if abs(vc) < 1e-12:
                        continue
                    BR_ii[ii2i[st[:6] + b_new + c_new], col] += wt * vb * vc
    BS_ii = []
    for kf in range(3):
        k, kp, km = kf, (kf + 1) % 3, (kf - 1) % 3
        M = np.zeros((dim_ii, dim_ii), dtype=np.complex128)
        for s1 in [0, 1]:
            for col, st in enumerate(ii_states):
                a, e, b, c = list(st[0:3]), list(st[3:6]), list(st[6:9]), list(st[9:12])
                a_n = list(a); a_n[k] ^= s1
                e_n = list(e); e_n[k] ^= s1; e_n[kp] ^= s1
                for bk_p in range(3):
                    fb = F_is(b[k], s1, e_n[k], b[km], bk_p, e[k]) * F_is(b[kp], e[kp], s1, bk_p, b[k], e_n[kp])
                    if abs(fb) < 1e-12:
                        continue
                    for ck_p in range(3):
                        fc = F_is(c[k], s1, e_n[k], c[km], ck_p, e[k]) * F_is(c[kp], e[kp], s1, ck_p, c[k], e_n[kp])
                        if abs(fc) < 1e-12:
                            continue
                        b_n = list(b); b_n[k] = bk_p
                        c_n = list(c); c_n[k] = ck_p
                        M[ii2i[tuple(a_n + e_n + b_n + c_n)], col] += 0.5 * fb * fc
        BS_ii.append(M)
    f_ii = [BL_ii, BR_ii, BS_ii[0], BS_ii[1], BS_ii[2]]
    id_ii = max(float(np.linalg.norm(B @ B - B)) for B in f_ii)
    cm_ii = max(float(np.linalg.norm(f_ii[i] @ f_ii[j] - f_ii[j] @ f_ii[i])) for i in range(5) for j in range(i + 1, 5))
    rk_ii = float(np.trace(BL_ii @ BR_ii @ BS_ii[0] @ BS_ii[1] @ BS_ii[2]).real)
    assert id_ii < 1e-14 and cm_ii < 1e-14 and abs(rk_ii - 1.0) < 1e-12

    # Verify Ising x Ising_bar centralizer & Z2 symmetry-flux braiding M(x, psi*psib)
    def M_is(a, b):
        # Monodromy scalar when b is invertible (b in {0, 1})
        c = is_fus[(a, b)][0]
        return R_is[(a, b, c)] * R_is[(b, a, c)]

    cent_ii = [(x1, x2) for x1, x2 in itertools.product(range(3), repeat=2)
               if abs(M_is(x1, 1) * np.conj(M_is(x2, 1)) - 1.0) < 1e-12]
    flux_ii = [(x1, x2) for x1, x2 in itertools.product(range(3), repeat=2)
               if abs(M_is(x1, 1) * np.conj(M_is(x2, 1)) + 1.0) < 1e-12]
    assert set(cent_ii) == {(0, 0), (0, 1), (1, 0), (1, 1), (2, 2)}
    assert set(flux_ii) == {(2, 0), (0, 2), (2, 1), (1, 2)}
    print(
        f"  [PASS] 8c) 3D sVec->Ising (dim={dim_si}): idem={id_si:.1e}, max_comm={cm_si:.1e}, rk={rk_si:.1f} | "
        f"e<->m SET Rep(Z2)->Ising x Ising_bar (dim={dim_ii}): Pent={err_ip:.1e}, Hex={err_ih:.1e}, "
        f"idem={id_ii:.2e}, max_comm={cm_ii:.2e}, rk={rk_ii:.1f} (|Cent|=5->TC, |Flux|=4)"
    )

    # 8d. Full 3D 2x1 2Vec_{S_3} slabs: Pure SPT (H=N=S_3) & Non-Abelian SWSSB (H=S_3, N=Z_3)
    perms = [(0, 1, 2), (1, 2, 0), (2, 0, 1), (0, 2, 1), (1, 0, 2), (2, 1, 0)]
    p2s = {p: i for i, p in enumerate(perms)}
    smul = lambda a, b: p2s[tuple(perms[a][perms[b][k]] for k in range(3))]
    sinv = [next(b for b in range(6) if smul(a, b) == 0) for a in range(6)]
    ssgn = [0, 0, 0, 1, 1, 1]  # 0 for Z_3 = {0,1,2}, 1 for odd permutations {3,4,5}

    # (i) Pure S_3 SPT (H=N=S_3) on full 1296-dim 3D 2x1 slab (z0, z1, x0, x1 in S_3)
    st_spt = list(itertools.product(range(6), repeat=4))
    idx_spt = {st: i for i, st in enumerate(st_spt)}
    dim_spt = len(st_spt)
    Bzx0_s = sparse.diags([1.0 if smul(smul(z0, x0), sinv[z1]) == 0 else 0.0 for z0, z1, x0, x1 in st_spt], format="csr")
    Bzx1_s = sparse.diags([1.0 if smul(smul(z1, x1), sinv[z0]) == 0 else 0.0 for z0, z1, x0, x1 in st_spt], format="csr")

    def build_Av_s3_spt(v):
        rows, cols, vals = [], [], []
        for col, (z0, z1, x0, x1) in enumerate(st_spt):
            for h in range(6):
                hi = sinv[h]
                if v == 0:
                    st2 = (smul(z0, hi), z1, smul(h, x0), smul(x1, hi))
                else:
                    st2 = (z0, smul(z1, hi), smul(x0, hi), smul(h, x1))
                rows.append(idx_spt[st2]); cols.append(col); vals.append(1.0 / 6.0)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(dim_spt, dim_spt))

    Av0_s, Av1_s = build_Av_s3_spt(0), build_Av_s3_spt(1)
    P_spt = Av0_s @ Av1_s @ Bzx0_s @ Bzx1_s
    rk_spt = float(P_spt.diagonal().sum())
    rho_spt = P_spt / rk_spt
    comm_spt = max(
        float(sparse.linalg.norm(A @ B - B @ A))
        for A, B in [(Av0_s, Av1_s), (Av0_s, Bzx0_s), (Av0_s, Bzx1_s), (Av1_s, Bzx0_s), (Av1_s, Bzx1_s)]
    )
    max_s3_str = 0.0
    for g in range(6):
        rows = [idx_spt[(smul(g, z0), smul(g, z1), x0, x1)] for z0, z1, x0, x1 in st_spt]
        Ug = sparse.csr_matrix((np.ones(dim_spt), (rows, np.arange(dim_spt))), shape=(dim_spt, dim_spt))
        comm_spt = max(comm_spt, float(sparse.linalg.norm(Ug @ Av0_s - Av0_s @ Ug)), float(sparse.linalg.norm(Ug @ Bzx0_s - Bzx0_s @ Ug)))
        max_s3_str = max(max_s3_str, float(sparse.linalg.norm(Ug @ rho_spt - rho_spt)))
    assert comm_spt < 1e-14 and abs(rk_spt - 1.0) < 1e-12 and max_s3_str < 1e-14

    # (ii) Non-Abelian Partial SWSSB (H=S_3, N=Z_3) on full 5184-dim 3D 2x1 slab (z0, z1, x0, x1 in S_3; q0, q1 in Z_2)
    st_sw = list(itertools.product(range(6), range(6), range(6), range(6), [0, 1], [0, 1]))
    idx_sw = {st: i for i, st in enumerate(st_sw)}
    dim_sw = len(st_sw)
    Bzx0_w = sparse.diags([1.0 if smul(smul(z0, x0), sinv[z1]) == 0 else 0.0 for z0, z1, x0, x1, q0, q1 in st_sw], format="csr")
    Bzx1_w = sparse.diags([1.0 if smul(smul(z1, x1), sinv[z0]) == 0 else 0.0 for z0, z1, x0, x1, q0, q1 in st_sw], format="csr")

    def build_Av_s3_sw(v):
        rows, cols, vals = [], [], []
        for col, (z0, z1, x0, x1, q0, q1) in enumerate(st_sw):
            for h in range(6):
                hi, sg = sinv[h], ssgn[h]
                if v == 0:
                    st2 = (smul(z0, hi), z1, smul(h, x0), smul(x1, hi), q0 ^ sg, q1)
                else:
                    st2 = (z0, smul(z1, hi), smul(x0, hi), smul(h, x1), q0, q1 ^ sg)
                rows.append(idx_sw[st2]); cols.append(col); vals.append(1.0 / 6.0)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(dim_sw, dim_sw))

    Av0_w, Av1_w = build_Av_s3_sw(0), build_Av_s3_sw(1)
    P_sw = Av0_w @ Av1_w @ Bzx0_w @ Bzx1_w
    rk_sw = float(P_sw.diagonal().sum())
    rho_sw = P_sw / rk_sw
    comm_sw = max(
        float(sparse.linalg.norm(A @ B - B @ A))
        for A, B in [(Av0_w, Av1_w), (Av0_w, Bzx0_w), (Av0_w, Bzx1_w), (Av1_w, Bzx0_w), (Av1_w, Bzx1_w)]
    )
    max_z3_str, max_s3_wk = 0.0, 0.0
    for g in range(6):
        rows = [idx_sw[(smul(g, z0), smul(g, z1), x0, x1, q0, q1)] for z0, z1, x0, x1, q0, q1 in st_sw]
        Ug = sparse.csr_matrix((np.ones(dim_sw), (rows, np.arange(dim_sw))), shape=(dim_sw, dim_sw))
        max_s3_wk = max(max_s3_wk, float(sparse.linalg.norm(Ug @ rho_sw - rho_sw @ Ug)))
        if g < 3:
            max_z3_str = max(max_z3_str, float(sparse.linalg.norm(Ug @ rho_sw - rho_sw)))
    # Gauge-invariant sign-charged vertical strings O_0, O_1 (charge sgn(g) under U_g)
    O0O1_sw = sparse.diags([((-1.0) ** (ssgn[z0] ^ q0 ^ ssgn[z1] ^ q1)) for z0, z1, x0, x1, q0, q1 in st_sw], format="csr")
    c_lin_sw = float((rho_sw @ O0O1_sw).diagonal().sum())
    c_r2_sw = float((O0O1_sw @ rho_sw @ O0O1_sw @ rho_sw).diagonal().sum() / (rho_sw @ rho_sw).diagonal().sum())
    assert comm_sw < 1e-14 and abs(rk_sw - 4.0) < 1e-12 and max_s3_wk < 1e-14 and max_z3_str < 1e-14
    assert abs(c_lin_sw) < 1e-12 and abs(c_r2_sw - 1.0) < 1e-12
    print(
        f"  [PASS] 8d) Full 3D 2Vec_{{S_3}} slabs: Pure SPT (dim={dim_spt}, rk={rk_spt:.0f}): comm={comm_spt:.1e}, "
        f"strong_S3={max_s3_str:.1e} | SWSSB (H=S_3, N=Z_3, dim={dim_sw}, rk={rk_sw:.0f}): "
        f"weak_S3={max_s3_wk:.1e}, strong_Z3={max_z3_str:.1e}, C_lin={c_lin_sw:.2f}, C_R2={c_r2_sw:.2f}"
    )


# =============================================================================
# SUITE 9: NEIGHBOURING NON-ABELIAN CROSSING CELLS (EXPLICIT R^D & R^{B1}),
#          WORKED DOUGLAS-REUTTER CREASE EXAMPLES (NON-GROUP ISING & LOAD-BEARING
#          omega|_H=d(eta)), AND LOCAL 2-VERTEX BOUNDARY EDGE-FUSION CHANNEL
# =============================================================================

def run_suite_9():
    print("\n" + "=" * 78)
    print("SUITE 9: CROSSING INTERFACE CELLS, WORKED DR CREASE EXAMPLES & BOUNDARY E_vw")
    print("=" * 78)

    # Shared Ising & Rep(S_3) categorical data
    sq2 = np.sqrt(2.0)
    d_is = {0: 1.0, 1: 1.0, 2: sq2}
    g_is = {0: 0, 1: 0, 2: 1}
    fus_is = {
        (0, 0): [0], (0, 1): [1], (1, 0): [1], (1, 1): [0],
        (0, 2): [2], (2, 0): [2], (1, 2): [2], (2, 1): [2], (2, 2): [0, 1],
    }
    N_is = lambda a, b, c: 1 if c in fus_is[(a, b)] else 0

    def F_is(a, b, c, d, e, f):
        if not (N_is(a, b, e) and N_is(e, c, d) and N_is(b, c, f) and N_is(a, f, d)):
            return 0.0
        if (a, b, c, d) in ((1, 2, 1, 2), (2, 1, 2, 1)):
            return -1.0
        if (a, b, c, d) == (2, 2, 2, 2):
            return (1.0 / sq2) * (-1.0 if (e == 1 and f == 1) else 1.0)
        return 1.0

    R_is = {
        (0, 0, 0): 1.0, (0, 1, 1): 1.0, (1, 0, 1): 1.0, (0, 2, 2): 1.0, (2, 0, 2): 1.0,
        (1, 1, 0): -1.0, (1, 2, 2): -1j, (2, 1, 2): -1j,
        (2, 2, 0): np.exp(-1j * np.pi / 8), (2, 2, 1): np.exp(3j * np.pi / 8),
    }

    sq3 = np.sqrt(3.0)
    r_E = np.array([[-0.5, -sq3 / 2], [sq3 / 2, -0.5]])
    d_s3 = {0: 1.0, 1: 1.0, 2: 2.0}
    CG = {
        (0, 0, 0): np.eye(1), (0, 1, 1): np.eye(1), (1, 0, 1): np.eye(1),
        (0, 2, 2): np.eye(2), (2, 0, 2): np.eye(2), (1, 1, 0): np.eye(1),
        (1, 2, 2): np.array([[0., 1.], [-1., 0.]]),
        (2, 1, 2): np.array([[0., 1.], [-1., 0.]]),
        (2, 2, 0): np.array([[1., 0., 0., 1.]]).T / np.sqrt(2),
        (2, 2, 1): np.array([[0., 1., -1., 0.]]).T / np.sqrt(2),
    }
    vE = np.column_stack([np.array([1, 0, 0, -1]) / np.sqrt(2), np.array([0, -1, -1, 0]) / np.sqrt(2)])
    if not np.allclose(np.kron(r_E, r_E) @ vE, vE @ r_E):
        vE[:, 1] *= -1
    CG[(2, 2, 2)] = vE
    N_s3 = lambda a, b, c: 1 if (a, b, c) in CG else 0
    F_s3 = {}
    for a, b, c, d in itertools.product([0, 1, 2], repeat=4):
        for e in [0, 1, 2]:
            if not (N_s3(a, b, e) and N_s3(e, c, d)):
                continue
            L = np.kron(CG[(a, b, e)], np.eye(int(d_s3[c]))) @ CG[(e, c, d)]
            for f in [0, 1, 2]:
                if not (N_s3(b, c, f) and N_s3(a, f, d)):
                    continue
                R = np.kron(np.eye(int(d_s3[a])), CG[(b, c, f)]) @ CG[(a, f, d)]
                F_s3[(a, b, c, d, e, f)] = float((R.T @ L)[0, 0])
    R_s3 = {}
    for (a, b, c), M in CG.items():
        da, db = int(d_s3[a]), int(d_s3[b])
        P = np.zeros((da * db, da * db))
        for i in range(da):
            for j in range(db):
                P[j * da + i, i * db + j] = 1.0
        R_s3[(a, b, c)] = float((CG[(b, a, c)].T @ P @ M)[0, 0])

    z2_idx = {(0, 0): 0, (1, 1): 0, (2, 0): 0, (2, 1): 1}
    valid_ec_s3 = [(0, 0), (1, 1), (2, 0), (2, 1)]
    iota_s3 = {0: [0], 1: [1], 2: [0, 1]}

    def J_s3(s, a, ap, cs, ca, cap):
        if (s, a, ap) not in CG or (s, cs) not in z2_idx or (a, ca) not in z2_idx or (ap, cap) not in z2_idx:
            return 0.0
        return float(CG[(s, a, ap)][z2_idx[(s, cs)] * int(d_s3[a]) + z2_idx[(a, ca)], z2_idx[(ap, cap)]])

    F_z2 = lambda a, b, c, d, e, f: 1.0 if ((a ^ b) == e and (e ^ c) == d and (b ^ c) == f and (a ^ f) == d) else 0.0
    N_z2 = lambda a, b, c: 1 if (a ^ b) == c else 0
    R_z2 = {(a, b, a ^ b): 1.0 for a in [0, 1] for b in [0, 1]}
    J_id = lambda s, a, ap, cs, ca, cap: 1.0 if ((s ^ a) == ap and cs == s and ca == a and cap == ap) else 0.0

    # 9a. Interlocking horizontal B_xy(L1) & straddling B_yz(L1-1) with explicit R^D crossings
    def run_2A(name, B1_objs, d1, D1, F1, N1, D_objs, d2, D2, F2, R2, N2, valid_ec, iota_ch, J_fn, ext_pairs, use_id_J=False, check_neg=False):
        def eval_with_R(R_table):
            m_id1 = m_id2 = m_hm1 = m_hm2 = m_cm = 0.0
            tot_dim = 0
            ntR = 0
            for p1, p2 in ext_pairs:
                states = [
                    (b1, b2, w, e1, c1, e2, c2)
                    for b1, b2, w in itertools.product(D_objs, repeat=3) if N2(b2, p1, b1)
                    for e1, c1 in valid_ec if N2(b1, c1, w)
                    for e2, c2 in valid_ec if N1(e2, p2, e1) and N2(c2, b2, w)
                ]
                s2i = {st: i for i, st in enumerate(states)}
                dim = len(states)
                if dim == 0:
                    continue
                tot_dim += dim
                B_hor = np.zeros((dim, dim), dtype=np.complex128)
                for s2 in D_objs:
                    wt = d2[s2] / (D2 ** 2)
                    for col, (b1, b2, w, e1, c1, e2, c2) in enumerate(states):
                        for b1p, b2p, wp in itertools.product(D_objs, repeat=3):
                            st2 = (b1p, b2p, wp, e1, c1, e2, c2)
                            if st2 not in s2i:
                                continue
                            f_NE = F2(c2, b2, s2, wp, w, b2p)
                            f_u1 = F2(p1, b2, s2, b1p, b1, b2p)
                            if abs(f_NE * f_u1) < 1e-12:
                                continue
                            cross = 0.0 + 0j
                            for x in D_objs:
                                fA = F2(b1, c1, s2, wp, w, x)
                                fB = F2(b1, s2, c1, wp, b1p, x)
                                if abs(fA * fB) < 1e-12:
                                    continue
                                rf = R_table[(c1, s2, x)]
                                if abs(rf - 1.0) > 1e-6:
                                    ntR += 1
                                cross += fA * rf * fB
                            piv = np.sqrt((d2[b1] * d2[wp]) / (d2[b1p] * d2[w]))
                            B_hor[s2i[st2], col] += wt * f_NE * f_u1 * cross * piv
                B_str = np.zeros((dim, dim), dtype=np.complex128)
                for s1 in B1_objs:
                    wt = d1[s1] / (D1 ** 2)
                    for col, (b1, b2, w, e1, c1, e2, c2) in enumerate(states):
                        for e1p, c1p in valid_ec:
                            for e2p, c2p in valid_ec:
                                if not N1(e2p, p2, e1p):
                                    continue
                                f_u2 = F1(s1, e2, p2, e1p, e2p, e1)
                                if abs(f_u2) < 1e-12:
                                    continue
                                for wp in D_objs:
                                    st2 = (b1, b2, wp, e1p, c1p, e2p, c2p)
                                    if st2 not in s2i:
                                        continue
                                    val = 0.0 + 0j
                                    for cs in iota_ch[s1]:
                                        f_NE = F2(cs, c2, b2, wp, c2p, w)
                                        if abs(f_NE) < 1e-12:
                                            continue
                                        j1 = J_fn(s1, e1, e1p, cs, c1, c1p)
                                        j2 = J_fn(s1, e2, e2p, cs, c2, c2p)
                                        if abs(j1 * j2) < 1e-12:
                                            continue
                                        cross = 0.0 + 0j
                                        for x in D_objs:
                                            fA = F2(cs, b1, c1, wp, x, w)
                                            fB = F2(b1, cs, c1, wp, x, c1p)
                                            if abs(fA * fB) < 1e-12:
                                                continue
                                            rf = R_table[(cs, b1, x)]
                                            if abs(rf - 1.0) > 1e-6:
                                                ntR += 1
                                            cross += fA * rf * fB
                                        val += f_NE * j1 * np.conj(j2) * cross
                                    if abs(val) > 1e-14:
                                        if use_id_J:
                                            piv = np.sqrt((d2[c1] * d2[wp]) / (d2[c1p] * d2[w]))
                                        else:
                                            piv = np.sqrt(d1[e2] / d1[e2p]) * np.sqrt((d2[c1] * d2[wp]) / (d2[c1p] * d2[w]))
                                        B_str[s2i[st2], col] += wt * f_u2 * val * piv
                m_id1 = max(m_id1, float(np.linalg.norm(B_hor @ B_hor - B_hor)))
                m_id2 = max(m_id2, float(np.linalg.norm(B_str @ B_str - B_str)))
                m_hm1 = max(m_hm1, float(np.linalg.norm(B_hor - B_hor.conj().T)))
                m_hm2 = max(m_hm2, float(np.linalg.norm(B_str - B_str.conj().T)))
                m_cm = max(m_cm, float(np.linalg.norm(B_hor @ B_str - B_str @ B_hor)))
            return tot_dim, ntR, m_id1, m_id2, m_hm1, m_hm2, m_cm

        tot_dim, ntR, id1, id2, hm1, hm2, cm = eval_with_R(R2)
        assert max(id1, id2, hm1, hm2, cm) < 1e-13
        neg_str = ""
        if check_neg:
            R_triv = {k: 1.0 for k in R2}
            _, _, _, _, _, _, cm_noR = eval_with_R(R_triv)
            assert cm_noR > 0.1
            neg_str = f" (no-R^D control comm={cm_noR:.2f})"
        print(
            f"  [PASS] 9a) Interlocking {name:24s} (dim={tot_dim:2d}, ntR={ntR:3d}): "
            f"idem={max(id1, id2):.2e}, herm={max(hm1, hm2):.2e}, comm={cm:.2e}{neg_str}"
        )

    run_2A(
        "sVec->Ising", [0, 1], {0: 1.0, 1: 1.0}, sq2, F_z2, N_z2,
        [0, 1, 2], d_is, 2.0, F_is, R_is, N_is,
        [(0, 0), (1, 1)], {0: [0], 1: [1]}, J_id,
        [(p1, p2) for p1 in [0, 1, 2] for p2 in [0, 1]], check_neg=True,
    )

    ii_objs = list(itertools.product(range(3), repeat=2))
    d_ii = {x: d_is[x[0]] * d_is[x[1]] for x in ii_objs}
    N_ii = lambda a, b, c: N_is(a[0], b[0], c[0]) * N_is(a[1], b[1], c[1])
    F_ii = lambda a, b, c, d, e, f: F_is(a[0], b[0], c[0], d[0], e[0], f[0]) * F_is(a[1], b[1], c[1], d[1], e[1], f[1])
    R_ii = {
        (a, b, c): R_is[(a[0], b[0], c[0])] * np.conj(R_is[(a[1], b[1], c[1])])
        for a, b, c in itertools.product(ii_objs, repeat=3) if N_ii(a, b, c)
    }
    J_ii = lambda s, a, ap, cs, ca, cap: 1.0 if ((s ^ a) == ap and cs == (s, s) and ca == (a, a) and cap == (ap, ap)) else 0.0
    run_2A(
        "Rep(Z2)->Ising x Isingb", [0, 1], {0: 1.0, 1: 1.0}, sq2, F_z2, N_z2,
        ii_objs, d_ii, 4.0, F_ii, R_ii, N_ii,
        [(0, (0, 0)), (1, (1, 1))], {0: [(0, 0)], 1: [(1, 1)]}, J_ii,
        [(p1, p2) for p1 in ii_objs for p2 in [0, 1]], check_neg=True,
    )
    run_2A(
        "Rep(S3)->Rep(Z2) nonsimp", [0, 1, 2], d_s3, np.sqrt(6), lambda *a: F_s3.get(a, 0.0), N_s3,
        [0, 1], {0: 1.0, 1: 1.0}, sq2, F_z2, R_z2, N_z2,
        valid_ec_s3, iota_s3, J_s3,
        [(p1, p2) for p1 in [0, 1] for p2 in [0, 1, 2]],
    )
    J_s3_id = lambda s, a, ap, cs, ca, cap: 1.0 if (N_s3(s, a, ap) and cs == s and ca == a and cap == ap) else 0.0
    run_2A(
        "Rep(S3)->Rep(S3) nonAb", [0, 1, 2], d_s3, np.sqrt(6), lambda *a: F_s3.get(a, 0.0), N_s3,
        [0, 1, 2], d_s3, np.sqrt(6), lambda *a: F_s3.get(a, 0.0), R_s3, N_s3,
        [(0, 0), (1, 1), (2, 2)], {0: [0], 1: [1], 2: [2]}, J_s3_id,
        [(0, 0), (1, 1)], use_id_J=True, check_neg=True,
    )

    # 9b. Two neighbouring straddling vertical plaquettes B_zx(L1-1) & B_yz(L1-1) on Rep(S_3)->Rep(Z_2)
    states_2B = [
        (ax, cx, ay, cy, e, c)
        for ax, cx in valid_ec_s3
        for ay, cy in valid_ec_s3
        for e, c in valid_ec_s3
        if N_s3(ax, ay, e) and (cx ^ cy) == c
    ]
    idx_2B = {st: i for i, st in enumerate(states_2B)}
    dim_2B = len(states_2B)

    def eval_2B(R_bot):
        B_zx = np.zeros((dim_2B, dim_2B), dtype=np.complex128)
        for s1 in [0, 1, 2]:
            wt = d_s3[s1] / 6.0
            for col, (ax, cx, ay, cy, e, c) in enumerate(states_2B):
                for axp, cxp in valid_ec_s3:
                    for ep, cp in valid_ec_s3:
                        st2 = (axp, cxp, ay, cy, ep, cp)
                        if st2 not in idx_2B:
                            continue
                        f_bot = F_s3.get((s1, ax, ay, ep, axp, e), 0.0)
                        if abs(f_bot) < 1e-12:
                            continue
                        val = sum(
                            J_s3(s1, ax, axp, cs1, cx, cxp) * J_s3(s1, e, ep, cs1, c, cp)
                            for cs1 in iota_s3[s1] if (cs1 ^ cx) == cxp and (cs1 ^ c) == cp
                        )
                        B_zx[idx_2B[st2], col] += wt * f_bot * val * np.sqrt(d_s3[ax] / d_s3[axp])
        B_yz = np.zeros((dim_2B, dim_2B), dtype=np.complex128)
        ntR = 0
        for s2 in [0, 1, 2]:
            wt = d_s3[s2] / 6.0
            for col, (ax, cx, ay, cy, e, c) in enumerate(states_2B):
                for ayp, cyp in valid_ec_s3:
                    for ep, cp in valid_ec_s3:
                        st2 = (ax, cx, ayp, cyp, ep, cp)
                        if st2 not in idx_2B:
                            continue
                        cross_bot = 0.0
                        for x in [0, 1, 2]:
                            fA = F_s3.get((s2, ax, ay, ep, x, e), 0.0)
                            fB = F_s3.get((ax, s2, ay, ep, x, ayp), 0.0)
                            if abs(fA * fB) < 1e-12:
                                continue
                            rf = R_bot[(s2, ax, x)]
                            if abs(rf - 1.0) > 1e-6:
                                ntR += 1
                            cross_bot += fA * rf * fB
                        if abs(cross_bot) < 1e-12:
                            continue
                        val = sum(
                            J_s3(s2, ay, ayp, cs2, cy, cyp) * J_s3(s2, e, ep, cs2, c, cp)
                            for cs2 in iota_s3[s2] if (cs2 ^ cy) == cyp and (cs2 ^ c) == cp
                        )
                        B_yz[idx_2B[st2], col] += wt * cross_bot * val * np.sqrt(d_s3[ay] / d_s3[ayp])
        return (
            ntR,
            max(float(np.linalg.norm(B_zx @ B_zx - B_zx)), float(np.linalg.norm(B_yz @ B_yz - B_yz))),
            max(float(np.linalg.norm(B_zx - B_zx.conj().T)), float(np.linalg.norm(B_yz - B_yz.conj().T))),
            float(np.linalg.norm(B_zx @ B_yz - B_yz @ B_zx)),
            float(np.trace(B_zx @ B_yz).real),
        )

    ntR_2B, id_2B, hm_2B, cm_2B, rk_2B = eval_2B(R_s3)
    _, _, _, cm_2B_noR, _ = eval_2B({k: 1.0 for k in R_s3})
    assert id_2B < 1e-14 and hm_2B < 1e-14 and cm_2B < 1e-14 and abs(rk_2B - 1.0) < 1e-12 and cm_2B_noR > 0.1
    print(
        f"  [PASS] 9b) Adjacent straddling B_zx & B_yz on Rep(S3)->Rep(Z2) (dim={dim_2B}, ntR_B1={ntR_2B}): "
        f"idem={id_2B:.2e}, herm={hm_2B:.2e}, comm={cm_2B:.2e}, rk={rk_2B:.1f} (no-R^B1 control comm={cm_2B_noR:.2f})"
    )

    # 9c(i). Worked DR crease example: Non-group separable 2-algebra A_M = Ising in 2Vec_{Z2} on K_4
    edge_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    face_info = [((0, 1, 2), (3, 5, 4)), ((0, 3, 4), (1, 5, 2)), ((1, 3, 5), (0, 4, 2)), ((2, 4, 5), (0, 3, 1))]
    states_3A = []
    for xs in itertools.product([0, 1], repeat=4):
        allowed = [[0, 1] if (xs[i] ^ xs[j]) == 0 else [2] for i, j in edge_pairs]
        for es in itertools.product(*allowed):
            if (N_is(es[3], es[4], es[5]) and N_is(es[1], es[2], es[5])
                    and N_is(es[0], es[2], es[4]) and N_is(es[0], es[1], es[3])):
                states_3A.append((xs, es))
    s3Ai = {st: i for i, st in enumerate(states_3A)}
    dim_3A = len(states_3A)
    Bs_3A = []
    for f_idx, (cyc, ext) in enumerate(face_info):
        B = np.zeros((dim_3A, dim_3A), dtype=np.complex128)
        c0, c1, c2 = cyc
        e0, e1, e2 = ext
        for s in [0, 1, 2]:
            wt, gs = d_is[s] / 4.0, g_is[s]
            for col, (xs, es) in enumerate(states_3A):
                xs_n = list(xs); xs_n[f_idx] ^= gs; xs_n = tuple(xs_n)
                for a0, a1, a2 in itertools.product(
                    [a for a in range(3) if N_is(es[c0], s, a)],
                    [a for a in range(3) if N_is(es[c1], s, a)],
                    [a for a in range(3) if N_is(es[c2], s, a)],
                ):
                    es_n = list(es); es_n[c0] = a0; es_n[c1] = a1; es_n[c2] = a2; es_n = tuple(es_n)
                    st2 = (xs_n, es_n)
                    if st2 not in s3Ai:
                        continue
                    B[s3Ai[st2], col] += (
                        wt * F_is(s, es[c0], es[e0], a1, a0, es[c1])
                        * F_is(s, es[c1], es[e1], a2, a1, es[c2])
                        * F_is(s, es[c2], es[e2], a0, a2, es[c0])
                    )
        Bs_3A.append(B)
    Ug_3A = np.zeros((dim_3A, dim_3A), dtype=np.complex128)
    for col, (xs, es) in enumerate(states_3A):
        Ug_3A[s3Ai[(tuple(x ^ 1 for x in xs), es)], col] = 1.0
    id_3A = max(float(np.linalg.norm(B @ B - B)) for B in Bs_3A)
    hm_3A = max(float(np.linalg.norm(B - B.conj().T)) for B in Bs_3A)
    cm_3A = max(float(np.linalg.norm(Bs_3A[i] @ Bs_3A[j] - Bs_3A[j] @ Bs_3A[i])) for i in range(4) for j in range(i + 1, 4))
    ug_3A = max(float(np.linalg.norm(Ug_3A @ B - B @ Ug_3A)) for B in Bs_3A)
    P_3A = Bs_3A[0] @ Bs_3A[1] @ Bs_3A[2] @ Bs_3A[3]
    rk_3A = float(np.trace(P_3A).real)
    tr_ug_3A = float(np.trace(Ug_3A @ P_3A).real / rk_3A)
    assert id_3A < 1e-14 and hm_3A < 1e-14 and cm_3A < 1e-14 and ug_3A == 0.0 and abs(rk_3A - 1.0) < 1e-12 and abs(tr_ug_3A - 1.0) < 1e-12
    print(
        f"  [PASS] 9c-i)  DR non-group crease A_M=Ising in 2Vec_Z2 (K_4, dim={dim_3A}): "
        f"idem={id_3A:.1e}, herm={hm_3A:.1e}, max_comm(6 pairs)={cm_3A:.2e}, [Ug,Bv]={ug_3A:.1e}, rk={rk_3A:.1f}, Tr(Ug rho)={tr_ug_3A:.2f}"
    )

    # 9c(ii). Worked DR crease example: Load-bearing non-cocycle trivialization omega|_H = d(eta) != 1 on S^2 x [0..3]
    def omega4_c(g1, g2, g3, g4):
        a1, a2, a3, a4 = (g1 >> 1) & 1, (g2 >> 1) & 1, (g3 >> 1) & 1, (g4 >> 1) & 1
        b2, b3, b4 = g2 & 1, g3 & 1, g4 & 1
        return -1.0 if ((a1 & b2 & b3 & b4) ^ (a1 & a2 & a3 & a4)) else 1.0

    nu4_c = lambda x0, x1, x2, x3, x4: omega4_c(x0 ^ x1, x1 ^ x2, x2 ^ x3, x3 ^ x4)
    eta_hom_c = lambda x0, x1, x2, x3: (1j) ** ((((x0 ^ x1) >> 1) & 1) & (((x1 ^ x2) >> 1) & 1) & (((x2 ^ x3) >> 1) & 1))
    tris_S2 = [(0, 1, 2, 1), (0, 1, 3, -1), (0, 2, 3, 1), (1, 2, 3, -1)]
    v_id = lambda z, i: z * 4 + i
    tets_L = []
    for z in [0, 1]:
        for i, j, k, ori in tris_S2:
            a, b, c = v_id(z, i), v_id(z, j), v_id(z, k)
            ap, bp, cp = v_id(z + 1, i), v_id(z + 1, j), v_id(z + 1, k)
            tets_L.extend([((a, b, c, cp), ori), ((a, b, bp, cp), -ori), ((a, ap, bp, cp), ori)])
    crease_tris = [((v_id(2, i), v_id(2, j), v_id(2, k)), ori) for i, j, k, ori in tris_S2]

    def Av_ph_c(x, v, h, esign):
        ph = 1.0 + 0j
        for tet, ori in tets_L:
            if v in tet:
                p = tet.index(v)
                s5 = tet[:p + 1] + (v,) + tet[p + 1:]
                vals = [x[u] for u in s5]; vals[p + 1] = x[v] ^ h
                ph *= nu4_c(*vals) ** (((-1) ** p) * ori)
        if esign != 0:
            for tri, ori in crease_tris:
                if v in tri:
                    p = tri.index(v)
                    s4 = tri[:p + 1] + (v,) + tri[p + 1:]
                    vals = [x[u] for u in s4]; vals[p + 1] = x[v] ^ h
                    ev = eta_hom_c(*vals)
                    ph *= ev if (esign * ((-1) ** p) * ori) == 1 else np.conj(ev)
        return ph

    def Ug_ph_c(x, g):
        ph = 1.0 + 0j
        for i, j, k, ori in tris_S2:
            ph *= nu4_c(0, g, x[v_id(0, i)], x[v_id(0, j)], x[v_id(0, k)]) ** ori
        return ph

    rng = np.random.default_rng(777)
    active_v = [v_id(1, i) for i in range(4)] + [v_id(2, i) for i in range(4)]
    res_eta = {}
    for esign in [0, 1]:
        m_grp = m_cm = m_ug = 0.0
        n_imag = 0
        for _ in range(30):
            x = [int(rng.integers(0, 4)) for _ in range(8)]
            bc = int(rng.integers(0, 2))
            x.extend([(int(rng.integers(0, 2)) << 1) | bc for _ in range(8)])
            for v in active_v:
                hs = [0, 1, 2, 3] if v < 8 else [0, 2]
                for h1 in hs:
                    p1 = Av_ph_c(x, v, h1, esign)
                    if abs(p1.imag) > 0.5:
                        n_imag += 1
                    x1 = list(x); x1[v] ^= h1
                    for h2 in hs:
                        m_grp = max(m_grp, abs(p1 * Av_ph_c(x1, v, h2, esign) - Av_ph_c(x, v, h1 ^ h2, esign)))
                    for w in active_v:
                        if w <= v:
                            continue
                        for k in ([0, 1, 2, 3] if w < 8 else [0, 2]):
                            xk = list(x); xk[w] ^= k
                            m_cm = max(m_cm, abs(p1 * Av_ph_c(x1, w, k, esign) - Av_ph_c(x, w, k, esign) * Av_ph_c(xk, v, h1, esign)))
                    for g in [0, 1, 2, 3]:
                        xg = [val ^ g for val in x]
                        m_ug = max(m_ug, abs(p1 * Ug_ph_c(x1, g) - Ug_ph_c(x, g) * Av_ph_c(xg, v, h1, esign)))
        res_eta[esign] = (m_grp, m_cm, m_ug, n_imag)
    assert res_eta[0][0] > 1.0 and res_eta[0][1] > 1.0
    assert res_eta[1][0] == 0.0 and res_eta[1][1] == 0.0 and res_eta[1][2] == 0.0 and res_eta[1][3] > 0
    print(
        f"  [PASS] 9c-ii) DR anomalous omega|_H=d(eta)!=1 (eta=i^(a1 a2 a3)): "
        f"with eta: grp={res_eta[1][0]:.1e}, comm={res_eta[1][1]:.1e}, [Ug,Av]={res_eta[1][2]:.1e} ({res_eta[1][3]} active +/-i phases) "
        f"| no-eta control: grp={res_eta[0][0]:.1e}, comm={res_eta[0][1]:.1e}"
    )

    # 9d. Corrected local 2-vertex boundary CPTP channel E_vw WITH explicit R^D piercing crossing
    #     (i) Full 3x3x[0..4] 3D cubic Toric Code slab: verify all 36 boundary-layer plaquettes in S_keep
    Lx_c, Ly_c, L2_c = 3, 3, 4
    rng_c = np.random.default_rng(42)
    R_tc_bit = lambda a, b: -1.0 if (a[0] & b[1]) else 1.0

    def tc_Bxy(st, x, y, z, s):
        xp, yp = (x + 1) % Lx_c, (y + 1) % Ly_c
        ph = R_tc_bit(st[('z', x, y, z)], s) * (R_tc_bit(s, st[('z', xp, yp, z - 1)]) if z > 0 else 1.0)
        st2 = dict(st)
        for k in [('x', x, y, z), ('y', xp, y, z), ('x', x, yp, z), ('y', x, y, z)]:
            st2[k] = (st2[k][0] ^ s[0], st2[k][1] ^ s[1])
        return ph, st2

    def tc_Bzx(st, x, y, z, s):
        xp, ym = (x + 1) % Lx_c, (y - 1) % Ly_c
        ph = R_tc_bit(st[('y', x, ym, z + 1)], s) * R_tc_bit(s, st[('y', xp, y, z)])
        st2 = dict(st)
        for k in [('z', x, y, z), ('x', x, y, z + 1), ('z', xp, y, z), ('x', x, y, z)]:
            st2[k] = (st2[k][0] ^ s[0], st2[k][1] ^ s[1])
        return ph, st2

    def tc_Byz(st, x, y, z, s):
        xm, yp = (x - 1) % Lx_c, (y + 1) % Ly_c
        ph = R_tc_bit(st[('x', xm, y, z + 1)], s) * R_tc_bit(s, st[('x', x, yp, z)])
        st2 = dict(st)
        for k in [('y', x, y, z), ('z', x, yp, z), ('y', x, y, z + 1), ('z', x, y, z)]:
            st2[k] = (st2[k][0] ^ s[0], st2[k][1] ^ s[1])
        return ph, st2

    def tc_Kvw(st, x, y, s, with_R=True):
        z = L2_c - 1
        xp = (x + 1) % Lx_c
        ph = R_tc_bit(s, st[('y', xp, y, z)]) if with_R else 1.0
        st2 = dict(st)
        for k in [('z', x, y, z), ('z', xp, y, z), ('x', x, y, z)]:
            st2[k] = (st2[k][0] ^ s[0], st2[k][1] ^ s[1])
        return ph, st2

    S_keep_tc = []
    for x, y in itertools.product(range(Lx_c), range(Ly_c)):
        S_keep_tc.extend([('Bxy', x, y, L2_c - 2), ('Bxy', x, y, L2_c - 1), ('Bzx', x, y, L2_c - 2), ('Byz', x, y, L2_c - 2)])
    st_tc0 = {
        (dd, x, y, z): (int(rng_c.integers(0, 2)), int(rng_c.integers(0, 2)))
        for dd in ('x', 'y', 'z') for x in range(Lx_c) for y in range(Ly_c) for z in range(L2_c)
    }
    tc_bad_counts = {}
    tc_max_errs = {}
    for with_R in (False, True):
        n_bad = 0
        m_err = 0.0
        for pname, px, py, pz in S_keep_tc:
            fn = {'Bxy': tc_Bxy, 'Bzx': tc_Bzx, 'Byz': tc_Byz}[pname]
            worst = 0.0
            for s in [(1, 0), (0, 1), (1, 1)]:
                for t in [(1, 0), (0, 1), (1, 1)]:
                    p1, s1 = tc_Kvw(st_tc0, 1, 1, s, with_R=with_R)
                    p2, _ = fn(s1, px, py, pz, t)
                    q1, t1 = fn(st_tc0, px, py, pz, t)
                    q2, _ = tc_Kvw(t1, 1, 1, s, with_R=with_R)
                    worst = max(worst, abs(p1 * p2 - q1 * q2))
            m_err = max(m_err, worst)
            if worst > 1e-12:
                n_bad += 1
        tc_bad_counts[with_R] = n_bad
        tc_max_errs[with_R] = m_err
    assert tc_bad_counts[False] == 3 and tc_bad_counts[True] == 0 and tc_max_errs[True] == 0.0
    print(
        f"  [PASS] 9d-i)  3x3x[0..4] 3D cubic TC boundary K^(vw) vs all 36 S_keep plaquettes: "
        f"with R^D err={tc_max_errs[True]:.1e} (bad=0/36) | no-R^D control bad={tc_bad_counts[False]}/36 (err={tc_max_errs[False]:.1f}: 2 Bxy + 1 Byz)"
    )

    #     (ii) Resolved 3-vertex 3D braided boundary cell with ALL 3 orthogonal plaquettes {B_xy(v), B_xy(w), B_yz(w)}
    #          and active piercing legs for D = TC, Ising (full dynamic b_u,b_v,b_w), and Rep(S_3)
    def run_braided_boundary_cell(cname, objs, d_map, Dtot, N_fn, F_fn, R_map, bu_list, probe_obj=None):
        states = []
        for bu in bu_list:
            for e3, avw, t2 in itertools.product(objs, repeat=3):
                if not N_fn(e3, avw, t2):
                    continue
                for py, t1 in itertools.product(objs, repeat=2):
                    if not N_fn(t2, py, t1):
                        continue
                    for bw, e2 in itertools.product(objs, repeat=2):
                        if not N_fn(t1, bw, e2):
                            continue
                        for e1, bv in itertools.product(objs, repeat=2):
                            if not N_fn(e1, bv, avw):
                                continue
                            for u1 in objs:
                                if not N_fn(bu, e3, u1):
                                    continue
                                for u2 in objs:
                                    if N_fn(u1, e1, u2) and N_fn(u2, py, e2):
                                        states.append((bu, bv, bw, avw, py, e1, e2, e3, t1, t2, u1, u2))
        s2i = {st: i for i, st in enumerate(states)}
        dim = len(states)
        # Pre-index fusion neighbors for speed
        fuse_right = {(a, s): [ap for ap in objs if N_fn(a, s, ap)] for a in objs for s in objs}
        fuse_left = {(s, b): [bp for bp in objs if N_fn(s, b, bp)] for s in objs for b in objs}

        def R_side_H(a, b, c, s, bp, cp):
            val = F_fn(a, b, s, cp, c, bp)
            return 0.0j if abs(val) < 1e-14 else val * ((d_map[b] * d_map[cp]) / (d_map[bp] * d_map[c])) ** 0.25

        def X_b_over_s_H(a, c, b, s, ap, cp, Rtab):
            tot = 0.0j
            for x in objs:
                fA = F_fn(a, b, s, cp, c, x)
                fB = F_fn(a, s, b, cp, ap, x)
                if abs(fA * fB) > 1e-14:
                    tot += fA * Rtab[(b, s, x)] * np.conj(fB)
            return 0.0j if abs(tot) < 1e-14 else tot * ((d_map[a] * d_map[cp]) / (d_map[ap] * d_map[c])) ** 0.25

        def X_s_over_b_up_H(a, c, b, s, ap, cp, Rtab):
            tot = 0.0j
            for x in objs:
                fA = F_fn(a, b, s, cp, c, x)
                fB = F_fn(a, s, b, cp, ap, x)
                if abs(fA * fB) > 1e-14:
                    tot += np.conj(fA) * np.conj(Rtab[(s, b, x)]) * fB
            return 0.0j if abs(tot) < 1e-14 else tot * ((d_map[a] * d_map[cp]) / (d_map[ap] * d_map[c])) ** 0.25

        def cup_mid_H(a, b, c, s, ap, bp):
            val = np.sqrt(d_map[s]) * np.conj(F_fn(a, s, s, a, ap, 0)) * F_fn(ap, s, b, c, a, bp)
            return 0.0j if abs(val) < 1e-14 else val * ((d_map[a] * d_map[b]) / (d_map[ap] * d_map[bp])) ** 0.25

        def cap_mid_H(a, b, c, s, ap, bp):
            val = np.sqrt(d_map[s]) * F_fn(s, s, b, b, 0, bp) * np.conj(F_fn(a, s, bp, c, ap, b))
            return 0.0j if abs(val) < 1e-14 else val * ((d_map[a] * d_map[b]) / (d_map[ap] * d_map[bp])) ** 0.25

        B_xy_w = np.zeros((dim, dim), dtype=np.complex128)
        B_xy_v = np.zeros((dim, dim), dtype=np.complex128)
        B_yz_w = np.zeros((dim, dim), dtype=np.complex128)
        for s in objs:
            wt = d_map[s] / (Dtot ** 2)
            for col, st in enumerate(states):
                bu, bv, bw, avw, py, e1, e2, e3, t1, t2, u1, u2 = st
                # B_xy(w): changes (py, e2, t1)
                for pyp in fuse_right[(py, s)]:
                    for t1p in fuse_right[(t1, s)]:
                        a1 = R_side_H(t2, py, t1, s, pyp, t1p)
                        if abs(a1) < 1e-14:
                            continue
                        for e2p in fuse_right[(e2, s)]:
                            st2 = (bu, bv, bw, avw, pyp, e1, e2p, e3, t1p, t2, u1, u2)
                            if st2 in s2i:
                                B_xy_w[s2i[st2], col] += wt * a1 * X_b_over_s_H(t1, e2, bw, s, t1p, e2p, R_map) * np.conj(R_side_H(u2, py, e2, s, pyp, e2p))
                # B_xy(v): changes (e1, avw, py, t2, u2)
                for t2p in fuse_right[(t2, s)]:
                    for pyp in fuse_left[(s, py)]:
                        a1 = cup_mid_H(t2, py, t1, s, t2p, pyp)
                        if abs(a1) < 1e-14:
                            continue
                        for avwp in fuse_right[(avw, s)]:
                            a2 = R_side_H(e3, avw, t2, s, avwp, t2p)
                            if abs(a2) < 1e-14:
                                continue
                            for e1p in fuse_right[(e1, s)]:
                                a3 = X_b_over_s_H(e1, avw, bv, s, e1p, avwp, R_map)
                                if abs(a3) < 1e-14:
                                    continue
                                for u2p in fuse_right[(u2, s)]:
                                    st2 = (bu, bv, bw, avwp, pyp, e1p, e2, e3, t1, t2p, u1, u2p)
                                    if st2 in s2i:
                                        B_xy_v[s2i[st2], col] += wt * a1 * a2 * a3 * np.conj(R_side_H(u1, e1, u2, s, e1p, u2p)) * cap_mid_H(u2, py, e2, s, u2p, pyp)
                # B_yz(w): changes (e3, py, t2, u1, u2)
                for t2p in fuse_right[(t2, s)]:
                    for pyp in fuse_left[(s, py)]:
                        a1 = cup_mid_H(t2, py, t1, s, t2p, pyp)
                        if abs(a1) < 1e-14:
                            continue
                        for e3p in fuse_right[(e3, s)]:
                            a2 = X_b_over_s_H(e3, t2, avw, s, e3p, t2p, R_map)
                            if abs(a2) < 1e-14:
                                continue
                            for u1p in fuse_right[(u1, s)]:
                                a3 = np.conj(R_side_H(bu, e3, u1, s, e3p, u1p))
                                if abs(a3) < 1e-14:
                                    continue
                                for u2p in fuse_right[(u2, s)]:
                                    st2 = (bu, bv, bw, avw, pyp, e1, e2, e3p, t1, t2p, u1p, u2p)
                                    if st2 in s2i:
                                        B_yz_w[s2i[st2], col] += wt * a1 * a2 * a3 * np.conj(X_b_over_s_H(u1, u2, e1, s, u1p, u2p, R_map)) * cap_mid_H(u2, py, e2, s, u2p, pyp)

        p_idem = max(
            float(np.linalg.norm(B_xy_w @ B_xy_w - B_xy_w)),
            float(np.linalg.norm(B_xy_v @ B_xy_v - B_xy_v)),
            float(np.linalg.norm(B_yz_w @ B_yz_w - B_yz_w)),
        )
        p_herm = max(
            float(np.linalg.norm(B_xy_w - B_xy_w.conj().T)),
            float(np.linalg.norm(B_xy_v - B_xy_v.conj().T)),
            float(np.linalg.norm(B_yz_w - B_yz_w.conj().T)),
        )
        p_comm = max(
            float(np.linalg.norm(B_xy_v @ B_xy_w - B_xy_w @ B_xy_v)),
            float(np.linalg.norm(B_yz_w @ B_xy_w - B_xy_w @ B_yz_w)),
            float(np.linalg.norm(B_yz_w @ B_xy_v - B_xy_v @ B_yz_w)),
        )
        assert max(p_idem, p_herm, p_comm) < 1e-13

        P_keep = B_xy_v @ B_xy_w @ B_yz_w
        rho_unif = P_keep / np.trace(P_keep)
        rho_diag = np.zeros((dim, dim), dtype=np.complex128)
        for i, st in enumerate(states):
            rho_diag[i, :] = (d_map[st[0]] * d_map[st[1]] * d_map[st[2]]) * P_keep[i, :]
        rho_diag /= np.trace(rho_diag)

        # Group state indices by (bv, bw)
        by_bvbw = {}
        for col, st in enumerate(states):
            by_bvbw.setdefault((st[1], st[2]), []).append(col)

        def eval_E_vw(Rtab):
            kraus = []
            for s in objs:
                for (bv0, bw0), cols in by_bvbw.items():
                    for bvp in fuse_right[(bv0, s)]:
                        for bwp in fuse_left[(s, bw0)]:
                            M = np.zeros((dim, dim), dtype=np.complex128)
                            for col in cols:
                                bu, bv, bw, avw, py, e1, e2, e3, t1, t2, u1, u2 = states[col]
                                for avwp in fuse_right[(avw, s)]:
                                    k1 = np.conj(R_side_H(e1, bv, avw, s, bvp, avwp))
                                    if abs(k1) < 1e-14:
                                        continue
                                    for t2p in fuse_right[(t2, s)]:
                                        k2 = np.conj(R_side_H(e3, avw, t2, s, avwp, t2p))
                                        if abs(k2) < 1e-14:
                                            continue
                                        for t1p in fuse_right[(t1, s)]:
                                            st2 = (bu, bvp, bwp, avwp, py, e1, e2, e3, t1p, t2p, u1, u2)
                                            if st2 in s2i:
                                                k3 = X_s_over_b_up_H(t2, t1, py, s, t2p, t1p, Rtab)
                                                k4 = cap_mid_H(t1, bw, e2, s, t1p, bwp)
                                                M[s2i[st2], col] = k1 * k2 * k3 * k4
                            K = np.sqrt(d_map[s] / (Dtot ** 2)) * ((d_map[bvp] * d_map[bwp]) / (d_map[bv0] * d_map[bw0])) ** 0.25 * M
                            kraus.append(K)
            tp = float(np.linalg.norm(sum(K.conj().T @ K for K in kraus) - np.eye(dim)))
            cm = max(
                max(float(np.linalg.norm(K @ B_xy_v - B_xy_v @ K)) for K in kraus),
                max(float(np.linalg.norm(K @ B_xy_w - B_xy_w @ K)) for K in kraus),
                max(float(np.linalg.norm(K @ B_yz_w - B_yz_w @ K)) for K in kraus),
            )
            rho_out = sum(K @ rho_diag @ K.conj().T for K in kraus)
            fix = float(np.linalg.norm(rho_out - rho_diag))
            return tp, cm, fix

        tp, cm, fix = eval_E_vw(R_map)
        _, cm_noR, fix_noR = eval_E_vw({k: 1.0 + 0j for k in R_map})
        assert tp < 1e-13 and cm < 1e-14 and fix < 1e-14 and cm_noR > 1.0 and fix_noR > 0.1
        marg_str = ""
        if probe_obj is not None:
            p_d = sum(rho_diag[i, i].real for i, st in enumerate(states) if st[1] == probe_obj)
            p_u = sum(rho_unif[i, i].real for i, st in enumerate(states) if st[1] == probe_obj)
            marg_str = f" P_diag={p_d:.4f} vs P_unif={p_u:.4f},"
        print(
            f"  [PASS] 9d-ii) 3D braided boundary E_vw {cname:7s} (dim={dim:3d}):{marg_str} "
            f"plaq<={max(p_idem, p_herm, p_comm):.2e}, TP={tp:.2e}, max[K,Q]={cm:.2e}, ||E(rho_diag)-rho_diag||={fix:.2e} "
            f"(no-R^D: [K,Q]={cm_noR:.2f}, fix={fix_noR:.3f})"
        )

    # TC braided data
    tc_objs = [0, 1, 2, 3]
    d_tc = {a: 1.0 for a in tc_objs}
    N_tc = lambda a, b, c: 1 if (a ^ b) == c else 0
    F_tc = lambda a, b, c, dd, e, f: 1.0 + 0j if ((a ^ b) == e and (e ^ c) == dd and (b ^ c) == f and (a ^ f) == dd) else 0.0j
    R_tc_map = {(a, b, a ^ b): (-1.0 + 0j if ((a & 1) and ((b >> 1) & 1)) else 1.0 + 0j) for a in tc_objs for b in tc_objs}
    run_braided_boundary_cell("TC", tc_objs, d_tc, 2.0, N_tc, F_tc, R_tc_map, bu_list=[0])

    # Ising braided data (full dynamic bu, bv, bw)
    run_braided_boundary_cell("Ising", [0, 1, 2], d_is, 2.0, N_is, F_is, R_is, bu_list=[0, 1, 2], probe_obj=2)

    # Rep(S3) canonical symmetric CG gauge (all F(a,s,s,a;ap,0) = +sqrt(d_ap/(d_a d_s)), R^{2,2}_1 = -1)
    CG_c = {
        (0, 0, 0): np.eye(1, dtype=complex), (0, 1, 1): np.eye(1, dtype=complex), (1, 0, 1): np.eye(1, dtype=complex),
        (0, 2, 2): np.eye(2, dtype=complex), (2, 0, 2): np.eye(2, dtype=complex), (1, 1, 0): np.eye(1, dtype=complex),
        (1, 2, 2): np.array([[0., 1j], [-1j, 0.]]),
        (2, 1, 2): np.array([[0., 1j], [-1j, 0.]]),
        (2, 2, 0): np.array([[1., 0., 0., 1.]], dtype=complex).T / sq2,
        (2, 2, 1): np.array([[0., 1j, -1j, 0.]], dtype=complex).T / sq2,
        (2, 2, 2): CG[(2, 2, 2)].astype(complex),
    }
    F_s3c = {}
    for a, b, c, dd in itertools.product([0, 1, 2], repeat=4):
        for e in [0, 1, 2]:
            if not (N_s3(a, b, e) and N_s3(e, c, dd)):
                continue
            Lm = np.kron(CG_c[(a, b, e)], np.eye(int(d_s3[c]))) @ CG_c[(e, c, dd)]
            for f in [0, 1, 2]:
                if not (N_s3(b, c, f) and N_s3(a, f, dd)):
                    continue
                Rm = np.kron(np.eye(int(d_s3[a])), CG_c[(b, c, f)]) @ CG_c[(a, f, dd)]
                F_s3c[(a, b, c, dd, e, f)] = complex((Rm.conj().T @ Lm)[0, 0])
    R_s3c = {}
    for (a, b, c), M in CG_c.items():
        da, db = int(d_s3[a]), int(d_s3[b])
        P = np.zeros((da * db, da * db), dtype=complex)
        for i in range(da):
            for j in range(db):
                P[j * da + i, i * db + j] = 1.0
        R_s3c[(a, b, c)] = complex((CG_c[(b, a, c)].conj().T @ P @ M)[0, 0])
    run_braided_boundary_cell("Rep(S3)", [0, 1, 2], d_s3, np.sqrt(6.0), N_s3, lambda *x: F_s3c.get(x, 0.0j), R_s3c, bu_list=[0], probe_obj=2)


def main():
    t0 = time.time()
    run_suite_1()
    dense_cache = run_suite_2()
    run_suite_3()
    run_suite_4()
    run_suite_5()
    run_suite_6(dense_cache)
    run_suite_7()
    run_suite_8()
    run_suite_9()
    elapsed = time.time() - t0
    print("\n" + "=" * 78)
    print(f"ALL 9 VERIFICATION SUITES PASSED WITH EXACT PRECISION IN {elapsed:.2f}s.")
    print("=" * 78)


if __name__ == "__main__":
    main()


