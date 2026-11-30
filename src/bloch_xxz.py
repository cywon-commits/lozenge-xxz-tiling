"""[A5] Thermodynamic-limit (Bloch) linear spin-wave energy of a periodic lozenge tiling for the XXZ model, S = 1/2,
on the two collinear branches (field along the easy direction):
  'par'  (Neel || z, Delta >= 1): omega^2 = eig[(Delta D - A)(Delta D + A)],  e = -3 Delta/2 + <sum omega>_k / (4 N_cell)
  'perp' (Neel perp z, Delta <= 1): omega^2 = eig[(D - A)(D + Delta A)],      e = -3/2      + <sum omega>_k / (4 N_cell)
A = A(k) is the Bloch adjacency of the supercell.  On a bipartite graph X + cA = P (X - cA) P with P the sublattice signs, so
omega = sqrt(eig(M1^{1/2} P M2 P M1^{1/2})), M1 = Delta D - A (par) or D - A (perp), M2 = M1 (par) or D - Delta A (perp).
Delta = 1 reproduces energy() of paper I (code/bloch_lswt.py, L(k)^{1/2} P L(k)^{1/2})."""
import os, sys, numpy as np
REPO = os.environ.get('LOZENGE_REPO', os.path.expanduser('~/cywon-commits/lozenge-quantum-tiling'))
sys.path.insert(0, REPO + '/code')
from periodic import Cell
from bloch_lswt import cell_bonds, signs_cell


def prepare(cell, tiling):
    C = Cell(*cell); B = cell_bonds(C, [tuple(x) for x in tiling]); N = C.N
    P = signs_cell(N, B)
    if P is None: return None
    z = np.zeros(N)
    for a, b, _, _ in B: z[a] += 1; z[b] += 1
    a_ = np.array([x[0] for x in B]); b_ = np.array([x[1] for x in B]); k1 = np.array([x[2] for x in B]); k2 = np.array([x[3] for x in B])
    return dict(N=N, P=P.astype(float), z=z, a=a_, b=b_, k1=k1, k2=k2, nb=len(B), m=abs(P.sum()) / 2 / N)


def _Ak(g, th1, th2):
    N = g['N']; A = np.zeros((N, N), complex); ph = np.exp(1j * (th1 * g['k1'] + th2 * g['k2']))
    np.add.at(A, (g['a'], g['b']), ph); np.add.at(A, (g['b'], g['a']), np.conj(ph))
    return A


def energies(g, Deltas, nk=24, shift=True):
    """dict Delta -> energy per site; branch chosen by Delta (par for Delta > 1, perp for Delta < 1, both equal at 1)"""
    N = g['N']; D = np.diag(g['z']); P = g['P']; tot = {d: 0.0 for d in Deltas}
    s = 0.5 if shift else 0.0
    for t1 in range(nk):
        for t2 in range(nk):
            A = _Ak(g, 2 * np.pi * (t1 + s) / nk, 2 * np.pi * (t2 + s) / nk)
            for d in Deltas:
                M1 = (d * D - A) if d >= 1 else (D - A); M2 = M1 if d >= 1 else (D - d * A)
                w, V = np.linalg.eigh(M1); R = (V * np.sqrt(np.clip(w, 0, None))) @ V.conj().T
                lam = np.linalg.eigvalsh(R @ (P[:, None] * M2 * P[None, :]) @ R)
                tot[d] += np.sqrt(np.clip(lam, 0, None)).sum()
    return {d: (-1.5 * d if d >= 1 else -1.5) + tot[d] / (nk * nk) / (4 * N) for d in Deltas}
