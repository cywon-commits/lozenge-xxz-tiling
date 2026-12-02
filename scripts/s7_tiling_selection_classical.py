# Usage (repository root, LOZENGE_REPO set): python scripts/s7_tiling_selection_classical.py -> data/stage7/classical_selection.json
"""Which lozenge tiling does a *classical* further-range Ising interaction select?
A lozenge tiling is a ground state of the nearest-neighbour triangular Ising antiferromagnet (kept bond = antialigned pair, sublattice sign = spin),
equivalently a triangular lattice gas with one or two particles on every triangle (filling nu = (1 - m_I)/2, m_I = Ising magnetisation per site;
dice = up-up-down, m_I = 1/3; the '3/5' crystal has m_I = 1/5, nu = 2/5 or 3/5).  Within this manifold we add
   E = (1/2N) sum_{i, r != NN} v(r) s_i s_{i+r}  - H m_I
and take the lower hull in (m_I, E) over all periodic tilings of paper I.  Cases: second/third-neighbour couplings (J2, J3) on a circle,
and long-range antiferromagnetic tails v = 1/r^3 (dipolar) and exp(-r/lam)/r (screened Coulomb).  (Lattice-gas V n n = (V/4) s s + field + const.)"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bloch_xxz as BX
from periodic import Cell
from s7_ising_limit import items
from s4_a5_hull import lower_hull, label

RC = 14.0
VEC = [(a, b) for a in range(-16, 17) for b in range(-16, 17) if (a, b) != (0, 0) and a * a + a * b + b * b <= RC * RC]
R2 = np.array([a * a + a * b + b * b for a, b in VEC], float)          # |a a1 + b a2|^2, a1.a2 = 1/2
_maps = {}


def corr(cell, P):
    key = tuple(cell)
    if key not in _maps:
        C = Cell(*cell); _maps[key] = np.array([[C.idx(i + a, j + b) for (i, j) in map(C.site, range(C.N))] for a, b in VEC])
    return (P[None, :] * P[_maps[key]]).mean(1)


if __name__ == '__main__':
    M, CR, H = [], [], []
    for uid, src, r in items():
        g = BX.prepare(r['cell'], r['tiling'])
        if g is None: continue
        P = g['P'] if g['P'].sum() >= 0 else -g['P']
        M.append(P.sum() / g['N']); CR.append(corr(r['cell'], P)); H.append(r['hist'])
    M = np.array(M); CR = np.array(CR); print(len(M), 'structures,', len(VEC), 'vectors')
    is35 = np.array([abs(m - 0.2) < 1e-9 and set(h) == {'3', '4', '5'} and h['3'] == h['5'] == 2 * h['4'] for m, h in zip(M, H)])
    print('3/5-type structures (m_I = 1/5, z = 3:4:5 = 2:1:2):', is35.sum())

    def hull(v, name):
        E = 0.5 * CR @ v; idx = lower_hull(M, E)
        v_ = [dict(M_over_Mdice=float(3 * M[i]), m_I=float(M[i]), nu=float((1 - M[i]) / 2), hist=H[i], is35=bool(is35[i])) for i in idx]
        dep = None
        j = [k for k, i in enumerate(idx) if is35[i]]
        if j and 0 < j[0] < len(idx) - 1:
            a, b, c = idx[j[0] - 1], idx[j[0]], idx[j[0] + 1]; dep = float(E[a] + (E[c] - E[a]) * (M[b] - M[a]) / (M[c] - M[a]) - E[b])
        print(f'{name:28s} hull m_I: ' + ' '.join(f"{x['m_I']:.3f}{'*' if x['is35'] else ''}" for x in v_) + (f'   depth(3/5) = {dep:.4f}' if dep else ''))
        return dict(vertices=v_, depth35=dep)

    out = {}
    w2 = (np.abs(R2 - 3) < 1e-9).astype(float); w3 = (np.abs(R2 - 4) < 1e-9).astype(float)
    for th in sorted(set(range(0, 360, 15)) | set(range(0, 61, 5)) | {1, 2, 3, 27, 33, 36, 39, 42}):
        t = np.radians(th); out[f'J2J3_{th}'] = hull(np.cos(t) * w2 + np.sin(t) * w3, f'J2,J3 = cos,sin({th:3d} deg)')
    far = R2 > 1 + 1e-9
    out['dipolar'] = hull(np.where(far, R2 ** -1.5, 0), 'AF 1/r^3 (r > 1)')
    for lam in (2, 4, 8):
        out[f'yukawa_{lam}'] = hull(np.where(far, np.exp(-np.sqrt(R2) / lam) / np.sqrt(R2), 0), f'AF exp(-r/{lam})/r')
    out['coulomb_cut'] = hull(np.where(far, R2 ** -0.5, 0), f'AF 1/r, r <= {RC:g}')
    json.dump(out, open('data/stage7/classical_selection.json', 'w'), indent=1)
