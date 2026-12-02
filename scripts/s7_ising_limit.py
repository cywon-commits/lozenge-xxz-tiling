# Usage (repository root, LOZENGE_REPO set): python scripts/s7_ising_limit.py  -> data/stage7/ising_limit.json
"""Exact large-Delta (Ising-limit) selection for S = 1/2, second order in J/Delta, all periodic tilings of paper I.
Neel state along z (moment M = |N_A - N_B|/2). A flip-flop on bond (i,j) costs Delta (z_i + z_j - 2)/2, amplitude 1/2:
   e_T = -Delta/2 - A_T/(2 Delta),   A_T = (1/N) sum_bonds 1/(z_i + z_j - 2)          (h || z enters only as -h m)
A transverse field flips single spins (cost Delta z_i/2, amplitude h/2):
   e_T -> e_T - h^2 B_T/(2 Delta),   B_T = (1/N) sum_i 1/z_i                           (h perp z, h << Delta)
So Delta*h_step (h || z) and h_step itself (h perp z) are Delta-independent hull slopes."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import bloch_xxz as BX
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def items():
    for f, tag, key in (('/data/periodic_all.json', 'P', None), ('/data/k1/rank_result.json', 'K', 'candidates'),
                        ('/data/ce/hubfree_lswt.json', 'H', None), ('/data/ce/distinct.json', 'D', None)):
        A_ = json.load(open(BX.REPO + f)); A_ = A_[key] if key else A_
        for i, r in enumerate(A_): yield f'{tag}{i}', tag, r

from s4_a5_hull import lower_hull, label


def AB(g):
    z = np.asarray(g['z'], float)
    return float(np.sum(1.0 / (z[g['a']] + z[g['b']] - 2)) / g['N']), float(np.sum(1.0 / z) / g['N'])


if __name__ == '__main__':
    R = []
    for uid, src, r in items():
        g = BX.prepare(r['cell'], r['tiling'])
        if g is None: continue
        A, B = AB(g); R.append(dict(uid=uid, m=g['m'], N=g['N'], hist=r['hist'], A=A, B=B))
    print(len(R), 'structures')
    m = np.array([r['m'] for r in R]); A = np.array([r['A'] for r in R]); B = np.array([r['B'] for r in R])
    out = {}
    # h || z: minimise -A/2 - (Delta h) m  -> hull of (m, -A/2); slopes = Delta*h
    idx = lower_hull(m, -A / 2)
    print('h || z (easy axis), Ising limit: vertices and Delta*h steps')
    v = [(label(m[i]), m[i] * 6, A[i], R[i]['hist']) for i in idx]
    st = [float((-A[idx[k + 1]] / 2 + A[idx[k]] / 2) / (m[idx[k + 1]] - m[idx[k]])) for k in range(len(idx) - 1)]
    for k, (l, mm, a, h) in enumerate(v): print(f'   {l:8s} M/Md={mm:.3f} A={a:.5f} hist={h}' + (f'   -> next at Delta*h = {st[k]:.4f}' if k < len(st) else ''))
    out['par'] = dict(vertices=[dict(label=l, M=mm, A=a, hist=h) for l, mm, a, h in v], steps_Delta_h=st)
    # h perp z: minimise -A/2 - h^2 B/2 -> hull of (B, -A/2); slopes = h^2/2 ... use (B, -A): slope = h^2
    idx = lower_hull(B, -A)
    print('h perp z (hard plane), Ising limit: vertices and h steps (Delta-independent)')
    v = [(label(m[i]), m[i] * 6, A[i], B[i], R[i]['hist']) for i in idx]
    st = [float(np.sqrt((A[idx[k]] - A[idx[k + 1]]) / (B[idx[k + 1]] - B[idx[k]]))) for k in range(len(idx) - 1)]
    for k, (l, mm, a, b, h) in enumerate(v): print(f'   {l:8s} M/Md={mm:.3f} A={a:.5f} B={b:.5f} hist={h}' + (f'   -> next at h = {st[k]:.4f}' if k < len(st) else ''))
    out['perp'] = dict(vertices=[dict(label=l, M=mm, A=a, B=b, hist=h) for l, mm, a, b, h in v], steps_h=st)
    os.makedirs('data/stage7', exist_ok=True); json.dump(out, open('data/stage7/ising_limit.json', 'w'), indent=1)
