"""A5 unit test: (1) Delta = 1 agrees with paper-I bloch_lswt.energy (1e-6, same shifted grid);
(2) unshifted grid nk = k equals the finite k x k cluster energy of scripts/s3_lswt.py's e_lswt on both branches (1e-4)."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import bloch_xxz as BX
from bloch_lswt import energy
from periodic import Cell
from cellgraph import cell_graph
D4 = os.path.join(BX.REPO, 'data')
def e_lswt(N, b, z, Delta, branch):
    A = np.zeros((N, N)); np.add.at(A, (b[:, 0], b[:, 1]), 1.0); np.add.at(A, (b[:, 1], b[:, 0]), 1.0); Dg = np.diag(z.astype(float))
    M1, M2 = (Delta * Dg - A, Delta * Dg + A) if branch == 'par' else (Dg - A, Dg + Delta * A)
    w, V = np.linalg.eigh(M1); R = (V * np.sqrt(np.clip(w, 0, None))) @ V.T
    lam = np.sqrt(np.clip(np.linalg.eigvalsh(R @ M2 @ R), 0, None))
    return (-1.5 * Delta if branch == 'par' else -1.5) + lam.sum() / (4 * N)
ok = True
for f in ('x0p0909_cell.json', 'x0p2_cell.json', 'm35_cell.json'):
    r = json.load(open(os.path.join(D4, 'qdec_cells', f))); g = BX.prepare(r['cell'], r['tiling'])
    e1 = BX.energies(g, [1.0], nk=12)[1.0]; e0, _ = energy(Cell(*r['cell']), [tuple(x) for x in r['tiling']], nk=12)
    d = abs(e1 - e0); ok &= d < 1e-6; print(f'{f:18s} Delta=1: bloch_xxz {e1:.8f}  paper I {e0:.8f}  |diff| {d:.1e}')
    k = 3; N, b, z = cell_graph(r['cell'], r['tiling'], k); b = np.asarray(b)
    for D in (0.0, 0.5, 0.9, 1.1, 2.0):
        eb = BX.energies(g, [D], nk=k, shift=False)[D]; ef = e_lswt(N, b, np.asarray(z), D, 'par' if D >= 1 else 'perp')
        d = abs(eb - ef); ok &= d < 1e-4; print(f'   k={k} N={N} Delta={D}: Bloch(unshifted) {eb:.8f}  finite cluster {ef:.8f}  |diff| {d:.1e}')
print('ALL OK' if ok else 'FAILED')
# (3) data/stage3/lswt_xxz.json (finite clusters of scripts/s3_lswt.py), json-cell crystals, both branches: 1e-4
L = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage3', 'lswt_xxz.json')))
for nm, f, k in (('1/11', 'x0p0909_cell.json', 3), ('1/5', 'x0p2_cell.json', 3), ('3/5', 'm35_cell.json', 4)):
    r = json.load(open(os.path.join(D4, 'qdec_cells', f))); g = BX.prepare(r['cell'], r['tiling'])
    for row in L:
        D = row['Delta']
        if (row['branch'] == 'par') != (D >= 1) or D == 1.0: continue
        d = abs(BX.energies(g, [D], nk=k, shift=False)[D] - row['e'][nm]); ok &= d < 1e-4
print('lswt_xxz.json comparison:', 'ALL OK' if ok else 'FAILED')
