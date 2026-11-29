"""Unit test for src/sse_xyz.py (field perpendicular to the anisotropy axis), against exact finite-temperature averages.
The exact side is built in the ORIGINAL frame, H = sum [SxSx + SySy + Delta SzSz] - h sum Sx, so the frame rotation and the
two gauge transformations of the SSE are tested as well.  Also checks the 'z' mode against tests of sse_xxz (same averages).
Run from the repository root:  python tests/test_sse_xyz.py     (a few minutes)"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, scipy.sparse as sp
from common import classes
import sse_xyz

def exact(N, b, beta, D, h, field):
    dim = 1 << N; st = np.arange(dim, dtype=np.int64)
    zz = np.zeros(dim); r = []; c = []; v = []
    for i, j in b:
        bi = (st >> i) & 1; bj = (st >> j) & 1
        zz += np.where(bi == bj, 0.25, -0.25)
        f = np.nonzero(bi != bj)[0]; r.append(f); c.append(f ^ ((1 << int(i)) | (1 << int(j)))); v.append(np.full(len(f), 0.5))
    XY = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(dim, dim))
    mz = np.array([bin(s).count('1') - N / 2 for s in range(dim)])
    rr = np.repeat(st, N); cc = (st[:, None] ^ (1 << np.arange(N))[None, :]).ravel()
    Sx = sp.csr_matrix((np.full(len(rr), 0.5), (rr, cc)), shape=(dim, dim))
    # sum over bonds of Sx Sx: (S+S+ + S-S- + S+S- + S-S+)/4 = (1/4) * (flip both spins) for every configuration
    rr2 = []; cc2 = []
    for i, j in b:
        rr2.append(st); cc2.append(st ^ ((1 << int(i)) | (1 << int(j))))
    XX = sp.csr_matrix((np.full(len(b) * dim, 0.25), (np.concatenate(rr2), np.concatenate(cc2))), shape=(dim, dim))
    Hz = XY + sp.diags(D * zz)
    H = (Hz - h * Sx) if field == 'x' else (Hz - h * sp.diags(mz))
    w, V = np.linalg.eigh(H.toarray()); p = np.exp(-beta * (w - w[0])); p /= p.sum()
    ev = lambda O: float(np.einsum('k,ik,ik->', p, V, (O @ V))) / N
    if field == 'x':
        return dict(E=float(p @ w) / N, m=ev(Sx), Ehh=ev(XX), e_D=ev(sp.diags(zz)))
    return dict(E=float(p @ w) / N, m=ev(sp.diags(mz)), Ehh=ev(sp.diags(zz)), e_D=ev(sp.diags(zz)))

ok = True; worst = 0.0
rings = {'ring6': (6, np.array([(i, (i + 1) % 6) for i in range(6)]))}
C, cl = classes((6, 2, 2)); dice = [v for k, v in cl.items() if k[0] == 4 and set(dict(k[1])) == {3, 6}][0][1]
C2, cl2 = classes((4, 3, 1)); mixed = [v for k, v in cl2.items() if k[0] == 2][0][1]
cases = [('ring6', 6, rings['ring6'][1]), ('dice12', 12, dice), ('mixed12', 12, mixed)]
print('graph     field Delta   h   beta   ' + '  '.join(f'{k:>26s}' for k in ('E', 'm', 'Ehh', 'e_D')))
for name, N, b in cases:
    for field, D, h, beta in [('x', 1.0, 0.3, 6.0), ('x', 1.3, 0.3, 6.0), ('x', 0.7, 0.3, 6.0), ('x', 0.3, 0.6, 4.0),
                              ('x', 1.5, 0.0, 4.0), ('z', 0.8, 0.3, 6.0)]:
        ex = exact(N, b, beta, D, h, field)
        r = sse_xyz.run(b, N, beta, D, h, field=field, ntherm=1000, nmeas=40000, seed_=3, nbins=40); row = []
        for k in ('E', 'm', 'Ehh', 'e_D'):
            dev = (r[k][0] - ex[k]) / max(r[k][1], 1e-9); worst = max(worst, abs(dev)); ok &= abs(dev) < 4
            row.append(f'{ex[k]:8.5f} {r[k][0]:8.5f} [{dev:+4.1f}]')
        print(f'{name:8s}  {field}   {D:4.2f} {h:4.1f} {beta:4.0f}   ' + '  '.join(row), flush=True)
print(f'worst deviation {worst:.1f} sigma ->', 'ALL OK' if ok else 'FAILED')
