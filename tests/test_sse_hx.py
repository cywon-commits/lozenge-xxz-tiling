"""Unit test for the transverse-field SSE (src/sse_xxz_hx.py).
(1) 4- and 6-site rings at finite T against full diagonalisation in the original basis (E, m_x, Ezz), several Delta, h;
(2) dice N = 12 cluster, ground-state m_x of data/stage3/ed_hx.json (beta = 60).
Run from the repository root:  python tests/test_sse_hx.py"""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sse_xxz_hx as S
from ed_hx_rot import thermal
ok = True; worst = 0.0; odd = 0
print('ring  N  Delta  h   beta      E (exact, SSE, dev)            m_x                          Ezz')
for N in (4, 6):
    ring = np.array([(i, (i + 1) % N) for i in range(N)])
    for D, h, beta in [(0.5, 0.3, 4.0), (0.95, 0.2, 8.0), (1.05, 0.2, 8.0), (1.5, 0.4, 6.0), (1.05, 0.0, 6.0), (0.95, 0.6, 8.0)]:
        ex = thermal(N, ring, D, h, beta); r = S.run(ring, N, beta, D, h, ntherm=2000, nmeas=60000, seed_=3, nbins=40); odd += r['odd_pair']; row = []
        for k, kk in (('E', 'E'), ('mx', 'mx'), ('Ezz', 'Ezz')):
            dev = (r[kk][0] - ex[k]) / max(r[kk][1], 1e-9); worst = max(worst, abs(dev)); ok &= abs(dev) < 4
            row.append(f'{ex[k]:8.5f} {r[kk][0]:8.5f} [{dev:+4.1f}]')
        print(f'ring {N:2d}  {D:4.2f} {h:4.2f} {beta:4.0f}   ' + '   '.join(row), flush=True)
# dice N = 12
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(here, '..', 'src'))
from common import classes
C, cl = classes((6, 2, 2)); t, b, a = [v for k, v in cl.items() if k[0] == 4 and set(dict(k[1])) == {3, 6}][0]
ref = [d for d in json.load(open(os.path.join(here, '..', 'data/stage3/ed_hx.json'))) if d['N'] == 12]
print('\ndice N = 12, ground state (ED) vs SSE beta = 60')
for d in ref:
    D = 1 + d['x']
    for h, mx in zip(d['h'], d['mx']):
        if h not in (0.3, 0.5, 0.7): continue
        r = S.run(b, 12, 60.0, D, h, ntherm=2000, nmeas=40000, seed_=5, nbins=40); odd += r['odd_pair']
        dev = (r['mx'][0] - mx) / max(r['mx'][1], 1e-9); worst = max(worst, abs(dev)); ok &= abs(dev) < 4
        print(f'  Delta={D:.2f} h={h:.1f}: m_x ED {mx:.5f}  SSE {r["mx"][0]:.5f}({r["mx"][1]*1e5:.0f})  [{dev:+.1f}]', flush=True)
print(f'odd pair-count configurations: {odd} (must be 0)')
ok &= odd == 0
print(f'worst deviation {worst:.1f} sigma ->', 'ALL OK' if ok else 'FAILED')
