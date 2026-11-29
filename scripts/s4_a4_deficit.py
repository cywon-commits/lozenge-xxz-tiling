"""A4 deficit test (Delta = 0.95, h perp z): is the magnetisation deficit m_L - m above the plateau thermal (c ~ T/N) or
quantum (c ~ 1/N, beta-independent)?  Per (structure, N, beta): fit m = a + s h - c/h on h = 0.08-0.40 and report c N beta, c N.
Reads data/stage4/a4_deficit.jsonl and the beta = 48 base-size runs of a4_hx.jsonl."""
import os, json, collections, numpy as np
D4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4')
G = collections.defaultdict(list)
for f in ('a4_deficit.jsonl', 'a4_hx.jsonl'):
    for l in open(os.path.join(D4, f)):
        r = json.loads(l)
        if r['Delta'] == 0.95 and round(r['h'], 2) in (0.08, 0.12, 0.2, 0.3, 0.4): G[(r['name'], r['N'], r['beta'])].append(r)
out = {}
print('struct   N   beta   deficit(h=0.08..0.40) x 1e5            fit: a - m_L (1e5)   s/x^2        c (1e5)      c N beta    c N')
for (n, N, b), rs in sorted(G.items()):
    H = collections.defaultdict(list)
    for r in rs: H[round(r['h'], 2)].append(r)
    hs = np.array(sorted(H)); mL = rs[0]['m_lieb']
    m = np.array([np.mean([r['m'][0] for r in H[h]]) for h in hs]); e = np.array([np.sqrt(sum(r['m'][1] ** 2 for r in H[h])) / len(H[h]) for h in hs])
    A = np.vstack([np.ones_like(hs), hs, -1 / hs]).T; w = 1 / e
    p, *_ = np.linalg.lstsq(A * w[:, None], m * w, rcond=None); C = np.linalg.inv((A * w[:, None]).T @ (A * w[:, None]))
    c, ce = p[2], np.sqrt(C[2, 2])
    print(f'{n:5s} {N:5d} {b:5.0f}   ' + ' '.join(f'{(mL - v)*1e5:6.1f}' for v in m) +
          f'    {(p[0]-mL)*1e5:+6.1f}      {p[1]/0.0025:+.3f}({np.sqrt(C[1,1])/0.0025:.3f})  {c*1e5:5.2f}({ce*1e5:.2f})  {c*N*b:5.3f}({ce*N*b:.3f})  {c*N*1e3:5.2f}({ce*N*1e3:.2f})e-3')
    out[f'{n}_{N}_{b}'] = dict(c=c, ce=ce, s=p[1], a=p[0], cNb=c * N * b, cN=c * N)
json.dump(out, open(os.path.join(D4, 'a4_deficit_summary.json'), 'w'), indent=1, default=float)
