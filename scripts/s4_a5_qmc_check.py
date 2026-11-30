"""A5 step 3: QMC check of the LSWT candidate vertex 3/7 (m = 1/14) between 1/3 (m = 1/18) and 3/5 (m = 1/10).
depth = chord(1/3, 3/5) at m = 1/14 - e0(3/7);  > 0 means 3/7 is below the chord (a hull vertex).  e0 = E + h m.
Easy axis (h || z): 1/3 and 3/5 from A2 (data/stage4/a2_ezz.jsonl), 3/7b from a5_qmc.jsonl.  Easy plane (h perp z, Delta = 0.95):
all three from a5_qmc.jsonl.  Also compares with the LSWT depth (a5_hull_nk24.json / a5_bloch_nk24.jsonl)."""
import os, json, collections, numpy as np
D4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4')
def comb(rs, f):
    v = np.array([f(r)[0] for r in rs]); e = np.array([f(r)[1] for r in rs]); n = len(v)
    return float(v.mean()), float(max(np.sqrt((e ** 2).sum()) / n, v.std(ddof=1) / np.sqrt(n) if n > 1 else 0))
e0 = lambda r: (r['E'][0] + r['h'] * r['m'][0], r['E'][1])
Q = collections.defaultdict(list)
for l in open(os.path.join(D4, 'a5_qmc.jsonl')):
    r = json.loads(l); Q[(r['name'], r['Delta'])].append(r)
for l in open(os.path.join(D4, 'a2_ezz.jsonl')):
    r = json.loads(l)
    if r['name'] in ('1/3', '3/5'): Q[(r['name'] + '@A2', r['Delta'])].append(r)
m13, m37, m35 = 1 / 18, 1 / 14, 1 / 10; w = (m37 - m13) / (m35 - m13)
print('Delta  field   e0(1/3)            e0(3/7)            e0(3/5)            depth = chord - e0(3/7)    min m/m_L(3/7)')
for D, field, n13, n37, n35 in [(1.02, 'z', '1/3@A2', '3/7b', '3/5@A2'), (1.05, 'z', '1/3@A2', '3/7b', '3/5@A2'), (1.1, 'z', '1/3@A2', '3/7b', '3/5@A2'),
                                (1.25, 'z', '1/3@A2', '3/7b', '3/5@A2'), (0.95, 'x', '1/3', '3/7', '3/5')]:
    if not all(Q.get((n, D)) for n in (n13, n37, n35)): continue
    a, b, c = comb(Q[(n13, D)], e0), comb(Q[(n37, D)], e0), comb(Q[(n35, D)], e0)
    chord = a[0] + w * (c[0] - a[0]); ce = np.hypot((1 - w) * a[1], w * c[1]); d = chord - b[0]; de = np.hypot(ce, b[1])
    mr = min(abs(r['m'][0]) / r['m_lieb'] for r in Q[(n37, D)])
    print(f'{D:5.2f}  {field}   {a[0]:.5f}({a[1]*1e5:.0f})   {b[0]:.5f}({b[1]*1e5:.0f})   {c[0]:.5f}({c[1]*1e5:.0f})   {d*1e5:+6.1f}({de*1e5:.1f}) x1e-5  [{d/de:+.1f} sigma]   {mr:.5f}')
