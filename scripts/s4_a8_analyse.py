"""A8: fate of the 3/5 phase for h || z (hard axis) at Delta = 0.93, 0.90.  Reads data/stage4/a8_mh.jsonl.
Per Delta and size class: E - E_dice table, lowest structure, crossing fields (linear interpolation of E differences),
3/5 window and m/m_L of 3/5 inside it.  Verdict P-k: (na) window >= 0.01 J with m/m_L < 0.95 at Delta = 0.90;
(ga) no window: E(3/5) above min(square, dice) at their crossing by more than 2 sigma.
usage: python scripts/s4_a8_analyse.py [beta]"""
import os, sys, json, collections, numpy as np
D4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4')
BETA = float(sys.argv[1]) if len(sys.argv) > 1 else 48.0
NAMES = ['square', '1/3', '1/2', '3/5', 'dice']
G = collections.defaultdict(list)
for l in open(os.path.join(D4, 'a8_mh.jsonl')):
    r = json.loads(l)
    if r['beta'] == BETA: G[(r['name'], r['N'], r['Delta'], round(r['h'], 3))].append(r)
SIZES = collections.defaultdict(set)
for k in G: SIZES[k[0]].add(k[1])


def get(n, N, D, h, q='E'):
    rs = G.get((n, N, D, h))
    if not rs: return None
    v = np.array([r[q][0] for r in rs]); e = np.array([r[q][1] for r in rs]); k = len(v)
    return float(v.mean()), float(max(np.sqrt((e ** 2).sum()) / k, v.std(ddof=1) / np.sqrt(k) if k > 1 else 0))


def cross(n1, N1, n2, N2, D, hs):
    """first h where E(n2) - E(n1) changes sign from + to -, interpolated"""
    d = [(h, get(n2, N2, D, h)[0] - get(n1, N1, D, h)[0]) for h in hs if get(n1, N1, D, h) and get(n2, N2, D, h)]
    for (ha, a), (hb, b) in zip(d, d[1:]):
        if a > 0 >= b: return ha + (hb - ha) * a / (a - b)
    return float('nan')


out = {}
for D in sorted({k[2] for k in G}):
    for cls, pick in (('large', max), ('small', min)):
        Ns = {n: pick(SIZES[n]) for n in NAMES if SIZES[n]}
        hs = sorted({k[3] for k in G if k[2] == D and all(get(n, Ns[n], D, k[3]) for n in Ns)})
        if not hs or len(Ns) < 3: continue
        print(f'\n=== Delta = {D}, {cls} size {Ns}, beta = {BETA:.0f}:  E - E_dice (1e-5), m/m_L(3/5), lowest')
        low = []
        for h in hs:
            ed = get('dice', Ns['dice'], D, h); row = ''; best = None
            for n in Ns:
                v = get(n, Ns[n], D, h); row += f' {n}:{(v[0]-ed[0])*1e5:7.1f}({np.hypot(v[1], ed[1])*1e5:3.0f})'
                if best is None or v[0] < best[0]: best = (v[0], n)
            m = get('3/5', Ns['3/5'], D, h, 'm'); mm = m[0] / 0.1
            print(f'  {h:.2f}{row}   m/mL(3/5)={mm:.4f}   lowest={best[1]}'); low.append((h, best[1], mm))
        a = cross('square', Ns['square'], '3/5', Ns['3/5'], D, hs); b = cross('3/5', Ns['3/5'], 'dice', Ns['dice'], D, hs)
        c = cross('square', Ns['square'], 'dice', Ns['dice'], D, hs)
        win = b - a if a == a and b == b and b > a else 0.0
        inside = [mm for h, n, mm in low if n == '3/5']
        print(f'  crossings: square->3/5 {a:.4f}  3/5->dice {b:.4f}  (square->dice {c:.4f})  window {win:.4f} J;  3/5 lowest at h = {[h for h, n, _ in low if n == "3/5"]},'
              f' m/m_L inside {[round(x, 4) for x in inside]}')
        if c == c:   # energy of 3/5 relative to square/dice at their crossing (interpolated)
            h0 = max(h for h in hs if h <= c); h1 = min(h for h in hs if h > c); w = (c - h0) / (h1 - h0)
            def interp(n): return (1 - w) * get(n, Ns[n], D, h0)[0] + w * get(n, Ns[n], D, h1)[0], max(get(n, Ns[n], D, h0)[1], get(n, Ns[n], D, h1)[1])
            e35, s35 = interp('3/5'); esq, ssq = interp('square')
            print(f'  at the square/dice crossing h = {c:.4f}: E(3/5) - E(square) = {(e35-esq)*1e5:+.1f}({np.hypot(s35, ssq)*1e5:.1f}) e-5')
        out[f'{D}_{cls}'] = dict(sizes=Ns, sq_35=a, x35_dice=b, sq_dice=c, window=win, m_inside=inside, lowest=low)
json.dump(out, open(os.path.join(D4, f'a8_summary_b{BETA:.0f}.json'), 'w'), indent=1, default=float)
