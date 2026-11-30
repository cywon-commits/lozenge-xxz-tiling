"""A5 step 2: lower convex hull of the Bloch-LSWT energies e(m) at each Delta (field along the easy direction).
Duplicates (same m and the same energies at all Delta to 1e-9) are merged.  Baseline = Delta = 1 hull vertices; a vertex at another
Delta that is not a Delta = 1 vertex is a NEW candidate.  depth = how far a vertex lies below the chord of its two hull neighbours
(robustness; LSWT numerical precision ~1e-6, LSWT-vs-QMC systematics ~1e-4).
usage: python scripts/s4_a5_hull.py [nk]   (reads data/stage4/a5_bloch_nk<nk>.jsonl; writes a5_hull_nk<nk>.json)"""
import os, sys, json, numpy as np
from fractions import Fraction
D4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4')
NK = int(sys.argv[1]) if len(sys.argv) > 1 else 12
TABLE_I = {'3/47': 3 / 47, '1/11': 1 / 11, '1/9': 1 / 9, '1/7': 1 / 7, '1/6': 1 / 6, '1/5': 1 / 5, '1/4': 1 / 4, '1/3': 1 / 3,
           '1/2': 1 / 2, '3/5': 3 / 5, '2/3': 2 / 3, 'dice': 1.0, 'square': 0.0}


def lower_hull(ms, es):
    o = np.lexsort((es, ms)); H = []
    for i in o:
        if H and abs(ms[H[-1]] - ms[i]) < 1e-12: continue          # same m: keep the lowest (sorted by e within m)
        while len(H) >= 2:
            a, b = H[-2], H[-1]
            if (es[b] - es[a]) * (ms[i] - ms[a]) >= (es[i] - es[a]) * (ms[b] - ms[a]): H.pop()
            else: break
        H.append(i)
    return H


def label(m):
    f = 6 * m
    for k, v in TABLE_I.items():
        if abs(f - v) < 1e-9: return k
    return str(Fraction(f).limit_denominator(200)) + '*'


def main():
    R = [json.loads(l) for l in open(os.path.join(D4, f'a5_bloch_nk{NK}.jsonl'))]
    Ds = sorted(float(d) for d in R[0]['e'])
    seen = {}; U = []
    for r in R:
        key = (round(r['m'], 9),) + tuple(round(r['e'][str(d)], 9) for d in Ds)
        if key in seen: seen[key]['dups'] += 1; continue
        r['dups'] = 1; seen[key] = r; U.append(r)
    ms = np.array([r['m'] for r in U])
    hubfree = sum(1 for r in U if not r['hub'] and r['src'] == 'periodic_all')
    print(f'{len(R)} records, {len(U)} distinct structures ({hubfree} hub-free from periodic_all, {sum(1 for r in U if r["src"]=="k1")} from k1)')
    out = {}; base = None
    for D in [1.0] + [d for d in Ds if d != 1.0]:
        es = np.array([r['e'][str(D)] for r in U]); H = lower_hull(ms, es)
        V = []
        for j, i in enumerate(H):
            depth = None
            if 0 < j < len(H) - 1:
                a, b = H[j - 1], H[j + 1]; line = es[a] + (es[b] - es[a]) * (ms[i] - ms[a]) / (ms[b] - ms[a]); depth = line - es[i]
            V.append(dict(uid=U[i]['uid'], src=U[i]['src'], m=ms[i], f=6 * ms[i], label=label(ms[i]), cell=U[i]['cell'], hist=U[i]['hist'], N=U[i]['N'],
                          e=es[i], depth=depth))
        steps = [(V[j]['label'], V[j + 1]['label'], (V[j + 1]['e'] - V[j]['e']) / (V[j + 1]['m'] - V[j]['m'])) for j in range(len(V) - 1)]
        if D == 1.0: base = {v['uid'] for v in V}
        new = [v for v in V if v['uid'] not in base]
        out[str(D)] = dict(vertices=V, steps=steps, new=[v['uid'] for v in new])
        br = 'par' if D >= 1 else 'perp'
        print(f'\nDelta = {D} ({br}): {len(V)} vertices' + (f', NEW vs Delta = 1: {len(new)}' if D != 1.0 else ''))
        print('   ' + '  '.join(f"{v['label']}" + ('[NEW]' if v['uid'] not in base else '') + (f"({v['depth']*1e6:.1f})" if v['depth'] is not None else '') for v in V))
        lost = [u for u in base if u not in {v['uid'] for v in V}]
        if D != 1.0 and lost:
            print('   lost Delta = 1 vertices: ' + ', '.join(label(next(r['m'] for r in U if r['uid'] == u)) for u in lost))
    json.dump(out, open(os.path.join(D4, f'a5_hull_nk{NK}.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
