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


def nhist(h):
    n = sum(h.values()); return tuple(sorted((k, round(v / n, 6)) for k, v in h.items()))


def skey(r):
    """structure identity independent of the supercell: m, coordination histogram, Delta = 1 energy to 1e-5"""
    return (round(r['m'], 9), tuple(sorted(r['hist'].items())), round(r['e']['1.0'], 5))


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
    hubfree = sum(1 for r in U if r['src'] == 'hubfree4510')
    print(f'{len(R)} records, {len(U)} distinct structures ({hubfree} first seen in hubfree4510; by source: {dict((s_, sum(1 for r in U if r['src'] == s_)) for s_ in sorted(set(r['src'] for r in U)))})')
    out = {}; base = None
    for D in [1.0] + [d for d in Ds if d != 1.0]:
        es = np.array([r['e'][str(D)] for r in U]); H = lower_hull(ms, es)
        V = []
        for j, i in enumerate(H):
            depth = None
            if 0 < j < len(H) - 1:
                a, b = H[j - 1], H[j + 1]; line = es[a] + (es[b] - es[a]) * (ms[i] - ms[a]) / (ms[b] - ms[a]); depth = line - es[i]
            V.append(dict(uid=U[i]['uid'], hub=U[i]['hub'], src=U[i]['src'], m=ms[i], f=6 * ms[i], label=label(ms[i]), cell=U[i]['cell'], hist=U[i]['hist'], N=U[i]['N'],
                          e=es[i], depth=depth))
        steps = [(V[j]['label'], V[j + 1]['label'], (V[j + 1]['e'] - V[j]['e']) / (V[j + 1]['m'] - V[j]['m'])) for j in range(len(V) - 1)]
        for v, i in zip(V, H): v['e1'] = U[i]['e']['1.0']
        if D == 1.0: base = {round(v['m'], 9): v for v in V}
        for v in V:                                       # same structure = same m, same z histogram, Delta = 1 energy within 2e-5
            b0 = base.get(round(v['m'], 9))
            v['new'] = not (b0 and nhist(b0['hist']) == nhist(v['hist']) and abs(b0['e1'] - v['e1']) < 2e-5)
        new = [v for v in V if v['new']]
        out[str(D)] = dict(vertices=V, steps=steps, new=[v['uid'] for v in new])
        br = 'par' if D >= 1 else 'perp'
        print(f'\nDelta = {D} ({br}): {len(V)} vertices' + (f', NEW vs Delta = 1: {len(new)}' if D != 1.0 else ''))
        print('   ' + '  '.join(f"{v['label']}" + ('[NEW]' if v['new'] else '') + (f"({v['depth']*1e6:.1f})" if v['depth'] is not None else '') for v in V))
        lost = [base[mm]['label'] for mm in base if mm not in {round(v['m'], 9) for v in V}]
        if D != 1.0 and lost: print('   Delta = 1 vertices absent here: ' + ', '.join(lost))
        print('   steps: ' + '  '.join(f'{a}->{b}: {h:.4f}' for a, b, h in steps))
    json.dump(out, open(os.path.join(D4, f'a5_hull_nk{NK}.json'), 'w'), indent=1, default=float)
    # structures within NEAR of the hull at any Delta (for the nk = 24 recomputation)
    NEAR = 3e-5; near = set()
    for D in Ds:
        es = np.array([r['e'][str(D)] for r in U]); H = lower_hull(ms, es); hm = ms[H]; he = es[H]
        dist = es - np.interp(ms, hm, he)
        near |= {U[i]['uid'] for i in np.nonzero(dist < NEAR)[0]}
    json.dump(sorted(near), open(os.path.join(D4, f'a5_near_nk{NK}.json'), 'w'))
    print(f'\n{len(near)} structures within {NEAR:.0e} of the hull at some Delta -> a5_near_nk{NK}.json')


if __name__ == '__main__':
    main()
