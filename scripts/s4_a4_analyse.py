"""A4: field perpendicular to the anisotropy axis (h || x), 3/5 and dice crystals.  Reads data/stage4/a4_hx.jsonl and (A7) a7_hx.jsonl.
 (1) m(h)/m_L vs the rotor formula (c = min(1, m_L h/(2|x|K + chi h^2)), m = m_L c + chi h (1 - c^2), chi = 0.065);
 (2) Z2 proxy n_z^2 = (e_perp - e_D)/K, e_perp = e_D at the highest h;
 (3) h_- = first h with m >= 0.99 m_L (interpolated), at beta = 48 and 96, linear T -> 0 extrapolation (P-f);
 (4) Delta = 0.95: slope dm/dh above the plateau, fitted on h >= h_fit (P-h);
 (5) 3/5 -> dice step field from the crossing of E(h) (compare with Heisenberg 0.268 + s_perp |x|).
usage: python scripts/s4_a4_analyse.py"""
import os, json, collections, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); D4 = os.path.join(ROOT, 'data/stage4')
KT = json.load(open(os.path.join(ROOT, 'data/stage3/K_table.json')))['table']; CHI = 0.065


def comb(rs, f):
    v = np.array([f(r)[0] for r in rs]); e = np.array([f(r)[1] for r in rs]); n = len(v)
    return float(v.mean()), float(max(np.sqrt((e ** 2).sum()) / n, v.std(ddof=1) / np.sqrt(n) if n > 1 else 0))


def rotor(name, D, h):
    """tilted-moment (rotor) state; only meaningful for Delta > 1 (field perpendicular to the easy axis)"""
    if D < 1: return float('nan'), float('nan')
    mL = KT[name]['m']; K = KT[name]['K_raw']; x = abs(D - 1)
    c = min(1.0, mL * h / (2 * x * K + CHI * h * h)); return (mL * c + CHI * h * (1 - c * c)) / mL, 1 - c * c


def hminus_pred(name, D):
    mL = KT[name]['m']; K = KT[name]['K_raw']; x = abs(D - 1); d = mL * mL - 8 * CHI * x * K
    return (mL - np.sqrt(d)) / (2 * CHI) if d >= 0 else float('nan')


def cross(hs, ys, thr=0.99):
    for (h1, y1), (h2, y2) in zip(zip(hs, ys), zip(hs[1:], ys[1:])):
        if y1 < thr <= y2: return h1 + (h2 - h1) * (thr - y1) / (y2 - y1)
    return float('nan')


def main():
    G = collections.defaultdict(list)
    files = [f for f in ('a4_hx.jsonl', 'a7_hx.jsonl') if os.path.exists(os.path.join(D4, f))]   # A7 adds Delta = 1.02, 1.08, 1.10
    for r in (json.loads(l) for f in files for l in open(os.path.join(D4, f))):
        G[(r['name'], r['Delta'], r['beta'], round(r['h'], 3))].append(r)
    out = {}
    for D in sorted({k[1] for k in G}):
        print(f'\n===== Delta = {D}, h perp z =====')
        for name in ('3/5', 'dice'):
            mL = KT[name]['m']; K = KT[name]['K_raw']
            for beta in sorted({k[2] for k in G if k[0] == name and k[1] == D}):
                hs = sorted(k[3] for k in G if k[0] == name and k[1] == D and k[2] == beta)
                if not hs: continue
                mm = [comb(G[(name, D, beta, h)], lambda r: (r['m'][0] / mL, r['m'][1] / mL)) for h in hs]
                eD = [comb(G[(name, D, beta, h)], lambda r: tuple(r['e_D'])) for h in hs]
                E = [comb(G[(name, D, beta, h)], lambda r: tuple(r['E'])) for h in hs]
                eperp = eD[-1][0]
                print(f'-- {name} beta={beta:.0f}  (h, m/m_L, rotor, n_z^2 proxy, rotor 1-c^2, E)')
                for h, (m, me), (e, ee), (en, enr) in zip(hs, mm, eD, E):
                    rm, rn = rotor(name, D, h)
                    print(f'   {h:.2f}  {m:.5f}({me*1e5:3.0f})  {rm:.4f}   {(eperp - e)/K:+.3f}({ee/K*1e3:.0f})  {rn:.3f}   {en:.5f}({enr*1e5:.0f})')
                hm = cross(hs, [m for m, _ in mm])
                out[f'{name}_{D}_{beta}'] = dict(h=hs, m=mm, eD=eD, E=E, h_minus=hm)
                if D > 1: print(f'   h_- (99%) = {hm:.4f}   rotor prediction {hminus_pred(name, D):.4f} (with chi h^2),  2xK/m = {2*(D-1)*K/mL:.4f} (work order)')
                if D < 1:
                    sel = [(h, m * mL, me * mL) for h, (m, me) in zip(hs, mm) if h >= 0.20]
                    if len(sel) >= 3:
                        x_ = np.array([s[0] for s in sel]); y = np.array([s[1] for s in sel]); w = 1 / np.array([s[2] for s in sel])
                        p, C = np.polyfit(x_, y, 1, w=w, cov='unscaled')
                        print(f'   slope dm/dh (h >= 0.20) = {p[0]:.2e}({np.sqrt(C[0,0]):.1e})   / x^2 = {p[0]/(D-1)**2:.3f}({np.sqrt(C[0,0])/(D-1)**2:.3f})   (P-h: 0.03-0.04)')
                        out[f'{name}_{D}_{beta}']['slope'] = (p[0], float(np.sqrt(C[0, 0])))
            b48, b96 = out.get(f'{name}_{D}_48.0', {}).get('h_minus'), out.get(f'{name}_{D}_96.0', {}).get('h_minus')
            if b48 and b96 and b48 == b48 and b96 == b96:
                h0 = 2 * b96 - b48
                print(f'   h_- T->0 (linear in T from beta 48, 96) = {h0:.4f}  ratio to rotor {h0/hminus_pred(name, D):.2f}, to 2xK/m {h0/(2*(D-1)*K/mL):.2f}')
                out[f'{name}_{D}_hminus_T0'] = h0
        # 3/5 -> dice step from E crossing (beta = 48)
        hs = sorted(set(k[3] for k in G if k[0] == '3/5' and k[1] == D and k[2] == 48) & set(k[3] for k in G if k[0] == 'dice' and k[1] == D and k[2] == 48))
        d = [(h, comb(G[('dice', D, 48.0, h)], lambda r: tuple(r['E']))[0] - comb(G[('3/5', D, 48.0, h)], lambda r: tuple(r['E']))[0]) for h in hs]
        for (h1, d1), (h2, d2) in zip(d, d[1:]):
            if d1 > 0 >= d2:
                hc = h1 + (h2 - h1) * d1 / (d1 - d2); print(f'\n 3/5 -> dice step (E crossing): h = {hc:.4f}   (Heisenberg 0.268; prediction 0.268 + 0.3|x| = {0.268+0.3*abs(D-1):.3f} for Delta < 1)')
                out[f'step_{D}'] = hc
    json.dump(out, open(os.path.join(D4, 'a4_summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
