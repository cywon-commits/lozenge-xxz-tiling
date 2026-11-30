"""A6: origin of the quasi-plateau deficit (h perp z, Delta < 1).  Reads a6_large_x.jsonl, a6_sign.jsonl, a6_size.jsonl and the A4
files (a4_deficit_x.jsonl, a4_hx.jsonl) for Delta = 0.90-0.97, and a6_predictions.json (P-i).
 (1) deficit vs x at each h (3/5 N = 980, dice N = 576, beta = 48); measured / extrapolation at x = 0.2, 0.3; local exponent 0.2-0.3;
 (2) crossover fit with free x1: d = A x^2/(x + x1) over x = 0.03-0.30, per h (crossover hypothesis: x1 grows ~ h);
 (3) Delta = 0.9 sign scan: h* (deficit = 0) and the upper plateau end h2 (first h with m > 1.01 m_L); h*/h2 (LSWT 0.5);
     fit d = C x^2 [1/h - 1/(h2 - h)] below h2;
 (4) size check at Delta = 0.8;  (5) tau_m relative to Delta = 0.9.
usage: python scripts/s4_a6_analyse.py"""
import os, json, collections, numpy as np
from scipy.optimize import curve_fit
D4 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4')
REF = {'3/5': 980, 'dice': 576}


def rd(f):
    p = os.path.join(D4, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


G = collections.defaultdict(list)
for f in ('a6_large_x.jsonl', 'a6_sign.jsonl', 'a6_size.jsonl', 'a4_deficit_x.jsonl', 'a4_deficit.jsonl', 'a4_hx.jsonl'):
    for r in rd(f):
        if r['Delta'] < 1 and r['beta'] == 48: G[(r['name'], r['N'], r['Delta'], round(r['h'], 3))].append(r)


def dm(key):
    rs = G.get(key)
    if not rs: return None
    v = np.array([r['m_lieb'] - r['m'][0] for r in rs]); e = np.array([r['m'][1] for r in rs]); n = len(v)
    return float(v.mean()), float(max(np.sqrt((e ** 2).sum()) / n, v.std(ddof=1) / np.sqrt(n) if n > 1 else 0)), max(r['tau_m'] for r in rs)


P = json.load(open(os.path.join(D4, 'a6_predictions.json')))
out = {}
print('(1) deficit (1e-5) vs x = 1 - Delta  [3/5 N = 980, dice N = 576, beta = 48]')
for n in ('3/5', 'dice'):
    N = REF[n]
    for h in (0.08, 0.12, 0.2, 0.3, 0.4):
        row = []
        for D in (0.97, 0.95, 0.93, 0.9, 0.8, 0.7):
            v = dm((n, N, D, h)); row.append(v)
        s = '  '.join(f'x={1-D:.2f}: ' + (f'{v[0]*1e5:6.1f}({v[1]*1e5:.1f})' if v else '   —   ') for D, v in zip((0.97, 0.95, 0.93, 0.9, 0.8, 0.7), row))
        print(f' {n:4s} h={h:.2f}  {s}')
        v2, v3 = row[4], row[5]
        pr = P.get(n, {}).get(str(h))
        if v2 and v3:
            le = np.log(v3[0] / v2[0]) / np.log(1.5); le_e = np.hypot(v3[1] / v3[0], v2[1] / v2[0]) / np.log(1.5)
            msg = f'        local exponent (x 0.2-0.3) = {le:.2f}({le_e:.2f})'
            if pr:
                for x in ('0.2', '0.3'):
                    v = v2 if x == '0.2' else v3
                    msg += f'   x={x}: meas/crossover {v[0]/pr["pred"][x]["crossover"]:.2f}, meas/power {v[0]/pr["pred"][x]["power"]:.2f}'
                msg += f'   [pred. exponent crossover {pr.get("local_exp_0p2_0p3_crossover", float("nan")):.2f}]'
            print(msg)
            out[f'{n}_{h}'] = dict(d=[r for r in row], local_exp=le, local_exp_err=le_e)
print('\n(2) crossover fit d = A x^2/(x + x1), free x1, x = 0.03-0.30 (crossover: x1 grows with h; fixed-x1 guess h m/(2K))')
for n in ('3/5', 'dice'):
    N = REF[n]
    for h in (0.08, 0.12, 0.2, 0.3, 0.4):
        pts = [(1 - D, dm((n, N, D, h))) for D in (0.97, 0.95, 0.93, 0.9, 0.8, 0.7)]
        pts = [(x, v) for x, v in pts if v]
        if len(pts) < 4: continue
        x = np.array([p[0] for p in pts]); y = np.array([p[1][0] for p in pts]); e = np.array([p[1][1] for p in pts])
        try:
            p, C = curve_fit(lambda x, A, x1: A * x ** 2 / (x + x1), x, y, p0=(5e-3, 0.05), sigma=e, absolute_sigma=True, bounds=([0, 0], [1, 5]))
            chi = np.sum(((y - p[0] * x ** 2 / (x + p[1])) / e) ** 2)
            pw, Cw = curve_fit(lambda x, A, q: A * x ** q, x, y, p0=(1e-2, 1.5), sigma=e, absolute_sigma=True)
            chw = np.sum(((y - pw[0] * x ** pw[1]) / e) ** 2)
            x1g = P.get(n, {}).get(str(h), {}).get('x1', float('nan'))
            print(f' {n:4s} h={h:.2f}: x1 = {p[1]:.3f}({np.sqrt(C[1,1]):.3f})  A = {p[0]:.2e}  chi2/dof = {chi/(len(x)-2):.1f}   [fixed-x1 guess {x1g:.3f}]'
                  f'   power: q = {pw[1]:.2f}({np.sqrt(Cw[1,1]):.2f}) chi2/dof = {chw/(len(x)-2):.1f}')
            out[f'fit_{n}_{h}'] = dict(x1=p[1], x1_err=float(np.sqrt(C[1, 1])), A=p[0], chi2=chi, q=pw[1], q_err=float(np.sqrt(Cw[1, 1])), chi2_power=chw)
        except Exception as ex:
            print(f' {n} h={h}: fit failed {ex}')
print('\n(3) Delta = 0.9 sign scan: deficit (1e-5) and m/m_L vs h')
for n in ('3/5', 'dice'):
    N = REF[n]
    hs = sorted({k[3] for k in G if k[0] == n and k[1] == N and k[2] == 0.9})
    rows = [(h, dm((n, N, 0.9, h)), np.mean([r['m'][0] / r['m_lieb'] for r in G[(n, N, 0.9, h)]])) for h in hs]
    print(f' {n}: ' + '  '.join(f'{h:.2f}:{v[0]*1e5:+.1f}({v[1]*1e5:.1f})' for h, v, _ in rows))
    h2 = next((h for h, v, mr in rows if mr > 1.01), float('nan'))
    hstar = float('nan')
    for (ha, va, _), (hb, vb, _) in zip(rows, rows[1:]):
        if ha >= h2: break
        if va[0] > 0 >= vb[0]: hstar = ha + (hb - ha) * va[0] / (va[0] - vb[0]); break
    print(f'    h2 (m > 1.01 m_L) = {h2:.3f}   h* (deficit = 0) = {hstar:.3f}   h*/h2 = {hstar/h2:.3f}   (LSWT 0.5)')
    sel = [(h, v) for h, v, _ in rows if h < h2 - 1e-9 and h >= 0.08]
    if len(sel) >= 3 and h2 == h2:
        x = np.array([s[0] for s in sel]); y = np.array([s[1][0] for s in sel]); e = np.array([s[1][1] for s in sel])
        f = lambda h, C: C * 0.01 * (1 / h - 1 / (h2 - h))
        p, Cc = curve_fit(f, x, y, p0=(1e-2,), sigma=e, absolute_sigma=True); chi = np.sum(((y - f(x, *p)) / e) ** 2)
        print(f'    fit d = C x^2 [1/h - 1/(h2 - h)]: C = {p[0]:.4f}({np.sqrt(Cc[0,0]):.4f})  chi2/dof = {chi/(len(x)-1):.1f}')
        out[f'sign_{n}'] = dict(h2=h2, hstar=hstar, ratio=hstar / h2, C=p[0], C_err=float(np.sqrt(Cc[0, 0])), chi2=chi, rows=[(h, v) for h, v, _ in rows])
print('\n(4) size check, Delta = 0.8: deficit (1e-5) small vs reference size')
for n, Ns in (('3/5', (500, 980)), ('dice', (576, 1089))):
    for h in (0.08, 0.2, 0.4):
        a, b = dm((n, Ns[0], 0.8, h)), dm((n, Ns[1], 0.8, h))
        if a and b: print(f' {n:4s} h={h:.2f}: N={Ns[0]} {a[0]*1e5:.1f}({a[1]*1e5:.1f})   N={Ns[1]} {b[0]*1e5:.1f}({b[1]*1e5:.1f})   diff {(a[0]-b[0])/np.hypot(a[1],b[1]):+.1f} sigma')
print('\n(5) tau_m (sweeps) relative to Delta = 0.9')
for n in ('3/5', 'dice'):
    N = REF[n]
    for h in (0.08, 0.2, 0.4):
        t = {D: (dm((n, N, D, h)) or (0, 0, float('nan')))[2] for D in (0.9, 0.8, 0.7)}
        print(f' {n:4s} h={h:.2f}: ' + '  '.join(f'D={D}: {t[D]:.0f}' for D in t) + ('   <-- > 3x' if t[0.7] > 3 * t[0.9] else ''))
json.dump(out, open(os.path.join(D4, 'a6_summary.json'), 'w'), indent=1, default=float)
