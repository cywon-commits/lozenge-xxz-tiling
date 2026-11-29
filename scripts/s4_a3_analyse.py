"""A3: size dependence of K at Delta = 1 and of the easy-axis crossover x* (1/11, 1/9 crystals; square spin-flop).
 K_meas = (e0 - 3 e_par)/2 with e0 = E + h m, e_par = Ezz_from_E  (Delta = 1);  fit K_meas = K_inf (1 - a/J), J = m N.
 crossover (stage-4 doc): e_par(x) - e_par(1) = -A x / (1 + sqrt(x/x*)),  fitted per size with e_par(1) from the Delta = 1 run.
 square: K_sq = 3 Ezz_from_E - e_sq at each (L, h), e_sq = -0.669437.
usage: python scripts/s4_a3_analyse.py           (reads data/stage4/a3_*.jsonl; also refits A2 for comparison)"""
import os, json, collections, numpy as np
from scipy.optimize import curve_fit
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); D4 = os.path.join(ROOT, 'data/stage4')
KT = json.load(open(os.path.join(ROOT, 'data/stage3/K_table.json')))['table']
ESQ = -0.669437


def rd(f):
    p = os.path.join(D4, f)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def comb(rs, f):
    v = np.array([f(r)[0] for r in rs]); e = np.array([f(r)[1] for r in rs]); n = len(v)
    return float(v.mean()), float(max(np.sqrt((e ** 2).sum()) / n, v.std(ddof=1) / np.sqrt(n) if n > 1 else 0))


e0f = lambda r: (r['E'][0] + r['h'] * r['m'][0], r['E'][1])
ezf = lambda r: tuple(r['Ezz_from_E'])
cross = lambda x, A, s: -A * x / (1 + np.sqrt(x) / s)          # s = sqrt(x*)


def fit_cross(xs, dy, de):
    try:
        p, C = curve_fit(cross, xs, dy, p0=(1.0, 0.1), sigma=de, absolute_sigma=True, bounds=([0, 1e-4], [100, 10]))
        chi = float(np.sum(((dy - cross(xs, *p)) / de) ** 2))
        return p, np.sqrt(np.diag(C)), chi
    except Exception as e:
        return None, None, str(e)


def main():
    out = {}
    # A2 refit with the paper-I e_par(1) (reproduces the doc's sqrt(x*)/m)
    A2 = collections.defaultdict(list)
    for r in rd('a2_ezz.jsonl'): A2[(r['name'], r['Delta'])].append(r)
    print('A2 refit (paper-I e_par(1) = K_table Ezz, paper-I sizes):')
    for n in ['1/11', '1/9', '1/5', '1/3', '1/2', '3/5', 'dice']:
        Ds = sorted(D for (nn, D) in A2 if nn == n)
        if not Ds or n not in KT: continue
        xs = np.array([D - 1 for D in Ds]); y = [comb(A2[(n, D)], ezf) for D in Ds]
        dy = np.array([v for v, e in y]) - KT[n]['Ezz']; de = np.array([e for v, e in y]); de = np.sqrt(de ** 2 + 1e-4 ** 2)
        p, pe, chi = fit_cross(xs, dy, de)
        if p is not None:
            print(f'  {n:5s} N={A2[(n, Ds[0])][0]["N"]:5d}  A={p[0]:.2f}  sqrt(x*)={p[1]:.3f}({pe[1]:.3f})  sqrt(x*)/m={p[1]/KT[n]["m"]:.2f}  chi2={chi:.1f}')
    # Delta = 1: K vs size
    K = collections.defaultdict(list)
    for r in rd('a3_K.jsonl'): K[(r['name'], r['k'])].append(r)
    hb = collections.defaultdict(list)                          # beta = 120 reruns replace runs with m/m_L < 0.998
    for r in rd('a3_K_beta120.jsonl'): hb[(r['name'], r['k'])].append(r)
    for key, rs in hb.items():
        print(f'  (using beta = {rs[0]["beta"]:.0f} reruns for {key[0]} k={key[1]}; beta = 60: min|m|/mL = '
              f'{min(abs(r["m"][0]) / r["m_lieb"] for r in K[key]):.4f})')
        K[key] = rs
    base = {}
    print('\nDelta = 1, beta = 60: K_meas = (e0 - 3 e_par)/2 vs J = m N')
    for n in ['1/11', '1/9']:
        rows = []
        for (nn, k), rs in sorted(K.items()):
            if nn != n: continue
            N = rs[0]['N']; mL = rs[0]['m_lieb']; J = mL * N
            e0 = comb(rs, e0f); ez = comb(rs, ezf); Km = (e0[0] - 3 * ez[0]) / 2; Ke = 0.5 * np.hypot(e0[1], 3 * ez[1])
            mr = min(abs(r['m'][0]) / mL for r in rs)
            base[(n, k)] = ez; rows.append((J, Km, Ke))
            print(f'  {n:5s} k={k} N={N:5d} J={J:5.1f}  e_par={ez[0]:.5f}({ez[1]*1e5:.0f})  K={Km:.4f}({Ke*1e4:.0f})  min|m|/mL={mr:.4f}' + ('  <0.998: raise beta' if mr < 0.998 else ''))
        if len(rows) >= 3:
            J = np.array([r[0] for r in rows]); Km = np.array([r[1] for r in rows]); Ke = np.array([r[2] for r in rows])
            f = lambda J, Kinf, a: Kinf * (1 - a / J)
            p, C = curve_fit(f, J, Km, p0=(0.12, 1.0), sigma=Ke, absolute_sigma=True)
            chi = np.sum(((Km - f(J, *p)) / Ke) ** 2)
            print(f'    fit K = K_inf (1 - a/J): K_inf = {p[0]:.4f}({np.sqrt(C[0,0])*1e4:.0f})  a = {p[1]:.2f}({np.sqrt(C[1,1]):.2f})  chi2/dof = {chi/max(len(J)-2,1):.2f}')
            out[f'K_{n}'] = dict(K_inf=p[0], a=p[1], rows=rows)
    # crossover vs size
    X = collections.defaultdict(list)
    for r in rd('a3_xstar.jsonl'): X[(r['name'], r['k'], r['Delta'])].append(r)
    print('\nCrossover x* vs size: e_par(x) - e_par(1) = -A x/(1 + sqrt(x/x*))')
    for n in ['1/11', '1/9']:
        for k in sorted({kk for (nn, kk, D) in X if nn == n}):
            if (n, k) not in base: continue
            Ds = sorted(D for (nn, kk, D) in X if nn == n and kk == k)
            if len(Ds) < 3: continue
            xs = np.array([D - 1 for D in Ds]); y = [comb(X[(n, k, D)], ezf) for D in Ds]
            dy = np.array([v for v, e in y]) - base[(n, k)][0]; de = np.sqrt(np.array([e for v, e in y]) ** 2 + base[(n, k)][1] ** 2)
            p, pe, chi = fit_cross(xs, dy, de)
            N = X[(n, k, Ds[0])][0]['N']; mL = X[(n, k, Ds[0])][0]['m_lieb']
            if p is None: print(f'  {n} k={k}: fit failed {chi}'); continue
            print(f'  {n:5s} k={k} N={N:5d} J={mL*N:5.1f}  A={p[0]:.2f}  sqrt(x*)={p[1]:.3f}({pe[1]:.3f})  sqrt(x*)/m={p[1]/mL:.2f}({pe[1]/mL:.2f})  chi2={chi:.1f} ({len(Ds)} pts)')
            out[f'xstar_{n}_{k}'] = dict(N=N, J=mL * N, A=p[0], sx=p[1], sx_err=pe[1], ratio=p[1] / mL, chi2=chi)
    # square
    S = collections.defaultdict(list)
    for r in rd('a3_square.jsonl'): S[(r['k'], r['h'])].append(r)
    if S:
        print('\nSquare spin-flop (Delta = 1, beta = L): K_sq = 3 e_par - e_sq')
        for (k, h), rs in sorted(S.items()):
            ez = comb(rs, ezf); m = comb(rs, lambda r: tuple(r['m']))
            print(f'  L={3*k:3d} h={h:.2f}  m={m[0]:.5f}  e_par={ez[0]:.5f}({ez[1]*1e5:.0f})  K_sq={3*ez[0]-ESQ:.4f}({3*ez[1]*1e4:.0f})')
            out[f'square_{k}_{h}'] = dict(ez=ez, K=3 * ez[0] - ESQ)
    json.dump(out, open(os.path.join(D4, 'a3_summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
