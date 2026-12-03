# Usage (repository root, LOZENGE_REPO set): python scripts/s4_a9_analyse.py  -> data/stage4/a9_summary.json
"""A9: approach to the Ising limit for h || z (easy axis), Delta = 1.5 ... 6, with the A2 data (Delta = 1.02 ... 1.25).
(1) a_T(Delta) = -Delta * e_xy  ->  A_T = (1/N) sum_bonds 1/(z_i + z_j - 2) exactly as Delta -> infinity (e_xy = exchange energy per site).
(2) Energies by thermodynamic integration in lam = 1/Delta:  e/Delta = -1/2 + int_0^lam e_xy dlam' (Hellmann-Feynman; e_xy has a much
    smaller variance than E).  e_xy = -a_T(lam) lam, with a_T(lam) a cubic spline through the exact value at lam = 0 (zero slope) and
    all measured points; e = Delta * (-1/2 - int_0^lam a_T lam' dlam').  The expansion a_T = A_T + c2 lam^2 + c4 lam^4 is fitted to
    Delta >= 1.5 only (near Delta = 1 the gapless structures are not analytic in lam); its free intercept is reported as a check.
(3) Lower hull of e - h m per Delta from (a) the integrated energies and (b) the direct e0 = E + h|m|; scaled steps Delta*h compared with
    the Ising-limit hull (data/stage7/ising_limit.json: 0.038, 0.081, 0.105, 0.119, 0.214)."""
import os, sys, json, collections, numpy as np
from scipy.interpolate import CubicSpline
from scipy.integrate import quad
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from structs import load_cell
D4 = 'data/stage4'


def A_exact(name, k):
    N, b, z, m, eta = load_cell(name, k); z = np.asarray(z, float); b = np.asarray(b)
    return float(np.sum(1.0 / (z[b[:, 0]] + z[b[:, 1]] - 2)) / N), float(m)


def hull_steps(m, e, names):
    o = np.argsort(m); P = [(m[i], e[i], names[i]) for i in o]; H = []
    for p in P:
        while len(H) >= 2 and (H[-1][1] - H[-2][1]) * (p[0] - H[-2][0]) >= (p[1] - H[-2][1]) * (H[-1][0] - H[-2][0]): H.pop()
        H.append(p)
    return [(H[i][2], H[i + 1][2], (H[i + 1][1] - H[i][1]) / (H[i + 1][0] - H[i][0])) for i in range(len(H) - 1)]


if __name__ == '__main__':
    R = []
    for f in ('a2_ezz.jsonl', 'a9_ising.jsonl'):
        if os.path.exists(os.path.join(D4, f)): R += [json.loads(l) for l in open(os.path.join(D4, f))]
    G = collections.defaultdict(list)
    for r in R: G[(r['name'], r['k'], r['Delta'])].append(r)
    names = sorted({(n, k) for (n, k, D) in G}); Ds = sorted({D for (n, k, D) in G}); out = {'structures': {}, 'steps': {}}
    AX = {nk: A_exact(*nk) for nk in names}
    print('structure  A_exact | a_T = -Delta*e_xy at Delta = ' + ' '.join(f'{D:g}' for D in Ds) + ' | free intercept, c2, c4, chi2/dof')
    fit = {}
    for nk in names:
        lam, a, s = [], [], []
        for D in Ds:
            v = G.get((nk[0], nk[1], D))
            if not v: continue
            x = np.array([r['Exy'][0] for r in v]); e = np.array([r['Exy'][1] for r in v])
            lam.append(1 / D); a.append(-D * x.mean()); s.append(D * np.sqrt((e ** 2).sum()) / len(e))
        lam, a, s = map(np.array, (lam, a, s)); A = AX[nk][0]
        w = lam <= 1 / 1.5 + 1e-9; c = [np.nan, np.nan]; chi = np.nan; cf = [np.nan] * 3
        if w.sum() >= 3:
            X = np.stack([lam[w] ** 2, lam[w] ** 4], 1) / s[w, None]; c = np.linalg.lstsq(X, (a[w] - A) / s[w], rcond=None)[0]
            chi = float(np.sum(((a[w] - A - c[0] * lam[w] ** 2 - c[1] * lam[w] ** 4) / s[w]) ** 2) / max(w.sum() - 2, 1))
        if w.sum() >= 4:
            Xf = np.stack([np.ones(w.sum()), lam[w] ** 2, lam[w] ** 4], 1) / s[w, None]; cf = np.linalg.lstsq(Xf, a[w] / s[w], rcond=None)[0]
        o = np.argsort(lam); sp = CubicSpline(np.r_[0, lam[o]], np.r_[A, a[o]], bc_type=((1, 0.0), 'natural'))
        fit[nk] = lambda L, sp=sp: quad(lambda t: sp(t) * t, 0, L)[0]
        out['structures'][nk[0]] = dict(k=nk[1], m=AX[nk][1], A_exact=A, lam=lam.tolist(), a=a.tolist(), a_err=s.tolist(), c2=float(c[0]), c4=float(c[1]),
                                         chi2_dof=chi, A_free=float(cf[0]))
        print(f'{nk[0]:7s} {A:.5f} | ' + ' '.join(f'{x:.5f}({int(round(y * 1e5))})' for x, y in zip(a, s)) + f' | {cf[0]:.5f} {c[0]:+.4f} {c[1]:+.4f} {chi:.1f}')
    print('\nDelta : scaled steps Delta*h, (a) integrated  (b) direct')
    for D in Ds:
        lam = 1 / D; nm = [nk[0] for nk in names if (nk[0], nk[1], D) in G]; m = np.array([AX[nk][1] for nk in names if (nk[0], nk[1], D) in G])
        ei = np.array([D * (-0.5 - fit[nk](lam)) for nk in names if (nk[0], nk[1], D) in G])
        ed = np.array([np.mean([r['E'][0] + r['h'] * abs(r['m'][0]) for r in G[(nk[0], nk[1], D)]]) for nk in names if (nk[0], nk[1], D) in G])
        sa = hull_steps(m, ei, nm); sb = hull_steps(m, ed, nm)
        out['steps'][str(D)] = dict(integrated=[(a, b, D * h) for a, b, h in sa], direct=[(a, b, D * h) for a, b, h in sb])
        print(f'{D:5g} (a) ' + ' '.join(f'{a}>{b}:{D * h:.3f}' for a, b, h in sa)); print('      (b) ' + ' '.join(f'{a}>{b}:{D * h:.3f}' for a, b, h in sb))
    nm = [nk[0] for nk in names]; m = np.array([AX[nk][1] for nk in names])
    si = hull_steps(m, np.array([-AX[nk][0] / 2 for nk in names]), nm)  # Delta*h; out['steps']['inf'] = [(a, b, h) for a, b, h in si]
    print('  inf     ' + ' '.join(f'{a}>{b}:{h:.3f}' for a, b, h in si) + '   (exact, these structures only)')
    json.dump(out, open(os.path.join(D4, 'a9_summary.json'), 'w'), indent=1)
