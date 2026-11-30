# Usage (from the repository root, LOZENGE_REPO set): python scripts/s5_fig_overview.py  -> figures/fig1_overview.(pdf, png)
"""Fig. 1 (overview): the five reference tilings, the Heisenberg staircase (Delta = 1), and the four anisotropy/field geometries
illustrated by the 3/5 crystal's own m(h). Tiling drawing reuses paper I's Tiling class and the z-coloured site style."""
import os, sys, json, pickle, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LZ = os.environ.get('LOZENGE_REPO', os.path.join(ROOT, '..', 'lozenge-quantum-tiling'))
sys.path.insert(0, os.path.join(LZ, 'code')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dice_string import Tiling
from tiling_moves import degrees
import s5_figures as F            # shared style, palette, rotor formula
plt.rcParams.update(F.plt.rcParams)

A1 = np.array([1.0, 0]); A2 = np.array([0.5, np.sqrt(3) / 2])
ZC = {3: '#c6dbef', 4: '#6baed6', 5: '#2171b5', 6: '#08306b'}       # one hue, light -> dark with z (as paper I)
ZS = {3: 2.2, 4: 2.6, 5: 3.0, 6: 3.5}
TILE = {0: '#f3e3b8', 1: '#d7e6ef', 2: '#e9dcef'}


def draw_tiling(ax, T, win, rot=-30):
    L = T.L; z = degrees(T)
    R = np.array([[np.cos(np.radians(rot)), -np.sin(np.radians(rot))], [np.sin(np.radians(rot)), np.cos(np.radians(rot))]])
    Tv = [L * A1, L * A2]; shifts = [a * Tv[0] + b * Tv[1] for a in range(-2, 3) for b in range(-2, 3)]
    x0, x1, y0, y1 = win
    for e in T.removed:
        t1, t2 = T.edge_tris[e]; vs = list(dict.fromkeys(T.tri_sites[t1] + T.tri_sites[t2]))
        base = T.pos[vs[0]]; P = np.array([base + T.wrap(T.pos[v] - base) for v in vs]); cen = P.mean(0)
        P = P[np.argsort(np.arctan2(*(P - cen).T[::-1]))]
        d = ((T.ij[e[1]] - T.ij[e[0]] + L // 2) % L - L // 2)
        o = 0 if abs(d[1]) == 0 else (1 if abs(d[0]) == 0 else 2)
        for s in shifts:
            Q = (P + s) @ R.T; c = Q.mean(0)
            if x0 - 1 <= c[0] <= x1 + 1 and y0 - 1 <= c[1] <= y1 + 1:
                ax.add_patch(Polygon(Q, fc=TILE[o], ec='#777777', lw=0.35))
    for i in range(T.N):
        for s in shifts:
            p = (T.pos[i] + s) @ R.T
            if x0 <= p[0] <= x1 and y0 <= p[1] <= y1:
                ax.plot(*p, 'o', ms=ZS[int(z[i])], mfc=ZC[int(z[i])], mec='k', mew=0.25, zorder=3)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect('equal'); ax.axis('off')


def main():
    S = pickle.load(open(os.path.join(LZ, 'data/paper/structs_L36.pkl'), 'rb'))
    S8 = pickle.load(open(os.path.join(LZ, 'data/paper/structs_v8.pkl'), 'rb'))
    V = json.load(open(os.path.join(LZ, 'data/paper/staircase_v8.json')))

    def tiling(k):
        if k in S8: T = Tiling(S8[k]['L']); T.removed = set(S8[k]['removed'])
        else: T = Tiling(36); T.removed = S[k]
        return T

    fig = plt.figure(figsize=(F.W2, 4.35))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.55], hspace=0.42)
    top = gs[0].subgridspec(1, 5, wspace=0.05)
    win = (-0.5, 8.0, -0.5, 6.6)
    names = [('square', 'square', '0', 'z = 4'), ('M2', '1/2', '1/2', 'z = 3, 4, 5'), ('M3', '1/3', '1/3', 'z = 3, 4, 5'),
             ('M35', '3/5', '3/5', 'z = 3, 4, 5; no hubs'), ('dice', 'dice', '1', 'z = 3, 6')]
    for j, (k, lab, mm, zz) in enumerate(names):
        ax = fig.add_subplot(top[j]); draw_tiling(ax, tiling(k), win)
        ax.set_title(f'{lab}', pad=2, fontsize=8.5, color=F.INK)
        ax.text(0.5, -0.04, f'M/M$_{{dice}}$ = {mm}', transform=ax.transAxes, ha='center', va='top', fontsize=7, color=F.INK2)
        if j == 0: F.tag(ax, '(a)')
    h = [Line2D([], [], marker='o', ls='', ms=ZS[k] + 0.8, mfc=ZC[k], mec='k', mew=0.25, label=f'z = {k}') for k in (3, 4, 5, 6)]
    fig.legend(handles=h, loc='upper center', ncol=4, bbox_to_anchor=(0.5, 0.605), handletextpad=0.1, columnspacing=1.0, fontsize=6.8)

    bot = gs[1].subgridspec(1, 2, width_ratios=[1.0, 1.55], wspace=0.30)
    # (b) Heisenberg staircase (Delta = 1, from the reference QMC hull)
    ax = fig.add_subplot(bot[0])
    P = V['points']; keys = V['keys']
    m = np.array([P[k]['m'] for k in keys]); e = np.array([P[k]['e'] for k in keys]); chi = np.where(m == 0, F.CHI, 0.0)
    hs = np.linspace(0, 0.34, 3401); sel = (e[None, :] - hs[:, None] * m[None, :] - 0.5 * chi[None, :] * hs[:, None] ** 2).argmin(1)
    ax.plot(hs, 6 * (m[sel] + chi[sel] * hs), '-', color=F.C1, lw=1.5)
    lab = {'M3': '1/3', 'M35': '3/5', 'dice': 'dice', 'square': 'square'}
    for k, t in lab.items():
        i = np.where(np.array(keys)[sel] == k)[0]
        if len(i): ax.text(hs[i].mean() if k != 'square' else 0.002, 6 * m[keys.index(k)] + (0.035 if k != 'square' else 0.025), t, ha='center' if k != 'square' else 'left', fontsize=6.8, color=F.INK)
    ax.text(0.003, 0.36, 'dilute crystals\n1/11, 1/9, 1/4', fontsize=6.3, color=F.INK2)
    ax.plot(0.6 * np.ones(2), [0, 0], alpha=0)
    ax.set_xlim(0, 0.34); ax.set_ylim(-0.03, 1.12); ax.set_xlabel('h (J)'); ax.set_ylabel('M / M$_{dice}$')
    ax.set_title('Δ = 1 (Heisenberg, ref.)', loc='left', color=F.INK2)
    F.tag(ax, '(b)')
    # (c) four geometries: the 3/5 crystal's own m(h)/m_L
    a1 = json.load(open(os.path.join(F.D4, 'a1_summary.json'))); a4 = json.load(open(os.path.join(F.D4, 'a4_summary.json')))
    q = bot[1].subgridspec(2, 2, wspace=0.10, hspace=0.18)
    hh = np.linspace(0.003, 0.4, 300)
    cells = {}
    for r_, c_ in ((0, 0), (0, 1), (1, 0), (1, 1)): cells[(r_, c_)] = fig.add_subplot(q[r_, c_])
    # row 0: Delta > 1 (easy axis); row 1: Delta < 1 (easy plane); col 0: h || z; col 1: h perp z
    ax = cells[(0, 0)]; ax.plot([0, 0.4], [1, 1], '-', color=F.C1, lw=1.6)
    ax.text(0.2, 0.55, 'exact plateau from h = 0\nU(1): S$^z_{tot}$ conserved\nsteps shift by x·Δe$_∥$/Δm', ha='center', va='center', fontsize=6.3, color=F.INK)
    ax = cells[(1, 0)]; r = a1['0.95_48.0_3/5_7']; hx = np.array([t[0] for t in r['rows']]); mx = np.array([t[1][0] for t in r['rows']]) / r['m_L']
    ax.plot(hh, F.rotor('3/5', 0.05, hh)[0], '-', color=F.C1, lw=1.1); ax.plot(hx, mx, 'o', color=F.C1, ms=2.6, mec='white', mew=0.3)
    ax.text(0.38, 0.30, 'hard direction:\nmoment tilts below h$_-$\n(rotor, U(1))', ha='right', va='center', fontsize=6.3, color=F.INK)
    ax = cells[(0, 1)]; r = a4['3/5_1.05_48.0']; hx = np.array(r['h']); mx = np.array([t[0] for t in r['m']])
    ax.plot(hh, F.rotor('3/5', 0.05, hh)[0], '-', color=F.C2, lw=1.1); ax.plot(hx, mx, 's', color=F.C2, ms=2.6, mec='white', mew=0.3)
    ax.text(0.38, 0.30, 'hard direction:\nZ$_2$ transition at h$_-$', ha='right', va='center', fontsize=6.3, color=F.INK)
    ax = cells[(1, 1)]; r = a4['3/5_0.95_48.0']; hx = np.array(r['h']); mx = np.array([t[0] for t in r['m']])
    ax.plot(hx, mx, 's', color=F.C2, ms=2.6, mec='white', mew=0.3)
    ax.text(0.2, 0.72, 'quasi-plateau, no conserved S$_{tot}$', ha='center', va='center', fontsize=6.3, color=F.INK)
    ins = ax.inset_axes([0.30, 0.10, 0.62, 0.40]); ins.plot(hx, (1 - mx) * 1e3, 's', color=F.C2, ms=1.6)
    ins.set_xlim(0, 0.42); ins.set_ylim(0, 7); ins.set_xticks([0, 0.2, 0.4]); ins.set_yticks([0, 5]); ins.tick_params(labelsize=5, length=1.5, pad=1)
    ins.text(0.97, 0.92, '10³(1 − m/m$_L$)\n∝ 1/h', transform=ins.transAxes, ha='right', va='top', fontsize=5.5, color=F.INK)
    for (r_, c_), ax in cells.items():
        ax.set_xlim(0, 0.4); ax.set_ylim(0, 1.1)
        ax.set_xticks([0, 0.1, 0.2, 0.3]); ax.set_yticks([0, 0.5, 1])
        if r_ == 0: ax.set_xticklabels([])
        else: ax.set_xlabel('h (J)')
        if c_ == 1: ax.set_yticklabels([])
        else: ax.set_ylabel(('Δ > 1 (easy axis)' if r_ == 0 else 'Δ < 1 (easy plane)') + '\nm / m$_L$', fontsize=7)
    cells[(0, 0)].set_title('field ∥ z', fontsize=7.5, color=F.INK2, pad=2); cells[(0, 1)].set_title('field ⊥ z', fontsize=7.5, color=F.INK2, pad=2)
    F.tag(cells[(0, 0)], '(c)')
    cells[(0, 0)].text(1.05, 1.22, '3/5 crystal, |x| = 0.05', transform=cells[(0, 0)].transAxes, ha='center', fontsize=7.5, color=F.INK)
    F.save(fig, 'fig1_overview')


if __name__ == '__main__':
    main()
