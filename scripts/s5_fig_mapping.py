# Usage (repository root, LOZENGE_REPO set): python scripts/s5_fig_mapping.py -> figures/figS_mapping.(pdf, png)
"""Correspondence: ground state of the nearest-neighbour triangular Ising antiferromagnet  <->  lozenge tiling.
Every triangle of a ground state has exactly one bond joining parallel spins (frustrated). Erasing the frustrated bonds merges the two
triangles on either side of each into a lozenge; the kept bonds join antiparallel spins, so the tiling graph is bipartite with
sublattice = spin, coordination z = number of antiparallel neighbours, and Lieb moment M = |N_up - N_down|/2."""
import os, sys, pickle, collections, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.lines import Line2D
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
LZ = os.environ.get('LOZENGE_REPO', os.path.join(ROOT, '..', 'lozenge-quantum-tiling'))
sys.path.insert(0, os.path.join(LZ, 'code')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dice_string import Tiling
from tiling_moves import degrees
import s5_figures as F
plt.rcParams.update(F.plt.rcParams)
UP, FR, TILE = F.C1, F.C2, {0: '#f3e3b8', 1: '#d7e6ef', 2: '#e9dcef'}


def spins(T):
    adj = collections.defaultdict(list)
    for e in T.edge_tris:
        if e not in T.removed: adj[e[0]].append(e[1]); adj[e[1]].append(e[0])
    s = np.zeros(T.N, int); s[0] = 1; st = [0]
    while st:
        i = st.pop()
        for j in adj[i]:
            if s[j] == 0: s[j] = -s[i]; st.append(j)
    return s if s.sum() >= 0 else -s


def panel(ax, T, s, mode, win=(0.3, 7.7, 0.3, 5.9), rot=-30):
    L = T.L; c, sn = np.cos(np.radians(rot)), np.sin(np.radians(rot)); R = np.array([[c, -sn], [sn, c]])
    Tv = [L * np.array([1.0, 0]), L * np.array([0.5, np.sqrt(3) / 2])]; sh = [a * Tv[0] + b * Tv[1] for a in range(-2, 3) for b in range(-2, 3)]
    x0, x1, y0, y1 = win
    inside = lambda p, pad=0.0: x0 - pad <= p[0] <= x1 + pad and y0 - pad <= p[1] <= y1 + pad
    if mode == 'tiling':
        for e in T.removed:
            t1, t2 = T.edge_tris[e]; vs = list(dict.fromkeys(T.tri_sites[t1] + T.tri_sites[t2]))
            base = T.pos[vs[0]]; P = np.array([base + T.wrap(T.pos[v] - base) for v in vs]); cen = P.mean(0)
            P = P[np.argsort(np.arctan2(*(P - cen).T[::-1]))]
            d = ((T.ij[e[1]] - T.ij[e[0]] + L // 2) % L - L // 2); o = 0 if d[1] == 0 else (1 if d[0] == 0 else 2)
            for v in sh:
                Q = (P + v) @ R.T
                if inside(Q.mean(0), 0.6): ax.add_patch(Polygon(Q, fc=TILE[o], ec='none', zorder=0))
    for e in T.edge_tris:
        a, b = e; pa = T.pos[a]; pb = pa + T.wrap(T.pos[b] - pa); fr = e in T.removed
        for v in sh:
            A, B = (pa + v) @ R.T, (pb + v) @ R.T
            if not (inside(A, 0.6) or inside(B, 0.6)): continue
            if fr and mode == 'ising': ax.plot([A[0], B[0]], [A[1], B[1]], '-', color=FR, lw=2.2, zorder=1, solid_capstyle='round')
            elif not fr: ax.plot([A[0], B[0]], [A[1], B[1]], '-', color='#8a8a8a' if mode == 'ising' else '#555555', lw=0.6, zorder=1)
    z = degrees(T)
    for i in range(T.N):
        for v in sh:
            p = (T.pos[i] + v) @ R.T
            if not inside(p): continue
            ax.plot(*p, 'o', ms=6.2, mfc=UP if s[i] > 0 else 'white', mec=UP if s[i] > 0 else F.INK, mew=0.7, zorder=3)
            if mode == 'ising': ax.text(p[0], p[1] - 0.012, '↑' if s[i] > 0 else '↓', ha='center', va='center', fontsize=5.2, color='white' if s[i] > 0 else F.INK, zorder=4)
            else: ax.text(p[0], p[1] - 0.012, str(int(z[i])), ha='center', va='center', fontsize=4.6, color='white' if s[i] > 0 else F.INK, zorder=4)
    ax.set_xlim(x0 - 0.3, x1 + 0.3); ax.set_ylim(y0 - 0.3, y1 + 0.3); ax.set_aspect('equal'); ax.axis('off')


def rule(ax):
    h = np.sqrt(3) / 2
    def tri(x, sp, fr, lab):
        P = np.array([[x, 0], [x + 1, 0], [x + 0.5, h]])
        for k in range(3):
            a, b = P[k], P[(k + 1) % 3]; f = (k == fr)
            ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=FR if f else '#8a8a8a', lw=2.4 if f else 0.7, solid_capstyle='round')
        for p, q in zip(P, sp):
            ax.plot(*p, 'o', ms=9, mfc=UP if q > 0 else 'white', mec=UP if q > 0 else F.INK, mew=0.8, zorder=3)
            ax.text(p[0], p[1] - 0.012, '↑' if q > 0 else '↓', ha='center', va='center', fontsize=7, color='white' if q > 0 else F.INK, zorder=4)
        ax.text(x + 0.5, -0.33, lab, ha='center', va='top', fontsize=6.5, color=F.INK)
    tri(0.0, (1, 1, -1), 0, 'ground state:\none parallel pair')
    tri(2.2, (1, 1, 1), None, 'excited:\nnot allowed')
    for k in range(3):
        P = np.array([[2.2, 0], [3.2, 0], [2.7, h]]); a, b = P[k], P[(k + 1) % 3]; ax.plot([a[0], b[0]], [a[1], b[1]], '-', color=FR, lw=2.4, solid_capstyle='round', zorder=1)
    # two triangles sharing the frustrated bond -> lozenge
    x = 4.5; A, B, C, D = np.array([x, 0]), np.array([x + 1, 0]), np.array([x + 0.5, h]), np.array([x + 0.5, -h])
    for a, b in ((A, C), (B, C), (A, D), (B, D)): ax.plot([a[0], b[0]], [a[1], b[1]], '-', color='#8a8a8a', lw=0.7)
    ax.plot([A[0], B[0]], [A[1], B[1]], '-', color=FR, lw=2.4, solid_capstyle='round')
    for p, q in ((A, 1), (B, 1), (C, -1), (D, -1)):
        ax.plot(*p, 'o', ms=9, mfc=UP if q > 0 else 'white', mec=UP if q > 0 else F.INK, mew=0.8, zorder=3)
    ax.annotate('', xy=(7.35, 0), xytext=(6.15, 0), arrowprops=dict(arrowstyle='->', color=F.INK, lw=0.9))
    ax.text(6.75, 0.16, 'erase the pair', ha='center', fontsize=6.5, color=F.INK)
    x = 7.75; A, B, C, D = np.array([x, 0]), np.array([x + 1, 0]), np.array([x + 0.5, h]), np.array([x + 0.5, -h])
    ax.add_patch(Polygon([A, D, B, C], fc=TILE[0], ec='#555555', lw=0.7))
    for p, q in ((A, 1), (B, 1), (C, -1), (D, -1)):
        ax.plot(*p, 'o', ms=9, mfc=UP if q > 0 else 'white', mec=UP if q > 0 else F.INK, mew=0.8, zorder=3)
    ax.text(5.0, -1.2, 'a parallel pair is shared\nby two triangles', ha='center', va='top', fontsize=6.5, color=F.INK)
    ax.text(8.25, -1.2, 'one lozenge; kept bonds\njoin antiparallel spins', ha='center', va='top', fontsize=6.5, color=F.INK)
    ax.set_xlim(-0.6, 9.9); ax.set_ylim(-1.75, 1.15); ax.set_aspect('equal'); ax.axis('off')


def main():
    S = pickle.load(open(os.path.join(LZ, 'data/paper/structs_L36.pkl'), 'rb')); S8 = pickle.load(open(os.path.join(LZ, 'data/paper/structs_v8.pkl'), 'rb'))
    def til(k):
        if k in S8: T = Tiling(S8[k]['L']); T.removed = set(S8[k]['removed'])
        else: T = Tiling(36); T.removed = S[k]
        return T
    fig = plt.figure(figsize=(F.W2, 6.3)); gs = fig.add_gridspec(3, 3, height_ratios=[0.62, 1, 1], hspace=0.22, wspace=0.04)
    ax = fig.add_subplot(gs[0, :]); rule(ax); F.tag(ax, '(a)')
    cols = [('square', 'Ising: stripe', '0', '1/2'), ('M35', 'Ising: five-sublattice ↑↑↑↓↓', '1/5', '2/5'), ('dice', 'Ising: ↑↑↓  (√3×√3)', '1/3', '1/3')]
    names = {'square': 'square', 'M35': '3/5', 'dice': 'dice'}
    for j, (k, ising, mI, nu) in enumerate(cols):
        T = til(k); s = spins(T)
        a1 = fig.add_subplot(gs[1, j]); panel(a1, T, s, 'ising'); a1.set_title(f'{ising}\nmagnetization {mI},  ↓ density {nu}', fontsize=7.2, color=F.INK, pad=3)
        a2 = fig.add_subplot(gs[2, j]); panel(a2, T, s, 'tiling'); a2.set_title(f'{names[k]} tiling,  M/M$_{{dice}}$ = {["0", "3/5", "1"][j]}', fontsize=7.2, color=F.INK, pad=3)
        if j == 0: F.tag(a1, '(b)'); F.tag(a2, '(c)')
    fig.legend(handles=[Line2D([], [], marker='o', ls='', ms=6, mfc=UP, mec=UP, label='spin ↑ = sublattice A'),
                        Line2D([], [], marker='o', ls='', ms=6, mfc='white', mec=F.INK, label='spin ↓ = sublattice B (lattice-gas particle)'),
                        Line2D([], [], color=FR, lw=2.2, label='parallel pair (frustrated bond, erased)'),
                        Line2D([], [], color='#555555', lw=0.7, label='antiparallel pair (kept bond); number = coordination z')],
               loc='lower center', ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 0.035), handletextpad=0.5, columnspacing=1.5)
    F.save(fig, 'figS_mapping')


if __name__ == '__main__':
    main()
