# Usage (from the repository root): python scripts/s5_figures.py   -> figures/fig1..fig5 (.pdf, .png)
"""Stage 5: manuscript figures, one claim per figure, from the stage-4 data (A1-A6).
Fig 1  hard-direction field: the plateau opens at the rotor threshold h_- (h || z, Delta < 1 and h perp z, Delta > 1 are one formula)
Fig 2  h || z on both sides of Delta = 1: field along the easy axis keeps the staircase, field along the hard axis removes the dilute steps
Fig 3  one rule for the step shift: delta h = x * (Delta e_d / Delta m), e_d along the moment
Fig 4  the hull skeleton (square, 1/3, 3/5, dice) survives Delta = 0 .. 4 (spin-wave Bloch hull, 32641 structures)
Fig 5  quasi-plateau deficit (field in the easy plane): bulk, x^2 -> x crossover, sign change near h2/2
Numbers that come from tables in docs/STATUS_KO.md (T -> 0 extrapolations, hull widths) are written in place with their section."""
import os, json, collections, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); D4 = os.path.join(ROOT, 'data/stage4')
OUT = os.path.join(ROOT, 'figures'); os.makedirs(OUT, exist_ok=True)
KT = json.load(open(os.path.join(ROOT, 'data/stage3/K_table.json')))['table']; CHI = 0.065
# categorical order (validated: scripts in the dataviz palette, adjacent CVD dE >= 11.8); identity also carried by marker shape
C1, C2, C3, C4, C5, C6, C7, C8 = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
INK, INK2, GRID = '#1a1a1a', '#6b6b6b', '#e3e3e3'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.labelsize': 8.5, 'axes.titlesize': 8.5,
                     'legend.fontsize': 7, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'axes.linewidth': 0.6,
                     'axes.edgecolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.direction': 'in', 'ytick.direction': 'in',
                     'lines.linewidth': 1.4, 'lines.markersize': 4, 'legend.frameon': False, 'savefig.dpi': 300,
                     'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})
W1, W2 = 3.4, 7.0   # PRB column widths (inch)


def jl(f): return [json.loads(l) for l in open(os.path.join(D4, f))]
def tag(ax, s): ax.text(-0.02, 1.02, s, transform=ax.transAxes, ha='right', va='bottom', fontweight='bold', fontsize=9, color=INK)
def save(fig, name):
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight'); fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight')
    plt.close(fig); print('wrote', name)


def rotor(name, x, h):
    """tilted-moment state of the effective rotor (field along the hard direction): m/m_L and n_z^2 = 1 - c^2"""
    mL = KT[name]['m']; K = KT[name]['K_raw']; c = np.minimum(1.0, mL * h / (2 * x * K + CHI * h * h))
    return (mL * c + CHI * h * (1 - c * c)) / mL, 1 - c * c


def hminus(name, x):
    mL = KT[name]['m']; K = KT[name]['K_raw']; return (mL - np.sqrt(mL * mL - 8 * CHI * x * K)) / (2 * CHI)


# ---------------------------------------------------------------- Fig 1
def fig1():
    a1 = json.load(open(os.path.join(D4, 'a1_summary.json'))); a4 = json.load(open(os.path.join(D4, 'a4_summary.json')))
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2), gridspec_kw=dict(wspace=0.38))
    hh = np.linspace(0.005, 0.4, 400)
    # (a) m/m_L: h || z at Delta = 0.95, 0.97, 0.99 (A1, large cells) and h perp z at Delta = 1.05 (A4)
    ax = axs[0]
    cols = {0.99: '#84b9f3', 0.97: '#257de0', 0.95: '#0f4a96'}
    for D, c in cols.items():
        r = a1[f'{D}_48.0_3/5_7']; mL = r['m_L']
        h = np.array([q[0] for q in r['rows']]); m = np.array([q[1][0] for q in r['rows']]) / mL
        ax.plot(h, m, 'o', color=c, ms=3, mec='white', mew=0.4, zorder=3)
        ax.plot(hh, rotor('3/5', 1 - D, hh)[0], '-', color=c, lw=1.1)
        ax.text(*{0.99: (0.042, 0.90), 0.97: (0.104, 0.66), 0.95: (0.20, 0.50)}[D], f'Δ = {D}' if D == 0.95 else f'{D}', color=c, fontsize=6.8)
    r = a4['3/5_1.05_48.0']; h = np.array(r['h']); m = np.array([q[0] for q in r['m']])
    ax.plot(h, m, 's', mfc='none', mec=C2, ms=4.2, mew=0.9, zorder=4)
    ax.set_xlim(0, 0.4); ax.set_ylim(0, 1.05); ax.set_xlabel('h (J)'); ax.set_ylabel('m / m$_L$')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=cols[0.95], ms=3.5, label='h ∥ z, Δ < 1'),
                       Line2D([], [], marker='s', ls='', mfc='none', mec=C2, ms=4, label='h ⊥ z, Δ = 1.05'),
                       Line2D([], [], color=INK2, lw=1.1, label='rotor')], loc='lower right', bbox_to_anchor=(1.03, 0.04), handlelength=1.2, fontsize=6.3)
    ax.set_title('3/5 crystal', loc='left', color=INK2)
    tag(ax, '(a)')
    # (b) Z2 order: n_z^2 proxy (e_perp - e_D)/K at Delta = 1.05, h perp z
    ax = axs[1]
    for name, c, mk in (('3/5', C2, 's'), ('dice', C7, 'D')):
        r = a4[f'{name}_1.05_48.0']; h = np.array(r['h']); eD = np.array([q[0] for q in r['eD']]); ee = np.array([q[1] for q in r['eD']])
        K = KT[name]['K_raw']; nz = (eD[-1] - eD) / K
        ax.errorbar(h, nz, ee / K, fmt=mk, color=c, ms=3.6, mec='white', mew=0.4, elinewidth=0.6, capsize=0, zorder=3)
        ax.plot(hh, rotor(name, 0.05, hh)[1], '-', color=c, lw=1.1)
        hm = a4[f'{name}_1.05_hminus_T0']; ax.axvline(hm, color=c, lw=0.7, ls=':')
        ax.text(hm + 0.008, 0.80 if name == '3/5' else 0.93, f'{name}: h$_-$ = {hm:.3f}', color=c, fontsize=6.5)
    ax.set_xlim(0, 0.4); ax.set_ylim(-0.05, 1.05); ax.set_xlabel('h (J)'); ax.set_ylabel(r'$n_z^2 = (e_\perp - e_D)/K$')
    ax.set_title('h ⊥ z, Δ = 1.05', loc='left', color=INK2)
    tag(ax, '(b)')
    # (c) QMC h_- (m = 0.99 m_L, T -> 0) vs the same 99% point of the rotor.  h || z, Delta < 1: docs/STATUS_KO.md A1 'h- T -> 0' table;
    #     h perp z, Delta > 1: a7_summary.json (A4 Delta = 1.05 re-analysed with A7; 3/5 Delta = 1.10 has beta = 48 only)
    ax = axs[2]
    def rot99(n, x):
        hh_ = np.linspace(1e-3, 1.2, 24000); return hh_[np.argmax(rotor(n, x, hh_)[0] >= 0.99)]
    pts = [('1/2', 0.99, 0.0411), ('1/2', 0.97, 0.1322), ('1/2', 0.95, 0.250), ('1/3', 0.99, 0.0588), ('1/3', 0.97, 0.205),
           ('3/5', 0.99, 0.0403), ('3/5', 0.97, 0.1216), ('dice', 0.99, 0.0301), ('dice', 0.97, 0.0961)]
    sty = {'1/2': (C3, '^'), '1/3': (C1, 'v'), '3/5': (C2, 's'), 'dice': (C7, 'D')}
    for n, D, hm in pts:
        c, mk = sty[n]; ax.plot(rot99(n, 1 - D), hm, mk, color=c, ms=4, mec='white', mew=0.4)
    A7 = json.load(open(os.path.join(D4, 'a7_summary.json')))
    for k, v in A7.items():
        n, D = k.split('_'); c, mk = sty[n]; y = v['h99_T0'] if v.get('h99_T0') else v['h99_b48']
        ax.plot(v['rot99'], y, mk, mfc='none', mec=c, ms=5, mew=1.0)
    t = np.array([0.02, 0.7]); ax.plot(t, t, '-', color=INK2, lw=0.8); ax.fill_between(t, 0.9 * t, 1.1 * t, color=GRID, lw=0, zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.025, 0.6); ax.set_ylim(0.025, 0.6); ax.set_aspect('equal')
    tk = [0.03, 0.1, 0.3]; ax.set_xticks(tk); ax.set_xticklabels([f'{v:g}' for v in tk]); ax.set_yticks(tk); ax.set_yticklabels([f'{v:g}' for v in tk]); ax.minorticks_off()
    ax.set_xlabel('rotor h$_-$ (m = 0.99 m$_L$)'); ax.set_ylabel('QMC h$_-$ (T → 0)')
    ax.legend(handles=[Line2D([], [], marker=sty[n][1], ls='', color=sty[n][0], ms=4, label=n) for n in sty]
              + [Line2D([], [], marker='s', ls='', mfc='none', mec=INK2, ms=4.5, label='h ⊥ z, Δ > 1'),
                 plt.Rectangle((0, 0), 1, 1, color=GRID, label='±10%')],
              loc='lower right', handletextpad=0.3, borderaxespad=0.1, fontsize=6.3)
    tag(ax, '(c)')
    save(fig, 'fig5_hard_direction')


# ---------------------------------------------------------------- Fig 2
def hull_steps_A2():
    """lower hull of e0 = E + h|m| per Delta from the A2 easy-axis runs (h || z, Delta > 1); returns {Delta: [(h_lo, h_hi, name)]}"""
    G = collections.defaultdict(list)
    for r in jl('a2_ezz.jsonl'): G[(r['Delta'], r['name'])].append((r['E'][0] + r['h'] * abs(r['m'][0]), r['m_lieb']))
    out = {}
    for D in sorted({k[0] for k in G}):
        pts = sorted((v[0][1], np.mean([a for a, _ in v]), n) for (DD, n), v in G.items() if DD == D)
        H = []
        for p in pts:
            while len(H) >= 2 and (H[-1][1] - H[-2][1]) * (p[0] - H[-2][0]) >= (p[1] - H[-2][1]) * (H[-1][0] - H[-2][0]): H.pop()
            H.append(p)
        hs = [0.0] + [(H[i + 1][1] - H[i][1]) / (H[i + 1][0] - H[i][0]) for i in range(len(H) - 1)] + [0.36]
        out[D] = [(hs[i], hs[i + 1], H[i][2]) for i in range(len(H))]
    return out


def fig2():
    COL = {'square': C1, 'dilute': C3, '1/3': C4, '3/5': C2, 'dice': C7, 'unc': '#bdbdbd'}
    def group(n):
        if n in ('square', '3/5', 'dice', '1/3'): return n
        if n in ('1/2', '2/3'): return 'unc'
        return 'dilute'
    A2 = hull_steps_A2()
    rows = [(D, A2[D]) for D in sorted(A2, reverse=True)]
    # Delta = 1: reference QMC path (paper I); Delta < 1: A1 tables in docs/STATUS_KO.md
    rows += [(1.0, [(0, 0.031, 'square'), (0.031, 0.119, '1/11'), (0.119, 0.132, '1/9'), (0.132, 0.151, '1/4'), (0.151, 0.173, '1/3'),
                    (0.173, 0.268, '3/5'), (0.268, 0.36, 'dice')]),
             (0.99, [(0, 0.132, 'square'), (0.132, 0.161, '1/11'), (0.161, 0.265, '3/5'), (0.265, 0.36, 'dice')]),
             (0.97, [(0, 0.200, 'square'), (0.200, 0.2745, '3/5'), (0.2745, 0.36, 'dice')]),
             (0.95, [(0, 0.237, 'square'), (0.237, 0.283, '3/5'), (0.283, 0.36, 'dice')]),
             (0.93, [(0, 0.2772, 'square'), (0.2772, 0.2923, '3/5'), (0.2923, 0.36, 'dice')]),      # A8 (3/5 tilted, no plateau)
             (0.90, [(0, 0.3252, 'square'), (0.3252, 0.36, 'dice')])]                               # A8 (triple point within error)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[2.2, 1], wspace=0.22))
    ax = axs[0]
    for i, (D, segs) in enumerate(rows):
        y = -i - (0.5 if D < 1 else 0) - (0.25 if D == 1 else 0)
        for a, b, n in segs:
            g = group(n); c = COL[g]
            ax.barh(y, b - a - 0.0015, left=a + 0.00075, height=0.66, color=c, alpha=0.85 if g != 'dilute' else 0.6, lw=0,
                    hatch='////' if g == 'unc' else None, edgecolor='white' if g == 'unc' else None)
            lab = {'square': 'square', '3/5': '3/5', 'dice': 'dice', '1/3': '1/3'}.get(g, '')
            if g == 'unc': lab = n
            if lab and b - a > (0.035 if g == 'square' else 0.014): ax.text((a + b) / 2, y, lab, ha='center', va='center', fontsize=6.2, color='white' if g in ('square', 'dice') else INK)
        ax.text(-0.004, y, f'{D:g}', ha='right', va='center', fontsize=7, color=INK)
    ax.text(-0.004, 0.75, 'Δ', ha='right', va='center', fontsize=7.5, color=INK)
    for y0, y1, t in ((-3.3, 0.3, 'easy axis'), (-9.8, -5.15, 'easy plane')):
        ax.plot([-0.027, -0.027], [y0, y1], '-', color=INK2, lw=0.7, clip_on=False)
        ax.text(-0.031, (y0 + y1) / 2, t, rotation=90, ha='right', va='center', fontsize=6.8, color=INK, clip_on=False)
    ax.set_yticks([]); ax.set_xlim(0, 0.36); ax.set_ylim(-10.0, 0.9); ax.set_xlabel('h (J),  h ∥ z')
    for sp in ('left',): ax.spines[sp].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL['dilute'], alpha=0.6, label='dilute (m < 1/3)'),
                       plt.Rectangle((0, 0), 1, 1, fc=COL['unc'], hatch='////', ec='white', label='hull vertex uncertain')],
              loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=6.5)
    tag(ax, '(a)')
    ax = axs[1]
    # first field leaving the square state
    sx_p = np.sqrt([0, 0.01, 0.03, 0.05, 0.07, 0.10]); h_p = np.array([0.031, 0.134, 0.200, 0.237, 0.2772, 0.3252])
    first = {D: A2[D][0][1] for D in A2}
    sx_a = np.sqrt([D - 1 for D in sorted(first)]); h_a = np.array([first[D] for D in sorted(first)])
    p = np.polyfit(sx_p, h_p, 1); t = np.linspace(0, 0.52, 50)
    ax.plot(t[t < 0.34], np.polyval(p, t[t < 0.34]), '-', color=C1, lw=0.9)
    ax.plot(sx_p, h_p, 'o', color=C1, ms=4.5, mec='white', mew=0.5, label='Δ ≤ 1 (h ∥ hard axis)')
    ax.plot(sx_a, h_a, 'v', color=C2, ms=5, mec='white', mew=0.5, label='Δ > 1 (h ∥ easy axis)')
    ax.text(0.03, 0.33, f'{p[1]:.3f} + {p[0]:.2f}√|x|', fontsize=6.8, color=C1)
    ax.set_xlabel('√|x|'); ax.set_ylabel('first field leaving square (J)'); ax.set_xlim(0, 0.52); ax.set_ylim(0, 0.36)
    ax.legend(loc='center right', bbox_to_anchor=(1.02, 0.30), fontsize=6.5)
    tag(ax, '(b)')
    fig.subplots_adjust(left=0.1)
    save(fig, 'fig2_field_direction_sequence')


# ---------------------------------------------------------------- Fig 3
def fig3():
    fig, ax = plt.subplots(figsize=(W1, 2.5))
    h0 = 0.261; s_par, s_perp = -0.40, 0.33
    x = np.linspace(-0.06, 0.27, 50)
    ax.plot(x, h0 + s_par * x, '-', color=C1, lw=1.1); ax.plot(x, h0 + s_perp * x, '-', color=C2, lw=1.1)
    # moment along the anisotropy axis: A1 (Delta < 1, h || z) and A2 (Delta > 1, h || z; upper end of the 3/5 hull window)
    pa = [(-0.01, 0.265), (-0.03, 0.2745), (-0.05, 0.283)]; pb = [(0.02, 0.254), (0.05, 0.240), (0.10, 0.228), (0.25, 0.194)]
    ax.plot(*zip(*pa), 'o', color=C1, ms=4.5, mec='white', mew=0.5); ax.plot(*zip(*pb), 'v', color=C1, ms=5, mec='white', mew=0.5)
    # moment perpendicular to the axis: A4 (h perp z)
    pc = [(-0.05, 0.2446), (0.05, 0.2799)]
    ax.plot(*zip(*pc), 's', color=C2, ms=4.5, mec='white', mew=0.5)
    ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    ax.text(-0.055, 0.302, 'moment ∥ axis:\nslope s$_∥$ = Δe$_∥$/Δm = −0.40', color=C1, fontsize=6.8, va='top')
    ax.text(0.12, 0.31, 'moment ⊥ axis:\nslope s$_⊥$ = +0.33', color=C2, fontsize=6.8, va='top')
    ax.text(0.27, 0.185, 'sum rule s$_∥$ + 2s$_⊥$ = h', color=INK2, fontsize=6.5, ha='right')
    ax.legend(handles=[Line2D([], [], marker='o', ls='', color=C1, ms=4, label='h ∥ z, Δ < 1'),
                       Line2D([], [], marker='v', ls='', color=C1, ms=4.5, label='h ∥ z, Δ > 1'),
                       Line2D([], [], marker='s', ls='', color=C2, ms=4, label='h ⊥ z')], loc='lower left', handletextpad=0.2)
    ax.set_xlabel('x = Δ − 1'); ax.set_ylabel('3/5 → dice step field (J)'); ax.set_xlim(-0.06, 0.27); ax.set_ylim(0.15, 0.31)
    save(fig, 'fig3_step_shift_rule')


# ---------------------------------------------------------------- Fig 4
def fig4():
    H = json.load(open(os.path.join(D4, 'a5_hull_nk24.json')))
    Ds = sorted(H, key=float); xi = {D: i for i, D in enumerate(Ds)}
    labs = ['3/5', '1/3', '1/9', '1/11', '1/5', '1/4', '1/7', '3/7*']
    sty = dict(zip(labs, [(C2, 's'), (C1, 'v'), (C3, '^'), (C6, '<'), (C7, 'D'), (C4, 'p'), (C5, 'h'), (C8, '*')]))
    fig, ax = plt.subplots(figsize=(W1, 2.6))
    for lab in labs:
        xs, ys = [], []
        for D in Ds:
            d = [v['depth'] for v in H[D]['vertices'] if v['label'] == lab and v['depth']]
            if d: xs.append(xi[D]); ys.append(max(d))
        c, mk = sty[lab]
        ax.plot(xs, ys, '-', color=c, lw=0.9, alpha=0.7); ax.plot(xs, ys, mk, color=c, ms=4.5 if mk != '*' else 7, mec='white', mew=0.4)
        vis = [(a, b) for a, b in zip(xs, ys) if b > 6e-8]
        dy = {'1/5': 1.45, '1/3': 0.95, '1/9': 0.6, '1/11': 2.0}.get(lab, 1.0)
        if vis: ax.text(vis[-1][0] + 0.18, vis[-1][1] * dy, lab, color=INK, fontsize=6.5, va='center')
    ax.set_yscale('log'); ax.set_ylim(5e-8, 6e-3)
    ax.set_xticks(range(len(Ds))); ax.set_xticklabels([f'{float(D):g}' for D in Ds])
    ax.axvspan(xi['1.0'] - 0.5, xi['1.0'] + 0.5, color=GRID, lw=0, zorder=0)
    ax.set_xlim(-0.4, len(Ds) - 0.2); ax.set_xlabel('Δ   (Δ < 1: h in easy plane;  Δ > 1: h ∥ easy axis)')
    ax.set_ylabel('hull depth below neighbour chord (J)')
    ax.text(0.02, 0.97, 'square and dice: endpoints, always on the hull', transform=ax.transAxes, fontsize=6.5, color=INK2, va='top')
    save(fig, 'fig4_hull_skeleton')


# ---------------------------------------------------------------- Fig 5
def fig5():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), gridspec_kw=dict(wspace=0.48))
    # (a) bulk: Delta = 0.95, all sizes, beta = 48, 96
    ax = axs[0]
    G = collections.defaultdict(list)
    for r in jl('a4_deficit.jsonl'):
        if r['beta'] >= 48: G[(r['name'], r['N'], r['beta'])].append((r['h'], r['m_lieb'] - r['m'][0], r['m'][1]))
    sizes = {'3/5': [320, 500, 980], 'dice': [324, 576, 1089]}
    for name, c, mk in (('3/5', C2, 's'), ('dice', C7, 'D')):
        for N in sizes[name]:
            for beta in (48.0, 96.0):
                v = sorted(G[(name, N, beta)])
                if not v: continue
                h = np.array([q[0] for q in v]); d = np.array([q[1] for q in v]); e = np.array([q[2] for q in v])
                ax.errorbar(h, d * h * 1e5, e * h * 1e5, fmt=mk, color=c, ms=2.6 + N / 600, mfc=c if beta == 48 else 'none',
                            mec=c, mew=0.6, elinewidth=0.5, capsize=0, alpha=0.85)
    ax.axhspan(1.9, 2.4, color=GRID, lw=0, zorder=0)
    ax.set_xlim(0.05, 0.42); ax.set_ylim(0, 4.2); ax.set_xlabel('h (J)'); ax.set_ylabel(r'$(m_L - m)\,h$  ($10^{-5}$ J)')
    ax.set_title('Δ = 0.95', loc='left', color=INK2)
    ax.legend(handles=[Line2D([], [], marker='s', ls='', color=C2, ms=3.5, label='3/5, N = 320–980'),
                       Line2D([], [], marker='D', ls='', color=C7, ms=3.5, label='dice, N = 324–1089'),
                       Line2D([], [], marker='o', ls='', mfc='none', mec=INK2, ms=3.5, label='open: β = 96')], loc='upper right')
    tag(ax, '(a)')
    # (b) x dependence: crossover A x^2/(x + h m/2K) (A fitted on x <= 0.10 only) vs power law; points x = 0.2, 0.3 are A6
    ax = axs[1]
    S = json.load(open(os.path.join(D4, 'a6_summary.json'))); P = json.load(open(os.path.join(D4, 'a6_predictions.json')))
    xs_all = np.array([0.03, 0.05, 0.07, 0.10, 0.2, 0.3])
    hcol = {0.08: '#0f4a96', 0.2: '#257de0', 0.4: '#84b9f3'}
    xx = np.logspace(np.log10(0.02), np.log10(0.35), 100)
    for h, c in hcol.items():
        d = np.array(S[f'dice_{h}']['d']); ax.errorbar(xs_all, d[:, 0] * 1e5, d[:, 1] * 1e5, fmt='D', color=c, ms=3.4, mec='white', mew=0.4, elinewidth=0.6, capsize=0, zorder=3)
        p = P['dice'][str(h)]; ax.plot(xx, p['A'] * xx ** 2 / (xx + p['x1']) * 1e5, '-', color=c, lw=1.1)
        ax.plot(xx, np.exp(np.log(p['pred']['0.3']['power']) + p['p'] * np.log(xx / 0.3)) * 1e5, '--', color=c, lw=0.8)
        ax.text(0.355, p['A'] * 0.3 ** 2 / (0.3 + p['x1']) * 1e5, f'h = {h}', color=c, fontsize=6.5, va='center')
    ax.axvspan(0.15, 0.35, color=GRID, lw=0, zorder=0)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(0.025, 0.5); ax.set_xlabel('|x| = 1 − Δ'); ax.set_ylabel(r'$m_L - m$  ($10^{-5}$)')
    ax.set_title('dice', loc='left', color=INK2)
    ax.set_xticks([0.05, 0.1, 0.2, 0.3]); ax.set_xticklabels(['0.05', '0.1', '0.2', '0.3']); ax.minorticks_off()
    ax.text(0.25, 0.04, 'predicted', ha='center', fontsize=6.3, color=INK2, transform=ax.get_xaxis_transform())
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1.1, label=r'$Ax^2/(x + hm/2K)$'), Line2D([], [], color=INK2, lw=0.8, ls='--', label='power law')],
              loc='upper left')
    tag(ax, '(b)')
    # (c) sign change at Delta = 0.9
    ax = axs[2]
    F = json.load(open(os.path.join(D4, 'a6_sign_fit.json')))
    G = collections.defaultdict(list)
    for r in jl('a6_sign.jsonl') + jl('a4_deficit_x.jsonl'):
        if r['Delta'] == 0.9 and r['N'] in (980, 576) and r['beta'] == 48: G[(r['name'], r['h'])].append((r['m_lieb'] - r['m'][0], r['m'][1]))
    for name, c, mk, key, h2d in (('3/5', C2, 's', '3/5_0.2_1.1', 1.24), ('dice', C7, 'D', 'dice_0.2_1.8', 2.05)):
        hs = sorted(h for (n, h) in G if n == name); d = np.array([np.mean([a for a, _ in G[(name, h)]]) for h in hs])
        e = np.array([np.sqrt(sum(b * b for _, b in G[(name, h)])) / len(G[(name, h)]) for h in hs])
        ax.errorbar(hs, d * 1e5, e * 1e5, fmt=mk, color=c, ms=3.2, mec='white', mew=0.4, elinewidth=0.6, capsize=0, zorder=3)
        f = F[key]; t = np.linspace(0.15, max(hs) + 0.05, 200)
        ax.plot(t, f['C'] * 0.01 * (1 / t - 1 / (f['h2'] - t)) * 1e5, '-', color=c, lw=1.0)
        ax.text(*{'3/5': (1.16, -24), 'dice': (1.88, -33)}[name], f'h₂ ≈ {h2d}', color=c, fontsize=6.5, ha='left' if name == '3/5' else 'right')
    ax.axhline(0, color=INK2, lw=0.6)
    ax.set_xlim(0, 1.9); ax.set_ylim(-36, 80); ax.set_xlabel('h (J)'); ax.set_ylabel(r'$m_L - m$  ($10^{-5}$)')
    ax.set_title('Δ = 0.9', loc='left', color=INK2)
    ax.text(0.68, -9, 'h* = 0.68', color=C2, fontsize=6.5, ha='right'); ax.text(1.24, 7, 'h* = 1.22', color=C7, fontsize=6.5, ha='left')
    ax.text(0.95, 55, r'$Cx^2[1/h - 1/(h_2 - h)]$', fontsize=6.8, color=INK2, ha='center')
    ax.legend(handles=[Line2D([], [], marker='s', ls='', color=C2, ms=3.5, label='3/5'), Line2D([], [], marker='D', ls='', color=C7, ms=3.5, label='dice')], loc='lower left')
    tag(ax, '(c)')
    save(fig, 'fig6_quasi_plateau_deficit')


# ---------------------------------------------------------------- Ising-limit approach (A9)
def fig_ising():
    """Easy-axis field: the staircase in the scaled field Delta*h converges to the exact Ising-limit hull (A9 + A2; Delta = 1 from paper I)."""
    S = json.load(open(os.path.join(D4, 'a9_summary.json'))); I = json.load(open(os.path.join(ROOT, 'data/stage7/ising_limit.json')))['par']
    COL = {'square': C1, 'dilute': C3, '1/3': C4, '3/5': C2, 'dice': C7, 'other': '#bdbdbd'}
    def group(n): return n if n in COL else ('other' if n in ('1/2', '2/3') else 'dilute')
    XM = 0.30
    def segs(steps):
        out = []; lo = 0.0
        for a_, b_, h in steps: out.append((lo, h, a_)); lo = h
        out.append((lo, XM, steps[-1][1])); return out
    rows = [('1', [(0, 0.031, 'square'), (0.031, 0.119, '1/11'), (0.119, 0.132, '1/9'), (0.132, 0.151, '1/4'), (0.151, 0.173, '1/3'), (0.173, 0.268, '3/5'), (0.268, XM, 'dice')])]
    for D in ('1.25', '1.5', '2.0', '3.0', '4.0', '6.0'): rows.append((f'{float(D):g}', segs(S['steps'][D]['integrated'])))
    v = I['vertices']; st = I['steps_Delta_h']; lab = [x['label'] for x in v]
    rows.append(('∞', [(0 if k == 0 else st[k - 1], st[k] if k < len(st) else XM, lab[k].rstrip('*')) for k in range(len(v))]))
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.9), gridspec_kw=dict(width_ratios=[2.0, 1], wspace=0.30))
    ax = axs[0]
    for i, (D, sg) in enumerate(rows):
        y = -i - (0.35 if D == '∞' else 0)
        for a_, b_, n in sg:
            if b_ - a_ < 1e-6: continue
            g = group(n); w = b_ - a_
            ax.barh(y, max(w - 0.0012, 0.0006), left=a_ + 0.0006, height=0.66, color=COL[g], alpha=0.85 if g != 'dilute' else 0.6, lw=0)
            t = {'square': 'square', '1/3': '1/3', '3/5': '3/5', 'dice': 'dice'}.get(g, n if g == 'other' else '')
            if t and w > (0.03 if g == 'square' else 0.015): ax.text((a_ + b_) / 2, y, t, ha='center', va='center', fontsize=6.2, color='white' if g in ('square', 'dice') else INK)
        ax.text(-0.004, y, D, ha='right', va='center', fontsize=7, color=INK)
    ax.text(-0.004, 0.75, 'Δ', ha='right', va='center', fontsize=7.5, color=INK)
    ax.text(XM + 0.004, -7.35, 'exact', ha='left', va='center', fontsize=6.5, color=INK2); ax.text(XM + 0.004, 0, 'Ref.', ha='left', va='center', fontsize=6.5, color=INK2)
    for x in (0.119, 0.214): ax.plot([x, x], [-7.8, 0.45], ':', color=INK, lw=0.6, zorder=2.5)
    ax.set_yticks([]); ax.set_xlim(0, XM); ax.set_ylim(-7.9, 0.9); ax.set_xlabel('Δ·h  (J²),  h ∥ z (easy axis)'); ax.spines['left'].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COL['dilute'], alpha=0.6, label='dilute (m < 1/3)'), plt.Rectangle((0, 0), 1, 1, color=COL['other'], label='1/2, 2/3')],
              loc='upper center', bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=6.5)
    tag(ax, '(a)')
    ax = axs[1]; t = np.linspace(0, 0.47, 100)
    for n, c, mk in (('square', C1, 'o'), ('1/3', C4, 'v'), ('3/5', C2, 's'), ('dice', C7, 'D')):
        d = S['structures'][n]; lam = np.array(d['lam']); a_ = np.array(d['a']); e = np.array(d['a_err']); w = lam <= 1 / 1.5 + 1e-9
        ax.errorbar(lam[w] ** 2, a_[w], e[w], fmt=mk, color=c, ms=3.6, mec='white', mew=0.4, elinewidth=0.6, capsize=0, zorder=3)
        ax.plot(t, d['A_exact'] + d['c2'] * t + d['c4'] * t ** 2, '-', color=c, lw=0.9)
        ax.plot(0, d['A_exact'], marker=mk, mfc='none', mec=c, ms=6, mew=1.0, zorder=4, clip_on=False)
        ax.text(0.48, d['A_exact'] + d['c2'] * 0.46 + d['c4'] * 0.46 ** 2, n, color=INK, fontsize=6.5, va='center')
    ax.set_xlim(0, 0.56); ax.set_xlabel('1/Δ²'); ax.set_ylabel(r'$-\Delta\,e_{xy}$  (J²)')
    ax.text(0.03, 0.03, 'open: exact $A_T$', transform=ax.transAxes, fontsize=6.5, color=INK2)
    tag(ax, '(b)')
    save(fig, 'fig_ising_approach')


if __name__ == '__main__':
    fig1(); fig2(); fig3(); fig4(); fig5(); fig_ising()
