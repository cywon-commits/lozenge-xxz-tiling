# Usage (repository root): python scripts/s4_a8_predict.py   -> data/stage4/a8_predictions.json
"""A8 predictions: lowest structure versus h || z for Delta < 1 from the first-order rotor
   g_T = e_T + x e_perp - x K c^2 - m h c - (chi/2) h^2 (1 - c^2),  c = min[1, m h/(2|x|K + chi h^2)]   (square: c = 0),
with e_T, K from data/stage3/K_table.json (Delta = 1 QMC) and chi = 0.065. Also the rotor threshold h_- of each crystal and
m/m_L of the 3/5 crystal inside its predicted window."""
import os, json, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
T = json.load(open(os.path.join(ROOT, 'data/stage3/K_table.json')))['table']; CHI = 0.065; NAMES = ['square', '1/3', '1/2', '3/5', 'dice']


def cg(n, x, h):
    t = T[n]; m = t['m']; K = t['K_raw']; e0 = t['e0']; ep = (e0 + K) / 3
    if m == 0: return np.zeros_like(h), e0 + x * ep - 0.5 * CHI * h * h
    c = np.minimum(1, m * h / (2 * abs(x) * K + CHI * h * h))
    return c, e0 + x * ep - x * K * c * c - m * h * c - 0.5 * CHI * h * h * (1 - c * c)


out = {}
hs = np.linspace(0.01, 0.6, 5901)
for D in (0.99, 0.97, 0.95, 0.94, 0.93, 0.92, 0.91, 0.90):
    x = D - 1; G = np.array([cg(n, x, hs)[1] for n in NAMES]); w = G.argmin(0); seq = []
    for i in range(len(hs)):
        if not seq or seq[-1][0] != NAMES[w[i]]: seq.append([NAMES[w[i]], float(hs[i])])
    hm = {}
    for n in ('3/5', 'dice'):
        m = T[n]['m']; d = m * m - 8 * CHI * abs(x) * T[n]['K_raw']; hm[n] = float((m - np.sqrt(d)) / (2 * CHI)) if d > 0 else None
    win = [s[1] for s in seq if s[0] in ('3/5', 'dice')]
    mid = np.array([0.5 * (win[0] + win[1])]) if len(win) == 2 else None
    mm = None
    if mid is not None:
        c = cg('3/5', x, mid)[0][0]; mm = float(c + CHI * mid[0] * (1 - c * c) / T['3/5']['m'])
    out[str(D)] = dict(sequence=seq, h_minus=hm, m35_over_mL_mid_window=mm)
    print(D, ' -> '.join(f'{n}@{h:.3f}' for n, h in seq[1:]), ' h-:', {k: (round(v, 3) if v else None) for k, v in hm.items()}, ' m(3/5)/m_L mid-window:', None if mm is None else round(mm, 3))
json.dump(out, open(os.path.join(ROOT, 'data/stage4/a8_predictions.json'), 'w'), indent=1)
