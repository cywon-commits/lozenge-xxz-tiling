# Usage (from the repository root): python scripts/s4_a6_predict.py
"""A6 predictions for the quasi-plateau deficit at large anisotropy (Delta = 0.8, 0.7), from the A4 data (Delta = 0.90-0.97, beta = 48).
Two forms fitted per h, both with one amplitude:
  crossover : dm = A x^2 / (x + x1(h)),  x1(h) = h m / (2K)  (no free parameter in x1; K = K_QMC from A3, m = Lieb moment)
  power law : dm = B x^p  (two parameters, fitted in log-log)
Writes data/stage4/a6_predictions.json."""
import json, collections, numpy as np
R = [json.loads(l) for l in open('data/stage4/a4_deficit_x.jsonl')] + [json.loads(l) for l in open('data/stage4/a4_deficit.jsonl')]
NN = {'3/5': 980, 'dice': 576}; K = {'3/5': 0.186, 'dice': 0.2345}; M = {'3/5': 0.1, 'dice': 1 / 6}
out = {}
for n in ('3/5', 'dice'):
    G = collections.defaultdict(list)
    for r in R:
        if r['name'] == n and r['N'] == NN[n] and r['beta'] == 48:
            G[(round(1 - r['Delta'], 3), r['h'])].append((r['m_lieb'] - r['m'][0], r['m'][1]))
    out[n] = {}
    for h in (0.08, 0.12, 0.2, 0.3, 0.4):
        xs = np.array(sorted(x for (x, hh) in G if hh == h))
        y = np.array([np.mean([a for a, _ in G[(x, h)]]) for x in xs])
        e = np.array([np.sqrt(sum(b * b for _, b in G[(x, h)])) / len(G[(x, h)]) for x in xs])
        x1 = h * M[n] / (2 * K[n]); g = xs ** 2 / (xs + x1)
        A = np.sum(g * y / e ** 2) / np.sum(g * g / e ** 2); chi_c = float(np.sum(((y - A * g) / e) ** 2))
        p = np.polyfit(np.log(xs), np.log(y), 1, w=y / e); yp = np.exp(np.polyval(p, np.log(xs))); chi_p = float(np.sum(((y - yp) / e) ** 2))
        pred = {}
        for x in (0.2, 0.3):
            pred[f'{x}'] = dict(crossover=float(A * x ** 2 / (x + x1)), power=float(np.exp(np.polyval(p, np.log(x)))))
        lc = float(np.log(pred['0.3']['crossover'] / pred['0.2']['crossover']) / np.log(1.5))
        out[n][f'{h}'] = dict(x_fit=xs.tolist(), x1=x1, A=float(A), chi2_crossover=chi_c, p=float(p[0]), chi2_power=chi_p,
                              pred=pred, local_exp_0p2_0p3_crossover=lc)
        print(f'{n:5s} h={h:.2f}  x1={x1:.3f}  chi2 crossover {chi_c:5.1f}  power p={p[0]:.2f} chi2 {chi_p:5.1f}   '
              + '  '.join(f'x={x}: {v["crossover"]*1e5:6.1f} vs {v["power"]*1e5:6.1f}' for x, v in pred.items())
              + f'   local exponent 0.2-0.3: {lc:.2f} vs {p[0]:.2f}  (x1e5)')
json.dump(out, open('data/stage4/a6_predictions.json', 'w'), indent=1)
