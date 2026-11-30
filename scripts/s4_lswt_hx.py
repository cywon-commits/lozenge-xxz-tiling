# Usage (from the repository root, LOZENGE_REPO set): python scripts/s4_lswt_hx.py
"""LSWT (Holstein-Primakoff about the collinear ferrimagnet polarized along the field z') for H = sum[Sz'Sz' + a(S+S- + h.c.)
+ c(S+S+ + h.c.)] - h sum Sz', a = (1+Delta)/4, c = (Delta-1)/4 (field perpendicular to the anisotropy axis).
Quadratic boson form: number D_i = S z_i +- h (majority/minority), hopping 2Sc on bonds (from the pair term), anomalous 2Sa (from flip-flop).
Ground-state moment deficit per site = [sum_maj <n> - sum_min <n>]/N  (zero for Delta = 1: number difference conserved)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from structs import load_cell
def deficit(N, b, z, eta, Delta, h, S=0.5):
    maj = np.sign(eta.sum()); up = (eta == maj)
    a, c = (1 + Delta) / 4, (Delta - 1) / 4
    Adj = np.zeros((N, N)); Adj[b[:, 0], b[:, 1]] = 1; Adj[b[:, 1], b[:, 0]] = 1
    A = np.diag(S * z + np.where(up, h, -h)) + 2 * S * c * Adj
    B = 2 * S * a * Adj
    M = np.block([[A, B], [B, A]])
    K = np.linalg.cholesky(M).T                     # M = K^T K
    eta2 = np.diag(np.r_[np.ones(N), -np.ones(N)])
    W = K @ eta2 @ K.T
    w, U = np.linalg.eigh(W)
    o = np.argsort(-w); w = w[o]; U = U[:, o]       # first N positive (particles)
    L = np.diag(np.abs(w))
    T = np.linalg.solve(K, U @ np.sqrt(L))           # columns: Bogoliubov modes
    # c = T Gamma ;  <c_i^dag c_i> in vacuum = sum over hole-columns of |T_{i, n}|^2 ...
    # T maps quasi (gamma, gamma^dag) -> (c, c^dag); <c^dag_i c_i> = sum_{n>N} |T[i, n]|^2
    V = T[:N, N:]
    n = (V ** 2).sum(1)
    return (n[up].sum() - n[~up].sum()) / N, np.sort(w[:N])[:3]
if __name__ == '__main__':
    for name, k in [('3/5', 5), ('3/5', 7), ('dice', 8), ('dice', 11)]:
        N, b, z, m, eta = load_cell(name, k)
        d1, w1 = deficit(N, b, z, eta, 1.0, 0.2)
        print(f'{name} N={N}  Delta=1 check: deficit {d1:.2e}, lowest modes {np.round(w1,4)}')
        for D in (0.95, 0.90, 0.97):
            row = []
            for h in (0.08, 0.12, 0.20, 0.30, 0.40):
                d, w = deficit(N, b, z, eta, D, h); row.append(d)
            row = np.array(row)
            print(f'   Delta={D}: deficit x1e5 = ' + ' '.join(f'{v*1e5:6.1f}' for v in row) + '   deficit*h/x^2 = ' + ' '.join(f'{v*hh/(1-D)**2:.4f}' for v, hh in zip(row, (0.08, 0.12, 0.2, 0.3, 0.4))))
