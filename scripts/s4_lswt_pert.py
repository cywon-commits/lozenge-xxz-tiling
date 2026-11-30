# Usage (from the repository root, LOZENGE_REPO set): python scripts/s4_lswt_pert.py   (about 30 min)
"""Origin of the quasi-plateau deficit in LSWT (field perpendicular to the anisotropy axis, Delta < 1).
(1) Second-order perturbation in c = (Delta-1)/4 about the Heisenberg LSWT: the U(1)-breaking hopping creates pairs of like magnons.
    Acoustic pairs (Delta S = -2) lower the moment, optical pairs (+2) raise it. F_bulk = F_ac - F_k0 - F_op (k = 0 rotor mode removed); F_bulk*h ~ const.
(2) R = exact LSWT deficit / [(x/4)^2 F_bulk]: R ~ 1 only for x <~ 0.01-0.02, then falls (non-perturbative saturation = crossover).
(3) Deficit vs h up to the LSWT upper edge: sign change near the plateau centre (dice: exactly odd about h = 0.75)."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from structs import load_cell
from s4_lswt_hx import deficit
def bog(M,N):
    K=np.linalg.cholesky(M).T
    W=K@np.diag(np.r_[np.ones(N),-np.ones(N)])@K.T
    w,U=np.linalg.eigh(W); o=np.r_[np.argsort(-w)[:N],np.argsort(w)[:N]]; w=w[o]; U=U[:,o]
    T=np.linalg.solve(K,U@np.sqrt(np.diag(np.abs(w)))); return w[:N],T
def per_mode(N,b,z,eta,h,S=0.5):
    """Heisenberg (Delta=1) LSWT about the collinear state along the field; second-order <n_m> per unit c^2
    from the U(1)-breaking hopping 2S c (a_i^dag b_j + h.c.), c = (Delta-1)/4. Returns w, <n_m>/N, acoustic mask."""
    maj=np.sign(eta.sum()); up=(eta==maj)
    Adj=np.zeros((N,N)); Adj[b[:,0],b[:,1]]=1; Adj[b[:,1],b[:,0]]=1
    A0=np.diag(S*z+np.where(up,h,-h)); B=2*S*0.5*Adj
    w,T=bog(np.block([[A0,B],[B,A0]]),N)
    u=T[:N,:N]; v=T[N:,:N]
    q=np.sign(((u[up]**2).sum(0)-(u[~up]**2).sum(0))-((v[up]**2).sum(0)-(v[~up]**2).sum(0)))
    Av=2*S*Adj; Mv=np.block([[Av,0*Av],[0*Av,Av]])
    Wan=(T.T@Mv@T)[:N,N:]; E=w[:,None]+w[None,:]
    nm=(Wan**2/E**2).sum(1)/N
    return w,nm,q==q[np.argmin(w)]
if __name__ == '__main__':
    out = {}
    for name, k in [('3/5', 7), ('dice', 8)]:
        N, b, z, m, eta = load_cell(name, k); out[name] = {'N': N, 'pert': {}, 'scan': {}}
        print(f'== {name} N={N}: R = exact / [(x/4)^2 F_bulk];  x = 0.005 0.01 0.02 0.05 0.1 0.2')
        for h in (0.05, 0.08, 0.12, 0.2, 0.3, 0.4):
            w, nm, ac = per_mode(N, b, z, eta, h)
            i0 = np.argmin(np.where(ac, w, 9)); Fac = nm[ac].sum(); Fk0 = nm[i0]; Fop = nm[~ac].sum(); Fb = Fac - Fk0 - Fop
            R = [deficit(N, b, z, eta, 1 - x, h)[0] / ((x / 4) ** 2 * Fb) for x in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)]
            out[name]['pert'][h] = dict(F_ac=Fac, F_k0=Fk0, F_op=Fop, F_bulk=Fb, R=R)
            print(f'  h={h:.2f}  F_bulk*h {Fb*h:6.3f}  k0 share {Fk0/Fac:.2f}  F_op/F_ac {Fop/Fac:.2f} | R ' + ' '.join(f'{r:6.3f}' for r in R))
    for name, k, hs in [('3/5', 5, np.arange(0.3, 0.86, 0.05)), ('dice', 8, np.arange(0.4, 1.45, 0.1))]:
        N, b, z, m, eta = load_cell(name, k)
        for D in (0.9, 0.8):
            row = []
            for h in hs:
                try: row.append((float(h), float(deficit(N, b, z, eta, D, h)[0])))
                except np.linalg.LinAlgError: break
            out[name]['scan'][D] = {'N': N, 'h_deficit': row}
            print(name, N, D, '  '.join(f'{h:.2f}:{d*1e5:7.1f}' for h, d in row))
    json.dump(out, open('data/stage4/a6_lswt_pert.json', 'w'), indent=1)
