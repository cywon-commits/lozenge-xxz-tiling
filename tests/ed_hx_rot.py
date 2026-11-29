"""Exact finite-T reference for the transverse-field XXZ model, H = sum_<ij> [SxSx + SySy + Delta SzSz] - h sum_i Sx_i.
Built directly in the original basis (no rotation).  Also checks the sign structure of the rotated-frame representation:
spectrum with the pair term (Delta-1)/4 (S+S+ + h.c.) replaced by -(Delta-1)/4(...) must be identical (pair count even)."""
import numpy as np
sx = np.array([[0, .5], [.5, 0]]); sy = np.array([[0, -.5j], [.5j, 0]]); sz = np.diag([.5, -.5]); sp_ = np.array([[0, 1.], [0, 0]]); sm = sp_.T
def op(o, i, N):
    m = np.array([[1.]])
    for k in range(N): m = np.kron(m, o if k == i else np.eye(2))
    return m
def ham(N, bonds, D, h):
    H = np.zeros((2 ** N, 2 ** N), complex)
    for i, j in bonds:
        H += op(sx, i, N) @ op(sx, j, N) + op(sy, i, N) @ op(sy, j, N) + D * op(sz, i, N) @ op(sz, j, N)
    for i in range(N): H -= h * op(sx, i, N)
    return H
def rotated(N, bonds, D, h, pair_sign=1):
    """rotated frame: z' = field axis.  H = sum [Sz'Sz' + (1+D)/4 (S+S- + h.c.) + pair_sign (D-1)/4 (S+S+ + h.c.)] - h sum Sz'"""
    H = np.zeros((2 ** N, 2 ** N))
    for i, j in bonds:
        H += op(sz, i, N) @ op(sz, j, N)
        H += (1 + D) / 4 * (op(sp_, i, N) @ op(sm, j, N) + op(sm, i, N) @ op(sp_, j, N))
        H += pair_sign * (D - 1) / 4 * (op(sp_, i, N) @ op(sp_, j, N) + op(sm, i, N) @ op(sm, j, N))
    for i in range(N): H -= h * op(sz, i, N)
    return H
def thermal(N, bonds, D, h, beta):
    """per-site E, m_x (field direction), Ezz (original sum SzSz), m_z^2, |m_z| moments from the original-basis H"""
    H = ham(N, bonds, D, h); w, v = np.linalg.eigh(H); p = np.exp(-beta * (w - w.min())); p /= p.sum()
    Mx = sum(op(sx, i, N) for i in range(N)); Mz = sum(op(sz, i, N) for i in range(N))
    ZZ = sum(op(sz, i, N) @ op(sz, j, N) for i, j in bonds)
    ev = lambda A: float(np.real(np.einsum('k,ik,ij,jk->', p, v.conj(), A, v)))
    return dict(E=float(p @ w) / N, mx=ev(Mx) / N, Ezz=ev(ZZ) / N, mz2=ev(Mz @ Mz) / N ** 2)
if __name__ == '__main__':
    for N in (4, 6):
        ring = [(i, (i + 1) % N) for i in range(N)]
        for D in (0.5, 0.95, 1.05, 1.5):
            for h in (0.0, 0.3):
                Hr = rotated(N, ring, D, h); w1 = np.linalg.eigvalsh(Hr); w2 = np.linalg.eigvalsh(rotated(N, ring, D, h, -1))
                w0 = np.linalg.eigvalsh(ham(N, ring, D, h))
                # sublattice rotation on odd sites: S+- -> -S+-, exchange coefficient becomes -(1+D)/4, pair -(D-1)/4
                print(f'N={N} D={D} h={h}: |spec(rot) - spec(orig)| = {np.abs(w1 - w0).max():.1e}   |spec(pair sign flipped) - spec| = {np.abs(w2 - w1).max():.1e}')
