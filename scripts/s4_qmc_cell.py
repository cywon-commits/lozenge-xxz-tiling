"""QMC (SSE) on k x k copies of a supercell given in a JSON file {cell, tiling} (A5 candidate checks).
field 'z' -> src/sse_xxz.py (h || z);  field 'x' -> src/sse_xyz.py (h perp z).  Appends one JSON line.
usage: python s4_qmc_cell.py <cell.json> <k> <Delta> <beta> <h> <ntherm> <nmeas> <seed> <field z|x> <out.jsonl>"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "src"))
import sys, json, time, subprocess, numpy as np
from common import signs
from cellgraph import cell_graph
a = sys.argv[1:]; f, k, D, beta, h, nt, nm, sd, field, out = a[0], int(a[1]), float(a[2]), float(a[3]), float(a[4]), int(a[5]), int(a[6]), int(a[7]), a[8], a[9]
S = json.load(open(f)); N, b, z = cell_graph(S['cell'], S['tiling'], k); b = np.asarray(b); assert len(b) == 2 * N
eta = signs(N, b); assert eta is not None; mL = abs(eta.sum()) / 2 / N
try: COMMIT = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], cwd=_os.path.dirname(_os.path.abspath(__file__)), capture_output=True, text=True).stdout.strip()
except Exception: COMMIT = 'unknown'
t0 = time.time()
if field == 'z':
    import sse_xxz; r = sse_xxz.run(b, N, beta, D, h, ntherm=nt, nmeas=nm, seed_=sd)
else:
    import sse_xyz; r = sse_xyz.run(b, N, beta, D, h, field='x', ntherm=nt, nmeas=nm, seed_=sd)
r.update(name=S.get('name', _os.path.basename(f)), cellfile=_os.path.basename(f), k=k, N=N, m_lieb=mL, Delta=D, beta=beta, h=h, field=field,
         ntherm=nt, nmeas=nm, seed=sd, seconds=round(time.time() - t0), commit=COMMIT)
open(out, 'a').write(json.dumps(r) + '\n'); print(json.dumps(r))
