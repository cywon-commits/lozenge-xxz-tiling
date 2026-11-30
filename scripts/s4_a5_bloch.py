"""A5 step 1: Bloch XXZ LSWT energies of all periodic structures (paper I periodic_all.json, cells <= 36, incl. the 4510 hub-free
ones, and the k1 enumeration candidates data/k1/rank_result.json, data/ce/hubfree_lswt.json (4510), data/ce/distinct.json) at Delta in DELTAS, field along the easy direction
(par branch Delta >= 1, perp branch Delta < 1).  Resumable; one JSON line per structure in data/stage4/a5_bloch_nk<nk>.jsonl.
usage: python scripts/s4_a5_bloch.py [nk] [workers] [only_keys_file]"""
import os, sys, json, multiprocessing as mp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import bloch_xxz as BX
DELTAS = [0.0, 0.5, 0.9, 0.95, 1.0, 1.05, 1.1, 1.5, 2.0, 4.0]
NK = int(sys.argv[1]) if len(sys.argv) > 1 else 12; W = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ONLY = set(json.load(open(sys.argv[3]))) if len(sys.argv) > 3 else None
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'stage4', f'a5_bloch_nk{NK}.jsonl')


def items():
    A = json.load(open(BX.REPO + '/data/periodic_all.json'))
    for i, r in enumerate(A): yield f'P{i}', 'periodic_all', r
    K = json.load(open(BX.REPO + '/data/k1/rank_result.json'))['candidates']
    for i, r in enumerate(K): yield f'K{i}', 'k1', r
    H = json.load(open(BX.REPO + '/data/ce/hubfree_lswt.json'))            # the 4510 hub-free structures of paper I
    for i, r in enumerate(H): yield f'H{i}', 'hubfree4510', r
    Dd = json.load(open(BX.REPO + '/data/ce/distinct.json'))               # all distinct structures, cells <= 36 (incl. hubs)
    for i, r in enumerate(Dd): yield f'D{i}', 'distinct36', r


def work(arg):
    uid, src, r = arg
    g = BX.prepare(r['cell'], r['tiling'])
    if g is None: return None
    e = BX.energies(g, DELTAS, nk=NK)
    return dict(uid=uid, src=src, cell=r['cell'], hist=r['hist'], m=g['m'], N=g['N'], hub=('6' in r['hist']), e={str(d): v for d, v in e.items()})


if __name__ == '__main__':
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT): done.add(json.loads(l)['uid'])
    todo = [x for x in items() if x[0] not in done and (ONLY is None or x[0] in ONLY)]
    print(f'{len(todo)} structures to do (nk={NK})', flush=True)
    with mp.Pool(W) as pool, open(OUT, 'a') as f:
        for i, res in enumerate(pool.imap_unordered(work, todo, chunksize=8)):
            if res: f.write(json.dumps(res) + '\n')
            if i % 500 == 0: f.flush(); print(i, flush=True)
