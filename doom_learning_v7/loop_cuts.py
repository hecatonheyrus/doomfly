"""Which loop holds the v7 dark precursor? (2026-12-21). Written before any of these runs.

Why: the precursor stays on for 2 s after the medulla current stops (current_off.py). The wiring and the stored rates (exploratory, looked at
before writing this) suggest three loops:
  pair  the two DNg33 cells excite each other (weights 199 and 213; over 80% of each cell's excitatory drive in the state)
  cx    recurrence within the central complex (class CX -> CX), led by the compass cells EPG, PEN_a and PEN_b
  neck  brain <-> VNC, as cut on 2026-12-13 (all edges, both directions, 817,529)

Runs: start each seed (1-3) as in current_off.py's "all" runs: cholinergic LN -> LN edges cut, medulla current 12 on four types for 1 s. At 1 s the
current goes off and a set of loops is cut (efficacy 0, in memory only); 2 s more. All 7 non-empty sets of the three cuts: 21 runs, all
run, no early stopping. The first second is simulated once per seed and restored from a snapshot for each set.

Validity checks: the first second equals the stored current_off.py run; for seed 1, a restored branch with nothing cut equals the
stored run spike for spike for the remaining 2 s; edge counts match (neck 817,529; pair 2 cells).

Scoring over 2.5-3.0 s, each group on its own, on if at or above dark_cut.py's threshold: VNC + ascending 8,600, CX 10,700, DNg33 200 spikes per s.
Calls need 3/3 seeds. For a group and its own loop (DNg33: pair, CX: cx, VNC: neck):
  holds itself   on with the other two loops cut, and off with only its own loop cut
  redundant      on with the other two cut, and on with only its own cut (also held by input from elsewhere)
  held by others off with the other two cut
  unclear        anything else
Quiet sets: sets of cuts with all three groups off in 3/3 and total spikes within 5% of the stored quiet dark run (current 0). The smallest
ones are reported. If even all three cuts leave no quiet network, something else holds activity too.

Predictions (from the wiring and the 2026-12-13 cuts):
  1. DNg33 holds itself.
  2. CX holds itself.
  3. VNC is held by others: off with pair + cx cut.
  4. Cutting pair + cx is a quiet set; no single cut is.

Limits: 3 seeds, 2 s, LN -> LN edges cut, lamina bias on. "On with its loop intact" says the loop may hold it, not that it is wrong
physiologically: the compass loop is expected to hold activity in the fly. The CX cut takes all 12 or so CX cell families together. A cut is a
probe, not a model change.

Usage: python -m doom_learning_v7.loop_cuts off_dir quiet.npz outdir   (off_dir: current_off.py's outdir; quiet: medulla_dark.py cur0 run; resumes)
       python -m doom_learning_v7.loop_cuts --verdict outdir
"""
import json, os, sys, time
from itertools import combinations
from pathlib import Path
import numpy as np
from .calibration import MEDULLA_TYPES as TYPES
from .dark_cut import EDGES, PRECURSOR, rates
from .robustness import NOISE_MV, load

LOOPS, SEEDS, BINS, SWITCH, AFTER, CURRENT, NECK = ('pair', 'cx', 'neck'), (1, 2, 3), 300, 100, (250, 300), 12., 817529
SETS = ['+'.join(c) for n in (1, 2, 3) for c in combinations(LOOPS, n)]
OWN = {'DNg33': 'pair', 'CX': 'cx', 'VNC': 'neck'}


def verdict(rows):
    by = {(r['cut'], r['seed']): r for r in rows}
    if set(by) != {(c, s) for c in SETS for s in SEEDS}: return {'verdict': 'incomplete', 'runs': len(by)}
    on = {c: {g: sum(by[c, s]['rates'][g] >= PRECURSOR[g] for s in SEEDS) for g in OWN} for c in SETS}
    n = len(SEEDS); calls = {}
    for g, l in OWN.items():
        alone, without = on['+'.join(x for x in LOOPS if x != l)][g], on[l][g]
        calls[g] = 'held by others' if alone == 0 else 'unclear' if alone < n or 0 < without < n else 'redundant' if without else 'holds itself'
    quiet = [c for c in SETS if not any(on[c].values()) and all(abs(by[c, s]['total'] / by[c, s]['quiet_total'] - 1) <= .05 for s in SEEDS)]
    size = min((c.count('+') for c in quiet), default=None)
    return {'groups': calls, 'smallest_quiet_sets': [c for c in quiet if c.count('+') == size], 'quiet_sets': quiet, 'seeds_on': on}


def main(offdir, quiet, outdir):
    import pyarrow.feather as feather
    from doom_learning.common import annotations, ROOT
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain
    offdir, out = Path(offdir), Path(outdir); out.mkdir(parents=True, exist_ok=True); res = out / 'runs.jsonl'
    qt = float(np.load(quiet)['spikes'][:, AFTER[0]:AFTER[1]].sum(dtype=np.int64) / 50)
    b = calibrated_brain(medulla_current=CURRENT, photoreceptor_filter='drive'); b.weights_frozen = True
    assert b.photoreceptor_dark_drive == 0 and b.lamina_bias == 12
    a = annotations(b.ids); t, sc, cl = (a[c].fillna('').to_numpy().astype(str) for c in ('type', 'superclass', 'class')); sw = np.char.startswith
    nt = feather.read_table(ROOT / 'connectome_data/malecns_v1/neurotransmitters.feather').to_pandas().set_index('body').reindex(b.ids).consensus_nt.fillna('').to_numpy()
    pre = np.repeat(np.arange(b.n, dtype=np.int32), np.diff(b.ptr)); post = b.post
    alln = cl == 'ALLN'; ln = (alln & (nt == 'acetylcholine'))[pre] & alln[post]; assert ln.sum() == EDGES
    b.weight[ln] = 0; del ln
    # the 2026-12-13 definition (runaway_cuts.py)
    brain = sw(sc, 'cb_') | sw(sc, 'ol_') | sw(sc, 'visual_') | sw(sc, 'descending_') | np.isin(sc, ('sensory_descending', 'efferent_descending'))
    vnc = sw(sc, 'vnc_') | sw(sc, 'ascending_neuron') | sw(sc, 'sensory_ascending') | (sc == 'efferent_ascending')
    dn, cx = t == 'DNg33', cl == 'CX'
    E = {'pair': np.flatnonzero(dn[pre] & dn[post]), 'cx': np.flatnonzero(cx[pre] & cx[post]), 'neck': np.flatnonzero((brain[pre] & vnc[post]) | (vnc[pre] & brain[post]))}
    del pre; assert dn.sum() == 2 and len(E['neck']) == NECK; print('edges', {k: len(v) for k, v in E.items()}, 'quiet total per 10 ms', qt, flush=True)
    keep = {k: b.weight[v].copy() for k, v in E.items()}
    G = {'VNC': sw(sc, 'vnc_') | sw(sc, 'ascending'), 'CX': cx, 'DNg33': dn}
    med = np.isin(t, TYPES); v0 = b.initial['v'].copy(); dark = frame_for('black'); done = {(r['cut'], r['seed']) for r in load(res)}

    def run(bins):
        x = np.zeros((bins, b.n), np.uint8)
        for i in range(bins):
            c = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert c.max() < 256; x[i] = c
        return x.T

    for seed in SEEDS:
        todo = ([''] if seed == 1 and not done else []) + [c for c in SETS if (c, seed) not in done]
        if not todo: continue
        old = np.load(offdir / f'all-seed{seed:02d}.npz')['spikes']
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        for k in LOOPS: b.weight[E[k]] = keep[k]  # added after seed 1: its last cuts were still in place here, caught by the check below
        b.tonic[med] = CURRENT; b.reset(); first = run(SWITCH); assert np.array_equal(first, old[:, :SWITCH]), f'seed {seed}: first second differs from the stored run'
        snap = {k: getattr(b, k).copy() for k in b.initial}; clock = b.cursor, b.sim_ms, b.total_spikes; b.tonic[med] = 0
        for c in todo:
            st = time.perf_counter()
            for k, v in snap.items(): getattr(b, k)[:] = v
            b.cursor, b.sim_ms, b.total_spikes = clock
            for k in LOOPS: b.weight[E[k]] = keep[k]
            for k in filter(None, c.split('+')): b.weight[E[k]] = 0
            x = np.concatenate([first, run(BINS - SWITCH)], 1)
            if not c:
                assert np.array_equal(x, old), 'restored branch differs from the stored run'
                print('check: restored branch with nothing cut equals the stored run', flush=True); continue
            r = {'cut': c, 'seed': seed, 'rates': rates(x, G, *AFTER), 'total': float(x[:, AFTER[0]:AFTER[1]].sum(dtype=np.int64) / 50), 'quiet_total': qt,
                 'per_100ms': {k: x[m].sum(0, dtype=np.int64).reshape(-1, 10).sum(1).tolist() for k, m in G.items()},
                 'total_per_10ms': x.sum(0, dtype=np.int64).tolist(), 'wall': time.perf_counter() - st}
            f = out / f'{c}-seed{seed:02d}'; np.savez_compressed(f'{f}.partial.npz', spikes=x); os.replace(f'{f}.partial.npz', f'{f}.npz')
            with open(res, 'a') as h: h.write(json.dumps(r) + '\n')
            print(f"cut {c} seed {seed} { {k: round(v) for k, v in r['rates'].items()} } total {r['total']:.0f} wall {r['wall']:.0f}s", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--verdict': print(json.dumps(verdict(load(Path(sys.argv[2]) / 'runs.jsonl')), indent=1))
    else: main(*sys.argv[1:4])
