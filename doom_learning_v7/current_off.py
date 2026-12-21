"""Does the v7 dark precursor persist once the medulla current is off? (2026-12-21). Written before any of these runs.

Why: Tm3 alone switches the precursor (VNC, central complex, DNg33) on, at about the same level as all four types together, and Mi1 alone
probably does too (medulla_types.py). That looks like a self-sustaining state that the medulla only triggers. With the current at 0
from the start, those groups stay silent (medulla_dark.py), so persistence would mean two stable states of the same network.

Runs: dark, d = 0, lamina bias 12, the 16,465 cholinergic ALLN -> ALLN edges at 0 in memory as in dark_cut.py, so that ignition can't hide the
precursor. Medulla current 12 for the first 1 s, then 0 until 3 s; nothing is reset at the switch.
  all   current on Mi1, Tm3, Tm1 and Tm2; noise seeds 1-5
  Mi1   current on Mi1 only; noise seeds 1-3 (settles the "unclear" of medulla_types.py)
8 runs, all run, no early stopping. Control with the current left on: dark_cut.py's stored runs, precursor on in 10/10 at 3 s.

Precursor state (on, off, mixed) as in medulla_types.py, over 0.5-1.0 s (before) and 2.5-3.0 s (after, 1.5 s past the switch).

Validity checks: each "all" run must equal the stored dark_cut.py run of its seed spike for spike for the first 1 s, and the edge count must match.
After the switch the driven types must fall below 10% of their rate before it; otherwise the run isn't a test of the current being off.
That is reported, and any run that fails it makes the verdict "not testable".

Rule for persistence ("all" runs, all on before):
  self-sustaining  on after in 5/5
  driven           off after in 5/5
  unclear          anything else
Mi1 sufficiency with the edges cut: on before in 3/3 sufficient, off in 3/3 not sufficient, otherwise unclear.
Secondary: Mi1 runs after the switch, KC ignition (>= 10% of KCs in 2.5-3.0 s), and the rates per 100 ms, which give the decay time.

Predictions:
  1. Self-sustaining: on after in 5/5.
  2. Mi1 is sufficient, and its runs are on after in 3/3.
  3. No KC ignition in any run.

Limits: persistence is shown for 2 s only and with those edges cut. The lamina bias stays on, so it would not be persistence without any
drive. It would not show which loop holds the state. A cut and a stand-in current are probes, not physiology.

Usage: python -m doom_learning_v7.current_off cut_dir outdir   (cut_dir: dark_cut.py's outdir; resumes)
       python -m doom_learning_v7.current_off --verdict outdir
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from .calibration import MEDULLA_TYPES as TYPES
from .dark_cut import EDGES, rates
from .medulla_dark import KC_FRACTION
from .medulla_types import state
from .robustness import NOISE_MV, load

BINS, OFF, CURRENT, BEFORE, AFTER = 300, 100, 12., (50, 100), (250, 300)
RUNS = [(c, s) for s in range(1, 6) for c in ('all', 'Mi1') if c == 'all' or s <= 3]
DRIVEN = {'all': TYPES, 'Mi1': ('Mi1',)}


def released(r): return all(r['after'][t] < .1 * r['before'][t] for t in DRIVEN[r['condition']])


def verdict(rows):
    by = {(r['condition'], r['seed']): r for r in rows}
    if set(by) != set(RUNS): return {'verdict': 'incomplete', 'runs': len(by)}
    st = {c: [[state(r['before']), state(r['after'])] for k, r in sorted(by.items()) if k[0] == c] for c in DRIVEN}
    before, after = ({c: {p[i] for p in st[c]} for c in st} for i in (0, 1))
    bad = [list(k) for k, r in by.items() if not released(r)]
    v = 'not testable' if bad or before['all'] != {'on'} else {('on',): 'self-sustaining', ('off',): 'driven'}.get(tuple(after['all']), 'unclear')
    return {'verdict': v, 'Mi1': {('on',): 'sufficient', ('off',): 'not sufficient'}.get(tuple(before['Mi1']), 'unclear'), 'states_before_after': st,
            'still_driven': bad, 'ignited': sum(r['ignited'] for r in by.values())}


def main(cutdir, outdir):
    import pyarrow.feather as feather
    from doom_learning.common import annotations, ROOT
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain
    cutdir, out = Path(cutdir), Path(outdir); out.mkdir(parents=True, exist_ok=True); res = out / 'runs.jsonl'
    b = calibrated_brain(medulla_current=CURRENT, photoreceptor_filter='drive'); b.weights_frozen = True
    assert b.photoreceptor_dark_drive == 0 and b.lamina_bias == 12
    a = annotations(b.ids); t, sc, cl = (a[c].fillna('').to_numpy().astype(str) for c in ('type', 'superclass', 'class')); sw = np.char.startswith
    nt = feather.read_table(ROOT / 'connectome_data/malecns_v1/neurotransmitters.feather').to_pandas().set_index('body').reindex(b.ids).consensus_nt.fillna('').to_numpy()
    alln = cl == 'ALLN'; ach = alln & (nt == 'acetylcholine')
    pre = np.repeat(np.arange(b.n, dtype=np.int32), np.diff(b.ptr)); cut = ach[pre] & alln[b.post]; del pre
    assert cut.sum() == EDGES, f'{cut.sum()} edges'
    b.weight[cut] = 0
    G = {'VNC': sw(sc, 'vnc_') | sw(sc, 'ascending'), 'CX': cl == 'CX', 'DNg33': t == 'DNg33', **{k: t == k for k in TYPES}}
    med = np.isin(t, TYPES); kc = np.flatnonzero(b.circuit['kc_mask']); v0 = b.initial['v'].copy(); dark = frame_for('black')
    done = {(r['condition'], r['seed']) for r in load(res)}
    for c, seed in RUNS:
        if (c, seed) in done: continue
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        b.tonic[med] = 0; b.tonic[np.isin(t, DRIVEN[c])] = CURRENT; b.reset(); assert not b.weight[cut].any(), 'reset restored the cut edges'
        st = time.perf_counter(); x = np.zeros((BINS, b.n), np.uint8)
        for i in range(BINS):
            if i == OFF: b.tonic[med] = 0
            n = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert n.max() < 256; x[i] = n
        x = x.T
        if c == 'all':
            old = np.load(cutdir / f'cut-seed{seed:02d}.npz')['spikes'][:, :OFF]
            assert np.array_equal(x[:, :OFF], old), f'seed {seed} differs from the stored run before the switch'
        r = {'condition': c, 'seed': seed, 'before': rates(x, G, *BEFORE), 'after': rates(x, G, *AFTER),
             'ignited': bool((x[kc, 250:].any(1)).sum() >= KC_FRACTION * len(kc)),
             'per_100ms': {k: x[m].sum(0, dtype=np.int64).reshape(-1, 10).sum(1).tolist() for k, m in G.items()},
             'total_per_10ms': x.sum(0, dtype=np.int64).tolist(), 'wall': time.perf_counter() - st}
        f = out / f'{c}-seed{seed:02d}'; np.savez_compressed(f'{f}.partial.npz', spikes=x); os.replace(f'{f}.partial.npz', f'{f}.npz')
        with open(res, 'a') as h: h.write(json.dumps(r) + '\n')
        print(f"{c} seed {seed} before {state(r['before'])} after {state(r['after'])} driven types released {released(r)} ignited {r['ignited']}; "
              f"after { {k: round(v) for k, v in r['after'].items()} } wall {r['wall']:.0f}s", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--verdict': print(json.dumps(verdict(load(Path(sys.argv[2]) / 'runs.jsonl')), indent=1))
    else: main(*sys.argv[1:3])
