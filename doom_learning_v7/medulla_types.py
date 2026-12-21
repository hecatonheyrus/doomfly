"""Which medulla type drives the v7 dark precursor? (2026-12-21). Written before any of these runs.

Why: with current 12 on Mi1, Tm3, Tm1 and Tm2, the dark network is in the "precursor" state (VNC, central complex, DNg33) from the
start and later ignites; with the current at 0 all of that is silent (medulla_dark.py). Cutting the antennal-lobe loop stops the
ignition but not the precursor (dark_cut.py).

Runs: dark, d = 0, lamina bias 12, current 12 on one type only (4 conditions) or on all but one (4), 0 on the rest; noise seeds 1-3
as in medulla_dark.py: 24 runs, all run. All-on and all-off are stored for the same seeds. Seeds 1-3 are simply the first three.
Up to 3 s; a run stops 50 ms after it ignites, because nothing after that is scored.

Ignited: at least 10% of KCs (407 of 4,064) fire within some trailing 200 ms. On the 22 stored medulla_dark.py runs this gives the same
call as the stored rule in all 22, within 10 ms of the jump in total spikes, and never falls back below 10%.

Precursor (primary), scored on its own because ignition raises VNC activity too: rates over the last 0.5 s of the run or, if it ignited,
over up to 0.5 s ending 100 ms before ignition; never before 100 ms (start-up). In the stored runs the precursor is at full level
by 100 ms. With dark_cut.py's thresholds (VNC + ascending 8,600, central complex 10,700, DNg33 200 spikes per s):
  on        all three at or above
  off       all three below
  mixed     anything else (reported per group)
  unscored  ignited before 300 ms, so under 100 ms of window

Rule, per type T, all 3 seeds needed:
  sufficient  only-T is on in 3/3;  not sufficient: off in 3/3;  otherwise unclear
  necessary   all-but-T is off in 3/3;  not necessary: on in 3/3;  otherwise unclear

Validity check before the runs: with all four types at 12, and at 0, the first 300 ms of seed 1 must equal the stored runs spike for spike.

Predictions (guesses, no wiring was looked at):
  1. No type is necessary: every all-but-one condition is on in 3/3.
  2. At least one type is sufficient.
  3. No run ignites with the precursor off.

Limits: 3 seeds. Ignition counts are description only: the jump time is random, so 3 runs of 3 s can't rank types. Current on or off is a
probe of this model's stand-in current, not of physiology, and doesn't show the route from the medulla to the central brain.

Usage: python -m doom_learning_v7.medulla_types stored_dir outdir   (stored_dir: medulla_dark.py's outdir; resumes)
       python -m doom_learning_v7.medulla_types --verdict outdir
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from .calibration import MEDULLA_TYPES as TYPES
from .dark_cut import PRECURSOR, rates
from .medulla_dark import KC_FRACTION
from .robustness import NOISE_MV, load

SEEDS, BINS, CURRENT, TRAIL, TAIL, CHECK = (1, 2, 3), 300, 12., 20, 5, 30
CONDITIONS = {**{f'only-{t}': (t,) for t in TYPES}, **{f'no-{t}': tuple(u for u in TYPES if u != t) for t in TYPES}}


def window(ignition, bins=BINS):
    """Bins [a, z) to score the precursor on, or None."""
    z = bins if ignition is None else ignition - 10
    a = max(10, z - 50)
    return (a, z) if z - a >= 10 else None


def state(r):
    if r is None: return 'unscored'
    up = [r[k] >= v for k, v in PRECURSOR.items()]
    return 'on' if all(up) else 'mixed' if any(up) else 'off'


def verdict(rows):
    by = {(r['condition'], r['seed']): r for r in rows}
    if set(by) != {(c, s) for c in CONDITIONS for s in SEEDS}: return {'verdict': 'incomplete', 'runs': len(by)}
    st = {c: [state(by[c, s]['rates']) for s in SEEDS] for c in CONDITIONS}
    call = lambda c, yes, no, name: name if set(st[c]) == {yes} else f'not {name}' if set(st[c]) == {no} else 'unclear'
    return {'types': {t: [call(f'only-{t}', 'on', 'off', 'sufficient'), call(f'no-{t}', 'off', 'on', 'necessary')] for t in TYPES}, 'states': st,
            'ignited': {c: sum(by[c, s]['ignition_bin'] is not None for s in SEEDS) for c in CONDITIONS},
            'ignited_while_off': [[c, s] for (c, s), r in by.items() if r['ignition_bin'] is not None and state(r['rates']) == 'off']}


def simulate(b, dark, kc, bins):
    x = np.zeros((bins, b.n), np.uint8); ig = None
    for i in range(bins):
        c = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert c.max() < 256; x[i] = c
        if ig is None and x[max(0, i - TRAIL + 1):i + 1, kc].any(0).sum() >= KC_FRACTION * len(kc): ig = i
        if ig is not None and i >= ig + TAIL: break
    return x[:i + 1].T, ig


def main(stored, outdir):
    from doom_learning.common import annotations
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain
    stored, out = Path(stored), Path(outdir); out.mkdir(parents=True, exist_ok=True); res = out / 'runs.jsonl'
    b = calibrated_brain(medulla_current=CURRENT, photoreceptor_filter='drive'); b.weights_frozen = True
    assert b.photoreceptor_dark_drive == 0 and b.lamina_bias == 12
    a = annotations(b.ids); t, sc, cl = (a[c].fillna('').to_numpy().astype(str) for c in ('type', 'superclass', 'class')); sw = np.char.startswith
    G = {'VNC': sw(sc, 'vnc_') | sw(sc, 'ascending'), 'CX': cl == 'CX', 'DNg33': t == 'DNg33', **{k: t == k for k in TYPES}}
    med = np.isin(t, TYPES); kc = np.flatnonzero(b.circuit['kc_mask']); v0 = b.initial['v'].copy(); dark = frame_for('black')

    def start(seed, on):
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        b.tonic[med] = 0; b.tonic[np.isin(t, on)] = CURRENT; b.reset()

    for name, on in (('cur12', TYPES), ('cur0', ())):
        start(1, on); x, _ = simulate(b, dark, kc, CHECK); old = np.load(stored / f'{name}-seed01.npz')['spikes'][:, :CHECK]
        assert np.array_equal(x, old), f'{name}: first {CHECK * 10} ms differ from the stored run'
        print(f'check {name}: first {CHECK * 10} ms equal the stored run', flush=True)
    done = {(r['condition'], r['seed']) for r in load(res)}
    for seed in SEEDS:
        for c, on in CONDITIONS.items():
            if (c, seed) in done: continue
            start(seed, on); st = time.perf_counter(); x, ig = simulate(b, dark, kc, BINS); w = window(ig)
            r = {'condition': c, 'seed': seed, 'ignition_bin': ig, 'window': w, 'rates': rates(x, G, *w) if w else None,
                 'total_per_10ms': x.sum(0, dtype=np.int64).tolist(), 'wall': time.perf_counter() - st}
            f = out / f'{c}-seed{seed:02d}'; np.savez_compressed(f'{f}.partial.npz', spikes=x); os.replace(f'{f}.partial.npz', f'{f}.npz')
            with open(res, 'a') as h: h.write(json.dumps(r) + '\n')
            print(f"{c} seed {seed} precursor {state(r['rates'])} ignition {None if ig is None else ig * 10} ms; "
                  f"{ {k: round(v) for k, v in r['rates'].items()} if w else None } wall {r['wall']:.0f}s", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--verdict': print(json.dumps(verdict(load(Path(sys.argv[2]) / 'runs.jsonl')), indent=1))
    else: main(*sys.argv[1:3])
