"""Does the v7 medulla current make the dark network ignite? (2026-12-19). Written before any of these runs.

Why: at d = 7.5, 10 of 20 dark runs (darkstate.py) jumped to the network-wide runaway with no light. Stored unperturbed d = 0
runs show the matching L3 step at ~1 s with medulla current 12 but not with 0 (v6), in 2 s of dark: one run each, L3 only.

Runs: 3 s dark, d = 0, lamina bias 12, medulla current (Mi1, Tm3, Tm1, Tm2) 12 or 0, nothing else different. Noise seeds 1-10 as in
robustness.py, each seed in both conditions from the same starting voltages: 20 runs, all run, no early stopping. First, one
unperturbed run per condition (seed 0) as a check, not counted: its first 2 s of L1, L2, L3, Mi1 and Tm3 must equal the stored
benchmark.jsonl run per 100 ms, spike for spike.

Primary outcome: a run is ignited if at least 10% of KCs (407 of 4,064) fire in its last 0.5 s. (At d = 7.5, over the last second: 0
KCs in quiet runs, 1,488-1,567 in ignited ones.) KCs are used rather than total spikes because the quiet total differs between
conditions. Also reported: total spikes per 10 ms at 0.1-0.2 s and in the last 0.5 s; a rise above 1.3x without KC
ignition is listed as "partial" and discussed, but not counted as ignited.

Rule, with n12 and n0 ignited runs of 10 and the one-sided Fisher exact p for n12 > n0:
  supported      p <= 0.05 and n0 = 0: no ignition seen without the current
  partly         p <= 0.05 and n0 > 0: the current makes ignition more likely but isn't needed for it
  not supported  p > 0.05 and n12 >= 4
  not testable   n12 <= 3: too few ignitions with the current to compare
(With n0 = 0, p <= 0.05 needs n12 >= 4.)

Predictions:
  1. n12 >= 4.
  2. n0 = 0.
  3. The unperturbed current-12 run is ignited and the unperturbed current-0 run is not.

Limits: 0/10 in 3 s bounds the 3 s ignition probability only below 26% (one-sided 95%), and v6 still runs away after some cues
(2026-12-08), so "supported" would not mean v6 is stable. It would not say which of the four types matters, or which value of
the current is safe.

Usage: python -m doom_learning_v7.medulla_dark benchmark.jsonl outdir   (resumes; finished runs are skipped)
       python -m doom_learning_v7.medulla_dark --verdict outdir
"""
import json, os, sys, time
from math import comb
from pathlib import Path
import numpy as np
from .robustness import NOISE_MV, load

CURRENTS, SEEDS, BINS, KC_FRACTION = (12., 0.), range(1, 11), 300, .10
CHECK = ('L1', 'L2', 'L3', 'Mi1', 'Tm3')


def fisher(a, b, n):
    """One-sided p for a of n against b of n, a > b."""
    return sum(comb(n, i) * comb(n, a + b - i) for i in range(a, min(n, a + b) + 1)) / comb(2 * n, a + b)


def verdict(rows):
    by = {(r['current'], r['seed']): r for r in rows if r['seed'] > 0}
    if set(by) != {(c, s) for c in CURRENTS for s in SEEDS}: return {'verdict': 'incomplete', 'runs': len(by)}
    n12, n0 = (sum(by[c, s]['ignited'] for s in SEEDS) for c in CURRENTS); p = fisher(n12, n0, len(SEEDS))
    v = 'not testable' if n12 <= 3 else 'not supported' if p > .05 else 'partly' if n0 else 'supported'
    return {'verdict': v, 'n12': n12, 'n0': n0, 'fisher_p': p, 'partial': [list(k) for k, r in by.items() if r['partial']]}


def measure(x, kc):
    """x: spikes[neuron, 10 ms bin]"""
    tot = x.sum(0, dtype=np.int64); early, late = float(tot[10:20].mean()), float(tot[-50:].mean())
    active = int((x[kc][:, -50:].sum(1) > 0).sum()); ig = active >= KC_FRACTION * len(kc)
    return {'kc_active': active, 'kc_cells': len(kc), 'ignited': bool(ig), 'early_total': early, 'late_total': late,
            'partial': bool(not ig and late > 1.3 * early), 'total_per_10ms': tot.tolist()}


def main(stored, outdir):
    from doom_learning.common import annotations
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain, medulla_cells
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True); res = out / 'runs.jsonl'
    ref = {}
    for r in load(stored):
        if r.get('lamina_adaptation_jump', 0) == 0: ref.setdefault(float(r['medulla_current']), r['per_100ms'])
    assert set(CURRENTS) <= set(ref), 'missing stored runs for the check'
    b = calibrated_brain(medulla_current=12., photoreceptor_filter='drive'); b.weights_frozen = True
    assert b.photoreceptor_dark_drive == 0 and b.lamina_bias == 12
    t = annotations(b.ids).type.fillna('').to_numpy(); med = medulla_cells(b); kc = np.flatnonzero(b.circuit['kc_mask']); v0 = b.initial['v'].copy()
    dark = frame_for('black'); done = {(r['current'], r['seed']) for r in load(res)}
    for seed in [0, *SEEDS]:
        noise = 0 if seed == 0 else np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)
        b.initial['v'] = (v0 + noise).astype(v0.dtype); assert (b.initial['v'] < -45).all(), 'noise puts a cell above threshold'
        for cur in CURRENTS:
            if (cur, seed) in done: continue
            b.tonic[med] = cur; b.reset(); st = time.perf_counter(); x = np.zeros((BINS, b.n), np.uint8)
            for i in range(BINS):
                c = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert c.max() < 256; x[i] = c
            if seed == 0:
                for k in CHECK:
                    y = x[:200, t == k].sum(1, dtype=np.int64).reshape(20, 10).sum(1).tolist()
                    assert y == ref[cur][k][:20], f'current {cur}: {k} differs from the stored run'
            r = {'current': cur, 'seed': seed, 'checked': seed == 0, **measure(x.T, kc), 'wall': time.perf_counter() - st}
            f = out / f'cur{cur:g}-seed{seed:02d}'; np.savez_compressed(f'{f}.partial.npz', spikes=x.T); os.replace(f'{f}.partial.npz', f'{f}.npz')
            with open(res, 'a') as h: h.write(json.dumps(r) + '\n')
            print(f"current {cur:g} seed {seed} ignited {r['ignited']} KCs {r['kc_active']} total {r['early_total']:.0f} -> {r['late_total']:.0f} partial {r['partial']} wall {r['wall']:.0f}s", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--verdict':
        rows = load(Path(sys.argv[2]) / 'runs.jsonl'); print(json.dumps(verdict(rows)))
        print('unperturbed', {r['current']: r['ignited'] for r in rows if r['seed'] == 0})
    else: main(*sys.argv[1:3])
