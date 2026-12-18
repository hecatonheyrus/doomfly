"""Robustness of the antagonism grid's lamina verdicts to the starting state (2026-12-18).

Written while the last 12 grid points were running and before any of them had been looked at. Seen before writing: the
4 finished grid points and the discarded pre-fix run. Those showed that a tiny change early in a run flips verdicts near
the margin (L3 off50 3,874 -> 3,515 spikes, about 9%), so one deterministic run does not settle a near-margin point.

Perturbation: before each run, every neuron's reset voltage gets independent uniform noise in [-0.5, +0.5] mV (7% of the
7 mV from rest to threshold; alone it makes no cell fire). The amplitude is a choice, not a measurement. Nothing else
changes: same d, k, tau, stored lamina bias, light protocol and scoring (benchmark.lamina_robust).

Margin of a run = the smallest of five count ratios, where > 1 passes:
  L1, L2 on:      (lowest 50 ms sustained-light window) / on50
  L1, L2, L3 off: off50 / (highest 50 ms late-dark window)

Points repeated: of the grid points with d > 0 and k > 0, those with margin >= 0.90 (passes and near misses; 0.90 covers
the ~9% shift above, and was chosen knowing that shift). If more than 4 qualify, the 4 with the largest margin. If none
qualifies, nothing is run and the grid's existence verdict stands as a fail.
Repeats: noise seeds 1-5 for every chosen point. All are run, with no early stopping. The unperturbed grid run selected the
point, so it is not counted.

Rule, per point, on the number of the 5 runs that pass lamina_robust for L1, L2 and L3 together:
  5/5 robust pass; 1-4 fragile (not a pass); 0 fail.
The existence claim "subtractive antagonism with dark release can make LMC transients in this model" is accepted only if
at least one point is a robust pass. Otherwise it is not accepted, even if an unperturbed grid run passed.
5/5 bounds the pass probability only weakly (one-sided 95% lower limit 0.55); it is a screen, not an estimate.
Per-type pass counts are reported the same way. Medulla verdicts are counted beside it, description only. No point is adopted.

Sanity checks: the noise must change the spike counts (else the perturbation did nothing), and the L1-L3 dark
baselines are reported against the calibrated ones. They need not match exactly, unlike in the grid.

Usage: python -m doom_learning_v7.robustness grid.jsonl out.jsonl            run (resumes; finished runs are skipped)
       python -m doom_learning_v7.robustness --plan grid.jsonl               list margins and chosen points only
       python -m doom_learning_v7.robustness --verdict out.jsonl             summary
"""
import json, sys
from itertools import groupby
from pathlib import Path
import numpy as np

NOISE_MV, SEEDS, CUTOFF, MAX_POINTS = .5, (1, 2, 3, 4, 5), .90, 4


def margins(per10):
    w = lambda x, a, z: [sum(x[i:i + 5]) for i in range(a, z)]
    r = {f'{k}_on': min(w(per10[k], 220, 296)) / max(1, sum(per10[k][200:205])) for k in ('L1', 'L2')}
    r.update({f'{k}_off': sum(per10[k][300:305]) / max(1, max(w(per10[k], 320, 396))) for k in ('L1', 'L2', 'L3')})
    return r


def key(r): return r['photoreceptor_dark_drive'], r['antagonism_gain'], r['antagonism_tau']


def load(path): return [json.loads(l) for l in open(path)] if Path(path).exists() else []


def select(rows):
    c = [(min(margins(r['per_10ms']).values()), key(r)) for r in rows if key(r)[0] > 0 and key(r)[1] > 0]
    assert len({k for _, k in c}) == len(c), 'duplicate grid points'
    return [k for m, k in sorted(c, key=lambda x: (-x[0], x[1])) if m >= CUTOFF][:MAX_POINTS]


def verdict(rows):
    out = {}
    for r in rows: out.setdefault(key(r), {})[r['noise_seed']] = r
    for k, by in out.items():
        n = sum(r['lamina_robust'] for r in by.values()); done = set(by) == set(SEEDS)
        out[k] = {'runs': len(by), 'passes': n,
                  'verdict': 'incomplete' if not done else 'robust pass' if n == len(SEEDS) else 'fragile' if n else 'fail',
                  'by_type': {t: sum(r['lamina_robust_by_type'][t] for r in by.values()) for t in ('L1', 'L2', 'L3')},
                  'medulla_sign': sum(r['pass'] for r in by.values()), 'medulla_transient': sum(r['pass_transient'] for r in by.values()),
                  'margins': {s: {a: round(b, 3) for a, b in margins(r['per_10ms']).items()} for s, r in sorted(by.items())}}
    return out


def main(grid, out):
    from .calibration import calibrated_brain
    from . import benchmark
    rows = load(grid); assert len(rows) == 16, f'grid has {len(rows)} of 16 points'
    stored = {key(r): r for r in rows}; done = {(*key(r), r['noise_seed']) for r in load(out)}
    chosen = select(rows); print('chosen', chosen, flush=True)
    todo = sorted((*k, s) for k in chosen for s in SEEDS if (*k, s) not in done)
    for d, group in groupby(todo, key=lambda x: x[0]):
        b = calibrated_brain(photoreceptor_filter='drive', photoreceptor_dark_drive=d); b.weights_frozen = True
        v0 = b.initial['v'].copy()
        for _, k, tau, seed in group:
            g = stored[d, k, tau]; b.lamina_bias = g['lamina_bias']; b.antagonism_gain, b.antagonism_tau = k, tau
            # reset() copies initial[...] into the state, so the noise enters at the benchmark's own reset
            b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
            assert (b.initial['v'] < -45).all(), 'noise puts a cell above threshold'
            print(f'== dark {d} gain {k} tau {tau} seed {seed}', flush=True)
            r = benchmark.run(12., out, 0., 100., 0., 200., 1., brain=b, extra={'antagonism_gain': k, 'antagonism_tau': tau,
                              'noise_seed': seed, 'noise_mv': NOISE_MV, 'grid_baseline_hz': {t: g['rates_hz'][t]['baseline'] for t in ('L1', 'L2', 'L3')}})
            assert r['per_10ms'] != g['per_10ms'], 'noise changed nothing'
        del b


if __name__ == '__main__':
    if sys.argv[1] == '--plan':
        rows = load(sys.argv[2]); print(len(rows), 'of 16 points')
        for r in rows: print(key(r), 'robust', r['lamina_robust_by_type'], {a: round(b, 3) for a, b in margins(r['per_10ms']).items()})
        print('chosen', select(rows))
    elif sys.argv[1] == '--verdict':
        for k, v in verdict(load(sys.argv[2])).items(): print(k, json.dumps(v))
    else: main(*sys.argv[1:3])
