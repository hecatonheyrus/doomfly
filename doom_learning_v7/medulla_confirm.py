"""Confirmation of the medulla light-step result at one antagonism point (2026-12-19). Written before any of these runs.

Why: in the robustness repeats (robustness.py) d=7.5, k=0.9, tau=30 met both medulla criteria in 5 of 5 perturbed runs.
That was description only, and the point had been selected from the grid. This tests it as the primary outcome.

Runs: noise seeds 6-10 (not used before) x two conditions, 10 runs, all run, no early stopping:
  antagonism: d=7.5, k=0.9, tau=30 ms        control: the same with k=0 (dark release, no antagonism)
Same noise (uniform +/-0.5 mV on every reset voltage), stored d=7.5 lamina bias, medulla current 12, and light protocol as
robustness.py. d=7.5 rather than 10 because the numbers in Laughlin & Osorio 1989 support it (inference, antagonism.py).

Primary outcome per run: benchmark pass_transient, unchanged (Behnia et al. 2014: the sign criterion for Mi1, Tm3, Tm1
and Tm2, plus transience for Mi1 and Tm3). It implies pass, the sign criterion.
Rule:
  confirmed      antagonism 5/5 and control at most 1/5 (one-sided Fisher p <= 0.024)
  not specific   antagonism 5/5 and control 2/5 or more: the medulla passes, but not because of antagonism
  not confirmed  antagonism 4/5 or fewer
5/5 bounds the pass probability only weakly (one-sided 95% lower limit 0.55).

Predictions:
  1. Antagonism passes 5/5.
  2. Control passes 0/5 (the unperturbed control failed all four types).
  3. lamina_robust for L1: antagonism 5/5, control 0/5.
  4. lamina_robust for L1, L2 and L3 together: antagonism at most 2/5 (it was 1/5).

Reported beside it, description only: per-type counts, and per-type effect sizes in Hz (onset - baseline, offset - baseline).
The criteria have no minimum effect size, so a pass can rest on a small difference.

Validity check: antagonism is 0 in the dark, so for each seed the first 2 s must be identical, spike for spike in every
recorded group, in the two conditions. If not, the pair is invalid and the result is not scored.

What a pass would not show: anything about the lamina rule (failed, not relaxed), KCs, the gates, or learning. It covers
one full-field light step, and a lamina bias calibrated on one unperturbed run.

Usage: python -m doom_learning_v7.medulla_confirm grid.jsonl out.jsonl   (resumes; finished runs are skipped)
       python -m doom_learning_v7.medulla_confirm --verdict out.jsonl
"""
import json, sys
import numpy as np
from .robustness import NOISE_MV, key, load

D, TAU, GAINS, SEEDS = 7.5, 30., (.9, 0.), (6, 7, 8, 9, 10)
TYPES = ('Mi1', 'Tm3', 'Tm1', 'Tm2')


def verdict(rows):
    by = {(r['antagonism_gain'], r['noise_seed']): r for r in rows}
    assert len(by) == len(rows), 'duplicate runs'
    if set(by) != {(k, s) for k in GAINS for s in SEEDS}: return {'verdict': 'incomplete', 'runs': len(by)}
    same = all(by[.9, s]['per_10ms'][t][:200] == by[0., s]['per_10ms'][t][:200] for s in SEEDS for t in by[.9, s]['per_10ms'])
    n = {k: sum(by[k, s]['pass_transient'] for s in SEEDS) for k in GAINS}
    v = 'invalid' if not same else 'not confirmed' if n[.9] < len(SEEDS) else 'confirmed' if n[0.] <= 1 else 'not specific'
    return {'verdict': v, 'dark_identical': same, 'passes': n}


def summary(rows):
    for k in GAINS:
        rs = sorted((r for r in rows if r['antagonism_gain'] == k), key=lambda r: r['noise_seed'])
        print(f'gain {k}: runs {len(rs)} sign {sum(r["pass"] for r in rs)} transient {sum(r["pass_transient"] for r in rs)} '
              f'lamina_robust {sum(r["lamina_robust"] for r in rs)} nominal {sum(r["lamina_transient"] for r in rs)} '
              f'robust by type {({t: sum(r["lamina_robust_by_type"][t] for r in rs) for t in ("L1", "L2", "L3")})}')
        for t in TYPES:
            h = [r['rates_hz'][t] for r in rs]
            print(f'  {t}: transient {sum(r["pass_transient_by_type"][t] for r in rs)} baseline {[round(x["baseline"], 1) for x in h]} '
                  f'onset-base {[round(x["onset"] - x["baseline"], 2) for x in h]} offset-base {[round(x["offset"] - x["baseline"], 2) for x in h]}')
    print(json.dumps({**(v := verdict(rows)), 'passes': {str(a): b for a, b in v.get('passes', {}).items()}}))


def main(grid, out):
    from .calibration import calibrated_brain
    from . import benchmark
    g = {key(r): r for r in load(grid)}[D, .9, TAU]; done = {(r['antagonism_gain'], r['noise_seed']) for r in load(out)}
    b = calibrated_brain(photoreceptor_filter='drive', photoreceptor_dark_drive=D); b.weights_frozen = True
    b.lamina_bias = g['lamina_bias']; v0 = b.initial['v'].copy()
    for seed in SEEDS:
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        assert (b.initial['v'] < -45).all(), 'noise puts a cell above threshold'
        for k in GAINS:
            if (k, seed) in done: continue
            b.antagonism_gain, b.antagonism_tau = k, TAU
            print(f'== gain {k} seed {seed}', flush=True)
            benchmark.run(12., out, 0., 100., 0., 200., 1., brain=b,
                          extra={'antagonism_gain': k, 'antagonism_tau': TAU, 'noise_seed': seed, 'noise_mv': NOISE_MV})


if __name__ == '__main__':
    if sys.argv[1] == '--verdict': summary(load(sys.argv[2]))
    else: main(*sys.argv[1:3])
