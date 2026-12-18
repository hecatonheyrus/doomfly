"""Subtractive presynaptic antagonism + dark photoreceptor drive (2026-12-17). Written before any antagonism run.

Replaces the unrun 12-point depression grid in darkdrive.py. Laughlin & Osorio 1989 (full text, now read) argue against
transmitter depletion and for a subtractive presynaptic mechanism that resets release incompletely (quotes: brain.py).

Parameter ranges, from that paper's numbers. All rest on assumptions; none is a fit to the model:
  Dark release. Release is tonic in darkness and steady light. (a) Lamina input resistance 20.0 MOhm in the dark, saturated
    ON response -16.1 MOhm (mean), so ~+206 nS; removing dark release raises resistance by 5-10 MOhm (Uusitalo et al.
    1995a), so ~10-17 nS; dark/peak ~5-8%. (b) Fig. 5 (read by eye; 20 MOhm at rest assumed): ON -8.5 MOhm, OFF +2.5 MOhm,
    so ~+37 and ~-5.6 nS; dark/peak at least ~13%. With isolated LIF rates (rest-to-threshold 7, tau 20 ms, refractory
    2.2 ms; 133 Hz at drive 30), 13% is d ~ 7.5. d = 10 (~29%) is kept as an above-range sensitivity value.
  Gain k. Steady/peak conductance change in Fig. 5 ~8.8/37 = 0.24, so k ~ 0.75. Light-adapted Fig. 10A (voltage, ~3.5/20 mV)
    is nearer 0.17, so k = 0.9 is the second value.
  tau. The cut-back is fast (~5-10 ms) with a slower phase over tens of ms (Figs 5, 7, 10): tau in {10, 30, 100} ms.

Points: d=0:k=0 (equivalence: must reproduce the no-depression 'drive' run in input-filter.jsonl spike for spike);
d=0:k=0.75:tau=30 (antagonism without dark release); then for d in {7.5, 10}: k=0, and k in {0.75, 0.9} x tau in {10, 30, 100}.
16 runs. Medulla current 12, depression and lamina adaptation off. The lamina bias is recalibrated once per d by
darkdrive.calibrate (k and tau don't act in the dark); d=0 keeps bias 12, which defines the target.

Scoring: benchmark.lamina_robust, unchanged. Existence rule: the mechanism "can make LMC transients" if any point with
d > 0 and k > 0 passes for L1, L2 and L3. No point is adopted. Medulla verdicts are reported beside it.

Predictions:
  1. k=0, any d: no robust L1 off-overshoot (light-off returns the input to its dark level, not below).
  2. d=0, k=0.75: no robust L1 off-overshoot (input can't go below 0), but an L1 on-transient.
  3. d>0, k>0: a robust L1 off-overshoot at one or more points, larger for d = 10 than for d = 7.5.
  4. L1 keeps a sustained light response (light_sustained below late_dark) at every k>0 point, unlike strong depression.

Bug fix, 2026-12-17, after the first d=7.5, k>0 run (0.75/10) had been seen: a followed p - d without a floor, so it went
negative while p rose from 0 to d after reset, and the dark baseline differed slightly from the calibration (the assertion
below stopped the job). a now follows max(0, p - d). That run is discarded as a result and repeated; k=0 and d=0 runs
can't be affected and are kept. Grid, scoring and predictions are unchanged. A finished calibration in calib.jsonl is reused.

Usage: python -m doom_learning_v7.antagonism out.jsonl calib.jsonl d:k:tau ...   (consecutive equal d share a calibration)
"""
import json, sys
from pathlib import Path
from itertools import groupby
from .calibration import calibrated_brain
from . import benchmark
from .darkdrive import calibrate, TARGET

if __name__ == '__main__':
    out, calib = sys.argv[1], sys.argv[2]
    specs = [tuple(float(x) for x in s.split(':')) for s in sys.argv[3:]]
    for d, group in groupby(specs, key=lambda s: s[0]):
        b = calibrated_brain(photoreceptor_filter='drive', photoreceptor_dark_drive=d); b.weights_frozen = True
        cal = None
        if d > 0:
            def log(e, d=d):
                with open(calib, 'a') as f: f.write(json.dumps({'spec': f'd={d}', **e}) + '\n')
            print(f'dark {d}: calibrating', flush=True)
            old = [json.loads(l) for l in open(calib)] if Path(calib).exists() else []
            old = [e for e in old if e['spec'] == f'd={d}']
            if old:  # same choice rule as calibrate(): smallest sum of squared log ratios
                e = min(old, key=lambda e: sum(x * x for x in e['log_ratio'].values()))
                best, m, r = e['lamina_bias'], e['m'], e['rates_hz']; ss = sum(x * x for x in e['log_ratio'].values()); b.lamina_bias = best
            else: best, (m, ss, r) = calibrate(b, log)
            cal = {'target_hz': TARGET, 'calibrated_hz': r, 'm': m, 'sum_sq_log_ratio': ss}
            print(f'  chosen bias {best:.3f} m {m:+.4f}', flush=True)
        for _, k, tau in group:
            b.antagonism_gain, b.antagonism_tau = k, tau
            print(f'== dark {d} gain {k} tau {tau}', flush=True)
            res = benchmark.run(12., out, 0., 100., 0., 200., 1., brain=b,
                                extra={'antagonism_gain': k, 'antagonism_tau': tau, 'calibration': cal})
            want = cal['calibrated_hz'] if cal else TARGET
            assert all(abs(res['rates_hz'][t]['baseline'] - want[t]) < 1e-9 for t in TARGET), 'dark baseline differs from calibration'
        del b
