"""Light-step benchmark for the v7 medulla working point. Uses no gate, game or KC measure.

Protocol: 2 s dark, 1 s full-field white, 1 s dark; weights frozen, learning off. Rates are cell-type means
over all cells of the type, in these windows: baseline = 1.0-2.0 s (dark), onset = 2.0-2.2 s, offset = 3.0-3.2 s.

Criterion, fixed before any run (Behnia et al. 2014, Fig. 2: transient responses at light onset and offset):
  Mi1 and Tm3:  onset rate > baseline AND offset rate < baseline
  Tm1 and Tm2:  onset rate < baseline AND offset rate > baseline
The model passes if all four types meet their condition.
The preregistered value is MEDULLA_CURRENT (12). The sweep reports the other values as sensitivity, not to choose.

Lamina adaptation (2026-12-15, written before any adaptation run): its parameters have no quantitative source
(see brain.py), so the grid below is an existence test, not a calibration. The mechanism "can pass" if at least
one grid point passes the criterion above with the medulla current at 12; no grid point is adopted from this.
Grid: lamina_adaptation_jump in {0.25, 0.5, 1.0} x lamina_adaptation_tau in {50, 100, 200} ms.
Equivalence check first: spec 0:0:100 must reproduce the v6 run (current 0) spike for spike, and 12:0:100 the
first v7 run, both from the earlier benchmark.jsonl.

Transience criterion (added 2026-12-16, after the 9-point grid had been seen; it is stricter than the original
and is reported beside it, not in place of it). Behnia et al. 2014, Fig. 2A: "Both Mi1 and Tm3 responded with a
strong, transient depolarization at the onset of a 1 s light step, and then transiently hyperpolarized to below
pre-stimulus levels at light offset." With late_dark = 3.2-4.0 s, the full criterion is the original plus:
  Mi1 and Tm3:  onset rate > light_sustained rate AND offset rate < late_dark rate
Tm1 and Tm2 get no added condition: the text gives only the sign of their responses ("hyperpolarized at light
onset, and depolarized strongly at light offset"), not their time course. No minimum effect size: the paper
reports voltage, so there is no source for a rate margin. Strict inequalities, as in the original.
Existing results are rescored from their stored per_100ms counts: python -m doom_learning_v7.benchmark --rescore file.jsonl

Time resolution (added 2026-12-16, written before any 10 ms run had been seen). Runs now record per_10ms counts
(400 bins); per_100ms is their sum. The brain integrates in 10 ms chunks whatever the call length
(doom_learning_v6 step/rgb_step), so this changes no dynamics; it is checked by reproducing earlier per_100ms
spike for spike. Fly LMC on/off transients last tens of ms (Juusola, Uusitalo & Weckstrom 1995, J Gen Physiol
105:117, blowfly: "transient on-off-phasic polarizations" that "rapidly decayed towards the plateau"), too short
for 100 ms bins. Lamina check, with on50 = 2.00-2.05 s and off50 = 3.00-3.05 s:
  L1 and L2:  on50 rate < light_sustained rate AND off50 rate > late_dark rate
  L3:         off50 rate > late_dark rate only (blowfly L3: "maintained hyperpolarization ... with a pronounced
              light-off spike", Rusanen & Weckstrom 2016, J Neurophysiol 115:2052)
(Light lowers L1-L3 rates in this model, which matches the LMC hyperpolarization at light onset.) This lamina check
is reported separately. It is not part of pass or pass_transient, and the medulla windows are unchanged: no source
gives the time course of the Behnia et al. medulla transients. on50/off50 are also reported for every type, as
description only.

Synaptic depression (2026-12-16, written before any depression run). Short-term depression on photoreceptor ->
L1-L3 edges (brain.py). Its two parameters have no quantitative source, so this is again an existence test. The
primary test is the lamina check above, since the mechanism acts there; the medulla verdicts are reported beside it.
The mechanism "can make LMC transients" if at least one grid point passes the lamina check; no point is adopted.
Grid: depression_use in {0.05, 0.2, 0.5} x depression_tau in {50, 200, 800} ms, medulla current 12, lamina
adaptation off. The use values span a weak to a strong depletion per spike; the tau values span the tens of ms of
blowfly LMC transients (Juusola et al. 1995) up to slow recovery. Equivalence check first: 12:0:100:0:200 must
reproduce the 10 ms run of 12:0:100 (fine.jsonl) spike for spike.

Photoreceptor input order (2026-12-17, written before any run with it). brain.py photoreceptor_filter: 'luminance'
(v6, spec field 0) smooths the light and then saturates it; 'drive' (spec field 1) saturates and then smooths the
drive. Added measure, description only, no pass/fail: off-latency per lamina type = ms from light-off (bin 300) to the
start of the first 10 ms bin at or after it whose count reaches the midpoint between the mean per-bin count over
light_sustained (bins 220-299) and over late_dark (bins 320-399). None if never reached. Meaningful only when the
light response is large: where sustained light is near the dark rate (strong depression) the midpoint is reached at
once. (Computed on the stored 2026-12-17 runs after this text and the predictions were written: 50 ms for L1 with no
depression; 10-50 ms under depression, falling as depression removes the light response.)
Runs: (1) equivalence, 12:0:100:0:200:0 must reproduce 12:0:100:0:200 in depression.jsonl spike for spike (the v6
hooks moved code); (2) 12:0:100:0:200:1, no depression; (3) the same 9 depression points as 2026-12-16, with field 1.
Each is scored on the lamina check unchanged. Predictions, written before any run:
  - L1 off-latency: about 40-50 ms with 'luminance' (stored runs), 20 ms or less with 'drive'.
  - The lamina check still fails at every point: L1 off50 does not exceed the late_dark rate. Reason (inference):
    photoreceptor drive is 0 in the dark, so photoreceptor -> L1 inhibition and its depression are both absent at
    rest, and removing light can only return L1 to its dark rate, not above it. A pass would refute this.
  - L1's on-transient under depression (2026-12-17 grid) persists, slightly slower to start (drive reaches 63% of
    its final value in the first 10 ms, against ~99% with 'luminance').

Usage: python -m doom_learning_v7.benchmark [out.jsonl] [spec ...]; spec = current[:jump[:tau[:use[:rec[:filter]]]]]
"""
import json, sys, time, numpy as np
from pathlib import Path
from doom_learning.common import annotations
from doom_learning_v2.vision import frame_for
from .calibration import calibrated_brain, MEDULLA_CURRENT

ON, OFF = ('Mi1', 'Tm3'), ('Tm1', 'Tm2')
SHOW = ON + OFF + ('L1', 'L2', 'L3', 'Mi4', 'Mi9', 'Tm9', 'T4a', 'T5a')


LAMINA_ONOFF, LAMINA_OFF = ('L1', 'L2'), ('L3',)


def rates(per, cells, per10=None):
    """Hz per cell for each type in each window, from spikes per 100 ms (40 bins) and, if given, per 10 ms (400)."""
    rate = lambda k, a, z: sum(per[k][a:z]) / cells[k] / ((z - a) / 10)
    R = {k: {'baseline': rate(k, 10, 20), 'onset': rate(k, 20, 22), 'offset': rate(k, 30, 32),
             'light_sustained': rate(k, 22, 30), 'late_dark': rate(k, 32, 40)} for k in per}
    if per10 is not None:
        for k in per: R[k].update(on50=sum(per10[k][200:205]) / cells[k] / .05, off50=sum(per10[k][300:305]) / cells[k] / .05)
    return R


def lamina_robust(per10):
    """Lamina check with a noise margin (2026-12-17, written before any dark-drive run): the on50 count must be below
    every 50 ms window of sustained light (start bins 220-295) and the off50 count above every 50 ms window of late dark
    (start bins 320-395). Prompted by the nominal 9-spike L1 pass at 0.5/200 in input-filter.jsonl."""
    w = lambda x, a, z: [sum(x[i:i + 5]) for i in range(a, z)]
    on = {k: sum(per10[k][200:205]) < min(w(per10[k], 220, 296)) for k in LAMINA_ONOFF}
    off = {k: sum(per10[k][300:305]) > max(w(per10[k], 320, 396)) for k in LAMINA_ONOFF + LAMINA_OFF}
    by = {**{k: on[k] and off[k] for k in LAMINA_ONOFF}, **{k: off[k] for k in LAMINA_OFF}}
    return {'lamina_robust_by_type': by, 'lamina_robust': all(by.values())}


def off_latency(x):
    """ms from light-off to the first 10 ms bin reaching the midpoint of the sustained-light and late-dark counts."""
    mid = (sum(x[220:300]) / 80 + sum(x[320:400]) / 80) / 2; up = mid >= sum(x[220:300]) / 80
    for i in range(300, 400):
        if (x[i] >= mid) if up else (x[i] <= mid): return (i - 300) * 10
    return None


def score(R):
    """Original sign criterion and the transience criterion, per type and overall."""
    sign = {**{k: R[k]['onset'] > R[k]['baseline'] and R[k]['offset'] < R[k]['baseline'] for k in ON},
            **{k: R[k]['onset'] < R[k]['baseline'] and R[k]['offset'] > R[k]['baseline'] for k in OFF}}
    trans = {k: sign[k] and (k not in ON or (R[k]['onset'] > R[k]['light_sustained'] and R[k]['offset'] < R[k]['late_dark']))
             for k in sign}
    out = {'pass_by_type': sign, 'pass': all(sign.values()),
           'pass_transient_by_type': trans, 'pass_transient': all(trans.values())}
    if all('on50' in R.get(k, {}) for k in LAMINA_ONOFF + LAMINA_OFF):
        lam = {**{k: R[k]['on50'] < R[k]['light_sustained'] and R[k]['off50'] > R[k]['late_dark'] for k in LAMINA_ONOFF},
               **{k: R[k]['off50'] > R[k]['late_dark'] for k in LAMINA_OFF}}
        out.update(lamina_transient_by_type=lam, lamina_transient=all(lam.values()))
    return out


def rescore(path):
    for line in open(path):
        r = json.loads(line); R = rates({k: r['per_100ms'][k] for k in SHOW}, r['cells'], r.get('per_10ms')); sc = score(R)
        assert sc['pass_by_type'] == r['pass_by_type'], 'rescore disagrees with the stored original criterion'
        print(f"current {r['medulla_current']} jump {r['lamina_adaptation_jump']} tau {r['lamina_adaptation_tau']} "
              f"pass {sc['pass']} pass_transient {sc['pass_transient']} {sc['pass_transient_by_type']}")
        for k in ON: print('  %-4s' % k, {x: round(y, 1) for x, y in R[k].items()})


def run(current, out, jump=0., tau=100., use=0., rec=200., filt=0., brain=None, extra=None):
    pf = {0.: 'luminance', 1.: 'drive'}[filt]
    b = brain or calibrated_brain(medulla_current=current, lamina_adaptation_jump=jump, lamina_adaptation_tau=tau,
                         depression_use=use, depression_tau=rec, photoreceptor_filter=pf); b.weights_frozen = True
    if brain is not None: assert (b.photoreceptor_filter, b.depression_use, b.depression_tau) == (pf, use, rec)
    t = annotations(b.ids).type.fillna('').to_numpy(); ix = {k: np.flatnonzero(t == k) for k in SHOW}
    ix['R1-6'] = np.asarray(b.retina); ix['R8'] = np.asarray(b.r8)  # light-driven photoreceptors, described only
    dark, white = frame_for('black'), frame_for('white'); b.reset(); st = time.perf_counter()
    per10 = {k: [] for k in SHOW}  # spikes per 10 ms per type
    for s in range(400):
        c, _ = b.rgb_step(white if 200 <= s < 300 else dark, 10, learning=False); c = np.asarray(c)
        for k, v in ix.items(): per10[k].append(int(c[v].sum()))
    per = {k: [sum(x[i:i + 10]) for i in range(0, 400, 10)] for k, x in per10.items()}
    r = {'medulla_current': current, 'lamina_adaptation_jump': jump, 'lamina_adaptation_tau': tau, 'depression_use': use, 'depression_tau': rec,
         'depressing_edges': int(b.depress_edge.sum()), 'preregistered': current == MEDULLA_CURRENT and jump == 0 and use == 0 and filt == 0, 'cells': {k: len(v) for k, v in ix.items()},
         'rates_hz': rates(per, {k: len(v) for k, v in ix.items()}, per10),
         'photoreceptor_filter': pf, 'photoreceptor_dark_drive': b.photoreceptor_dark_drive, 'lamina_bias': b.lamina_bias,
         **(extra or {}), 'off_latency_ms': {k: off_latency(per10[k]) for k in ('L1', 'L2', 'L3')},
         'per_100ms': per, 'per_10ms': per10, 'wall': time.perf_counter() - st}
    R = r['rates_hz']
    r.update(score(R)); r.update(lamina_robust(per10))
    with open(out, 'a') as f: f.write(json.dumps(r) + '\n')
    print(f"current {current} jump {jump} tau {tau} use {use} rec {rec} filter {pf} off_latency {r['off_latency_ms']} pass {r['pass']} {r['pass_by_type']} pass_transient {r['pass_transient']} lamina {r['lamina_transient_by_type']} robust {r['lamina_robust_by_type']} dark {b.photoreceptor_dark_drive} bias {b.lamina_bias:.3f} wall {r['wall']:.0f}s", flush=True)
    for k in R: print('  %-4s' % k, {x: round(y, 1) for x, y in R[k].items()}, flush=True)
    return r


if __name__ == '__main__':
    if sys.argv[1:2] == ['--rescore']: rescore(sys.argv[2]); sys.exit()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('outputs/doom-learning/physiology-v7/benchmark.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = [[float(y) for y in x.split(':')] for x in sys.argv[2:]] or [[MEDULLA_CURRENT]]
    for sp in specs: run(*sp[:1], out, *sp[1:])
