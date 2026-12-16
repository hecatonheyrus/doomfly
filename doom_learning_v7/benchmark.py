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

Usage: python -m doom_learning_v7.benchmark [out.jsonl] [spec ...]; spec = current[:jump[:tau]]
"""
import json, sys, time, numpy as np
from pathlib import Path
from doom_learning.common import annotations
from doom_learning_v2.vision import frame_for
from .calibration import calibrated_brain, MEDULLA_CURRENT

ON, OFF = ('Mi1', 'Tm3'), ('Tm1', 'Tm2')
SHOW = ON + OFF + ('L1', 'L2', 'L3', 'Mi4', 'Mi9', 'Tm9', 'T4a', 'T5a')


def rates(per, cells):
    """Hz per cell for each type in each window, from spikes per 100 ms (40 steps)."""
    rate = lambda k, a, z: sum(per[k][a:z]) / cells[k] / ((z - a) / 10)
    return {k: {'baseline': rate(k, 10, 20), 'onset': rate(k, 20, 22), 'offset': rate(k, 30, 32),
                'light_sustained': rate(k, 22, 30), 'late_dark': rate(k, 32, 40)} for k in per}


def score(R):
    """Original sign criterion and the transience criterion, per type and overall."""
    sign = {**{k: R[k]['onset'] > R[k]['baseline'] and R[k]['offset'] < R[k]['baseline'] for k in ON},
            **{k: R[k]['onset'] < R[k]['baseline'] and R[k]['offset'] > R[k]['baseline'] for k in OFF}}
    trans = {k: sign[k] and (k not in ON or (R[k]['onset'] > R[k]['light_sustained'] and R[k]['offset'] < R[k]['late_dark']))
             for k in sign}
    return {'pass_by_type': sign, 'pass': all(sign.values()),
            'pass_transient_by_type': trans, 'pass_transient': all(trans.values())}


def rescore(path):
    for line in open(path):
        r = json.loads(line); R = rates({k: r['per_100ms'][k] for k in SHOW}, r['cells']); sc = score(R)
        assert sc['pass_by_type'] == r['pass_by_type'], 'rescore disagrees with the stored original criterion'
        print(f"current {r['medulla_current']} jump {r['lamina_adaptation_jump']} tau {r['lamina_adaptation_tau']} "
              f"pass {sc['pass']} pass_transient {sc['pass_transient']} {sc['pass_transient_by_type']}")
        for k in ON: print('  %-4s' % k, {x: round(y, 1) for x, y in R[k].items()})


def run(current, out, jump=0., tau=100.):
    b = calibrated_brain(medulla_current=current, lamina_adaptation_jump=jump, lamina_adaptation_tau=tau); b.weights_frozen = True
    t = annotations(b.ids).type.fillna('').to_numpy(); ix = {k: np.flatnonzero(t == k) for k in SHOW}
    dark, white = frame_for('black'), frame_for('white'); b.reset(); st = time.perf_counter()
    per = {k: [] for k in SHOW}  # spikes per 100 ms per type
    for s in range(40):
        c, _ = b.rgb_step(white if 20 <= s < 30 else dark, 100, learning=False); c = np.asarray(c)
        for k, v in ix.items(): per[k].append(int(c[v].sum()))
    r = {'medulla_current': current, 'lamina_adaptation_jump': jump, 'lamina_adaptation_tau': tau, 'preregistered': current == MEDULLA_CURRENT and jump == 0, 'cells': {k: len(v) for k, v in ix.items()},
         'rates_hz': rates(per, {k: len(v) for k, v in ix.items()}),
         'per_100ms': per, 'wall': time.perf_counter() - st}
    R = r['rates_hz']
    r.update(score(R))
    with open(out, 'a') as f: f.write(json.dumps(r) + '\n')
    print(f"current {current} jump {jump} tau {tau} pass {r['pass']} {r['pass_by_type']} pass_transient {r['pass_transient']} wall {r['wall']:.0f}s", flush=True)
    for k in SHOW: print('  %-4s' % k, {x: round(y, 1) for x, y in R[k].items()}, flush=True)
    return r


if __name__ == '__main__':
    if sys.argv[1:2] == ['--rescore']: rescore(sys.argv[2]); sys.exit()
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('outputs/doom-learning/physiology-v7/benchmark.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = [[float(y) for y in x.split(':')] for x in sys.argv[2:]] or [[MEDULLA_CURRENT]]
    for sp in specs: run(*sp[:1], out, *sp[1:])
