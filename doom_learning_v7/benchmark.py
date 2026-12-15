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

Usage: python -m doom_learning_v7.benchmark [out.jsonl] [spec ...]; spec = current[:jump[:tau]]
"""
import json, sys, time, numpy as np
from pathlib import Path
from doom_learning.common import annotations
from doom_learning_v2.vision import frame_for
from .calibration import calibrated_brain, MEDULLA_CURRENT

ON, OFF = ('Mi1', 'Tm3'), ('Tm1', 'Tm2')
SHOW = ON + OFF + ('L1', 'L2', 'L3', 'Mi4', 'Mi9', 'Tm9', 'T4a', 'T5a')


def run(current, out, jump=0., tau=100.):
    b = calibrated_brain(medulla_current=current, lamina_adaptation_jump=jump, lamina_adaptation_tau=tau); b.weights_frozen = True
    t = annotations(b.ids).type.fillna('').to_numpy(); ix = {k: np.flatnonzero(t == k) for k in SHOW}
    dark, white = frame_for('black'), frame_for('white'); b.reset(); st = time.perf_counter()
    per = {k: [] for k in SHOW}  # spikes per 100 ms per type
    for s in range(40):
        c, _ = b.rgb_step(white if 20 <= s < 30 else dark, 100, learning=False); c = np.asarray(c)
        for k, v in ix.items(): per[k].append(int(c[v].sum()))
    rate = lambda k, a, z: sum(per[k][a:z]) / len(ix[k]) / ((z - a) / 10)  # Hz per cell
    r = {'medulla_current': current, 'lamina_adaptation_jump': jump, 'lamina_adaptation_tau': tau, 'preregistered': current == MEDULLA_CURRENT and jump == 0, 'cells': {k: len(v) for k, v in ix.items()},
         'rates_hz': {k: {'baseline': rate(k, 10, 20), 'onset': rate(k, 20, 22), 'offset': rate(k, 30, 32), 'light_sustained': rate(k, 22, 30)} for k in SHOW},
         'per_100ms': per, 'wall': time.perf_counter() - st}
    R = r['rates_hz']
    r['pass_by_type'] = {**{k: R[k]['onset'] > R[k]['baseline'] and R[k]['offset'] < R[k]['baseline'] for k in ON},
                         **{k: R[k]['onset'] < R[k]['baseline'] and R[k]['offset'] > R[k]['baseline'] for k in OFF}}
    r['pass'] = all(r['pass_by_type'].values())
    with open(out, 'a') as f: f.write(json.dumps(r) + '\n')
    print(f"current {current} jump {jump} tau {tau} pass {r['pass']} {r['pass_by_type']} wall {r['wall']:.0f}s", flush=True)
    for k in SHOW: print('  %-4s' % k, {x: round(y, 1) for x, y in R[k].items()}, flush=True)
    return r


if __name__ == '__main__':
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('outputs/doom-learning/physiology-v7/benchmark.jsonl')
    out.parent.mkdir(parents=True, exist_ok=True)
    specs = [[float(y) for y in x.split(':')] for x in sys.argv[2:]] or [[MEDULLA_CURRENT]]
    for sp in specs: run(*sp[:1], out, *sp[1:])
