import numpy as np
from doom_learning_v7 import darkstate as S

NAMES, CELLS = np.array(['A', 'B', 'L3']), np.array([10, 10, 100])


def run(switch=None, marker=True):
    """L3 37 -> 41 Hz at bin `switch`; A goes 0 -> 20 Hz 50 ms earlier; B is constant."""
    x = np.zeros((3, 300)); x[1] = 1; x[2] = 37
    if switch is not None:
        x[2, switch:] = 41
        if marker: x[0, switch - 5:] = 2
    return x


def runs(held_marker=True):
    r = {s: run(100 if s % 2 else None) for s in S.DISCOVERY}
    return {**r, **{s: run(60 if s % 2 else None, held_marker) for s in S.HELD_OUT}}


def test_step_and_onset():
    assert S.step_point(run(100)[2]) == 100
    assert 96 <= S.onset(run(100)[0]) <= 100


def test_marker_found_and_confirmed():
    r = S.analyze(runs(), NAMES, CELLS)
    assert r['candidates'] == ['A'] and r['claim'] == 'holds' and r['ignited'][0]['lead_ms'] < 0
    assert r['switched'][1] and not r['switched'][2] and not any(r['returns'].values())


def test_marker_absent_in_held_out_fails():
    assert S.analyze(runs(False), NAMES, CELLS)['claim'] == 'fails'


def test_incomplete_held_out_is_not_testable():
    r = runs(); r.pop(20); assert S.analyze(r, NAMES, CELLS)['claim'] == 'not testable'
