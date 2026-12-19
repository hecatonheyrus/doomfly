import numpy as np
from doom_learning_v7 import dark_cut as C


def rows(nc, on=True):
    r = {k: v * (1 if on else .5) for k, v in C.PRECURSOR.items()}
    return [{'seed': s, 'at3': {'ignited': s <= nc, 'partial': False}, 'at6': {'ignited': s <= nc, 'partial': False}, 'rates_at3': r, 'rates_at6': r} for s in C.SEEDS]


def test_rule():
    v = lambda n: C.verdict(rows(n))['verdict']
    assert v(0) == 'necessary' and v(1) == v(6) == 'partly' and v(7) == v(10) == 'not necessary'
    assert C.verdict(rows(0)[1:])['verdict'] == 'incomplete'


def test_precursor_is_scored_separately():
    assert C.verdict(rows(0))['precursor_at6'] == 10 and C.verdict(rows(0, False))['precursor_at6'] == 0


def test_rates_are_per_second():
    assert C.rates(np.ones((3, 600), np.uint8), {'a': np.array([True, True, False])}, 550, 600) == {'a': 200.0}
