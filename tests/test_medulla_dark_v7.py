import numpy as np
from doom_learning_v7 import medulla_dark as M


def rows(n12, n0): return [{'current': c, 'seed': s, 'ignited': s <= n, 'partial': False} for c, n in ((12., n12), (0., n0)) for s in M.SEEDS]


def test_rule():
    v = lambda *a: M.verdict(rows(*a))['verdict']
    assert v(4, 0) == v(10, 0) == 'supported' and v(9, 3) == 'partly'
    assert v(5, 3) == 'not supported' and v(3, 0) == 'not testable'
    assert M.verdict(rows(5, 0)[1:])['verdict'] == 'incomplete'


def test_fisher():
    assert abs(M.fisher(4, 0, 10) - 210 / 4845) < 1e-12 and abs(M.fisher(0, 0, 10) - 1) < 1e-12


def test_measure():
    x = np.zeros((100, 300), np.uint8); kc = np.arange(50); x[60:, :] = 1
    assert not M.measure(x, kc)['ignited'] and not M.measure(x, kc)['partial']
    y = x.copy(); y[:5, 290] = 1; assert M.measure(y, kc)['ignited']
    z = x.copy(); z[60:, 200:] = 2; assert M.measure(z, kc)['partial']
