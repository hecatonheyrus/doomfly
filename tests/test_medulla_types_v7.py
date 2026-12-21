import numpy as np
from doom_learning_v7 import medulla_types as M


def rows(on, ig=None): return [{'condition': c, 'seed': s, 'ignition_bin': ig, 'rates': {k: v * (1 if c in on else .5) for k, v in M.PRECURSOR.items()}} for c in M.CONDITIONS for s in M.SEEDS]


def test_conditions():
    assert len(M.CONDITIONS) == 8 and M.CONDITIONS['only-Mi1'] == ('Mi1',) and M.CONDITIONS['no-Mi1'] == ('Tm3', 'Tm1', 'Tm2')


def test_rule():
    v = M.verdict(rows({'only-Tm3', 'no-Mi1', 'no-Tm1', 'no-Tm2'}))['types']
    assert v['Tm3'] == ['sufficient', 'necessary'] and v['Mi1'] == ['not sufficient', 'not necessary']
    r = rows({'only-Tm3'}); r[0]['rates'] = None
    assert M.verdict(r)['types']['Mi1'][0] == 'unclear' and M.verdict(r[1:])['verdict'] == 'incomplete'
    assert len(M.verdict(rows(set(), 100))['ignited_while_off']) == 24


def test_state_and_window():
    p = M.PRECURSOR
    assert M.state(p) == 'on' and M.state({k: 0 for k in p}) == 'off' and M.state({**p, 'VNC': 0}) == 'mixed' and M.state(None) == 'unscored'
    assert M.window(None) == (250, 300) and M.window(113) == (53, 103) and M.window(35) == (10, 25) and M.window(30) == (10, 20) and M.window(29) is None


class Fake:
    n = 100
    def __init__(self, at): self.i, self.at = -1, at
    def rgb_step(self, *a, **k): self.i += 1; return [np.full(self.n, int(self.i >= self.at))]


def test_stops_after_ignition():
    x, ig = M.simulate(Fake(40), None, np.arange(50), 300); assert ig == 40 and x.shape == (100, 46)
    x, ig = M.simulate(Fake(999), None, np.arange(50), 300); assert ig is None and x.shape == (100, 300)
