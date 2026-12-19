from doom_learning_v7 import medulla_confirm as M


def rows(n_ant, n_ctl, dark=5):
    return [{'antagonism_gain': k, 'noise_seed': s, 'pass_transient': i < n,
             'per_10ms': {'L1': [dark if k else 5] * 200 + [int(k * 10)] * 200}}
            for k, n in ((.9, n_ant), (0., n_ctl)) for i, s in enumerate(M.SEEDS)]


def test_rule():
    v = lambda *a, **k: M.verdict(rows(*a, **k))['verdict']
    assert v(5, 0) == v(5, 1) == 'confirmed'
    assert v(5, 2) == 'not specific' and v(4, 0) == 'not confirmed'
    assert v(5, 0, dark=6) == 'invalid'
    assert M.verdict(rows(5, 0)[:-1])['verdict'] == 'incomplete'


def test_seeds_are_new():
    from doom_learning_v7.robustness import SEEDS
    assert not set(SEEDS) & set(M.SEEDS)
