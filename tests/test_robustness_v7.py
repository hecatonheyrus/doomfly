from doom_learning_v7 import robustness as R
from doom_learning_v7.benchmark import lamina_robust


def row(d=7.5, k=.75, tau=10., on=90, off=110, seed=None):
    """100 spikes per 50 ms everywhere except on50 and off50."""
    x = [20] * 400; x[200:205] = [on / 5] * 5; x[300:305] = [off / 5] * 5
    p = {t: list(x) for t in ('L1', 'L2', 'L3')}
    r = {'photoreceptor_dark_drive': d, 'antagonism_gain': k, 'antagonism_tau': tau, 'per_10ms': p, 'pass': False, 'pass_transient': False, **lamina_robust(p)}
    return r if seed is None else {**r, 'noise_seed': seed}


def test_margin_above_one_is_the_robust_check():
    for on, off in ((90, 110), (110, 110), (90, 90), (100, 110), (90, 100)):
        r = row(on=on, off=off)
        assert (min(R.margins(r['per_10ms']).values()) > 1) == r['lamina_robust']


def test_selection_skips_controls_and_far_misses_and_caps():
    assert R.select([row(d=0.), row(k=0.), row(tau=30., off=85)]) == []
    assert R.select([row(tau=30., off=95), row(tau=10.)]) == [(7.5, .75, 10.), (7.5, .75, 30.)]
    assert len(R.select([row(tau=float(t)) for t in range(1, 8)])) == 4


def test_verdict_needs_all_five():
    five = [row(seed=s) for s in R.SEEDS]; v = lambda rows: R.verdict(rows)[7.5, .75, 10.]['verdict']
    assert v(five) == 'robust pass' and v(five[:4]) == 'incomplete'
    assert v(five[:4] + [row(off=90, seed=5)]) == 'fragile'
    assert v([row(off=90, seed=s) for s in R.SEEDS]) == 'fail'
