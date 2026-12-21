from doom_learning_v7 import current_off as C
from doom_learning_v7.dark_cut import PRECURSOR


def rows(after, before=1, med=0):
    r = lambda f, m: {**{k: v * f for k, v in PRECURSOR.items()}, **{t: m for t in C.TYPES}}
    return [{'condition': c, 'seed': s, 'before': r(before, 100), 'after': r(after, med), 'ignited': False} for c, s in C.RUNS]


def test_runs(): assert len(C.RUNS) == 8 and sum(c == 'all' for c, _ in C.RUNS) == 5


def test_rule():
    v = lambda x: C.verdict(x)['verdict']
    assert v(rows(1)) == 'self-sustaining' and v(rows(0)) == 'driven' and v(rows(1)[1:]) == 'incomplete'
    assert v(rows(1)[:1] + rows(0)[1:]) == 'unclear'
    assert v(rows(1, med=50)) == v(rows(1, before=0)) == 'not testable'
    assert C.verdict(rows(0))['Mi1'] == 'sufficient' and C.verdict(rows(0, before=0))['Mi1'] == 'not sufficient'
