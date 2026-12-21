from doom_learning_v7 import loop_cuts as L


def rows(on, total=100.):
    """on(group, cuts) -> bool"""
    return [{'cut': c, 'seed': s, 'quiet_total': 100., 'total': total, 'rates': {g: L.PRECURSOR[g] * (1 if on(g, c.split('+')) else .5) for g in L.OWN}} for c in L.SETS for s in L.SEEDS]


def test_sets(): assert len(L.SETS) == 7 and L.SETS[-1] == 'pair+cx+neck'


def test_calls():
    v = L.verdict(rows(lambda g, c: {'DNg33': 'pair' not in c, 'CX': 'cx' not in c, 'VNC': 'pair' not in c and 'neck' not in c}[g]))
    assert v['groups'] == {'DNg33': 'holds itself', 'CX': 'holds itself', 'VNC': 'held by others'} and v['smallest_quiet_sets'] == ['pair+cx']
    assert L.verdict(rows(lambda g, c: True))['groups']['CX'] == 'redundant'


def test_quiet_needs_total_and_all_seeds():
    off = rows(lambda g, c: False); assert L.verdict(off)['smallest_quiet_sets'] == ['pair', 'cx', 'neck']
    assert L.verdict(rows(lambda g, c: False, 120.))['quiet_sets'] == []
    off[0]['rates']['CX'] = 1e6; assert 'pair' not in L.verdict(off)['quiet_sets'] and L.verdict(off[1:])['verdict'] == 'incomplete'
