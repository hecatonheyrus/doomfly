import numpy as np
import pandas as pd
from doom_learning_v7 import calibration


class Stub:
    def __init__(self):
        self.ids = np.arange(6); self.tonic = np.zeros(6, dtype=np.float32); self.tonic[5] = 9.87
        self.calibration = {'MBON_current': 9.87}


def test_v7_adds_current_only_on_medulla_types(monkeypatch):
    types = pd.DataFrame({'type': ['Mi1', 'Tm3', 'Tm1', 'Tm2', 'Mi4', 'MBON11']})
    monkeypatch.setattr(calibration, 'annotations', lambda ids: types)
    out = calibration.apply_medulla(Stub())
    np.testing.assert_allclose(out.tonic, [12, 12, 12, 12, 0, 9.87], rtol=1e-6)
    assert out.calibration['medulla_cells'] == 4 and out.calibration['MBON_current'] == 9.87


def test_v6_calibration_is_reused_not_copied(monkeypatch):
    made = {}
    class B:
        def __init__(self, eta, **kw):
            made.update(kw, eta=eta); self.tonic = np.zeros(4, dtype=np.float32)
            self.circuit = {'mb': np.array([0]), 'dan': np.array([1, 2])}; self.dan_baseline_hz = np.zeros(2)
    monkeypatch.setattr(calibration, 'V7Brain', B)
    import doom_learning_v6.calibration as v6c
    original = v6c.VisualMemoryBrain
    b = calibration.v6_calibrated_brain(eta=.002, lamina_adaptation_jump=.5)
    assert v6c.VisualMemoryBrain is original
    assert made == {'eta': .002, 'lamina_adaptation_jump': .5}
    np.testing.assert_allclose(b.tonic, [9.87, 11.3125, 11.3125, 0], rtol=1e-6)
    assert b.calibration['MBON_current'] == 9.87


def test_v7_kernel_differs_from_v6_only_in_adaptation():
    from pathlib import Path
    import doom_learning_v6, doom_learning_v7
    v6 = Path(doom_learning_v6.__file__).with_name('kernel.cpp').read_text().splitlines()
    v7 = Path(doom_learning_v7.__file__).with_name('kernel.cpp').read_text().splitlines()
    changed = [l for l in v7 if l not in v6]
    assert all('adapt' in l or 'aa1' in l or 'depress' in l or 'resource' in l or l.startswith('//') for l in changed), changed


def test_v6_calibration_source_is_untouched():
    import inspect
    from doom_learning_v6 import calibration as v6
    assert 'medulla' not in inspect.getsource(v6) and 'lamina_adaptation' not in inspect.getsource(v6)


def test_transience_criterion_is_stricter_and_only_on_mi1_tm3():
    from doom_learning_v7.benchmark import score
    on = lambda o, ls, off, ld: {'baseline': 5, 'onset': o, 'light_sustained': ls, 'offset': off, 'late_dark': ld}
    off_ok = {'baseline': 5, 'onset': 3, 'light_sustained': 3, 'offset': 6, 'late_dark': 6}  # sustained OFF: still passes
    transient = {'Mi1': on(9, 6, 3, 5), 'Tm3': on(9, 6, 3, 5), 'Tm1': off_ok, 'Tm2': off_ok}
    s = score(transient); assert s['pass'] and s['pass_transient']
    sustained = {**transient, 'Mi1': on(9, 9, 3, 5)}  # onset == sustained: sign passes, transience fails
    s = score(sustained); assert s['pass'] and not s['pass_transient'] and s['pass_transient_by_type']['Tm3']
    no_dip = {**transient, 'Tm3': on(9, 6, 3, 3)}  # offset not below the later dark rate
    s = score(no_dip); assert s['pass'] and not s['pass_transient']
    wrong_sign = {**transient, 'Tm1': {**off_ok, 'offset': 4}}
    s = score(wrong_sign); assert not s['pass'] and not s['pass_transient']


def test_lamina_check_uses_10ms_windows_and_stays_out_of_pass():
    from doom_learning_v7.benchmark import rates, score
    cells = {k: 1 for k in ('Mi1', 'Tm3', 'Tm1', 'Tm2', 'L1', 'L2', 'L3')}
    flat = [1] * 400
    per10 = {k: list(flat) for k in cells}
    for k in ('L1', 'L2'):
        per10[k][200:205] = [0] * 5; per10[k][300:305] = [3] * 5  # on dip, off overshoot
    per10['L3'][300:305] = [3] * 5
    per = {k: [sum(x[i:i + 10]) for i in range(0, 400, 10)] for k, x in per10.items()}
    R = rates(per, cells, per10)
    assert R['L1']['on50'] == 0 and R['L1']['off50'] == 300  # 3 spikes per 10 ms = 300 Hz
    s = score(R); assert s['lamina_transient'] and not s['pass']  # lamina result does not feed the medulla pass
    per10['L2'][200:205] = [1] * 5  # L2 loses its on-transient
    s = score(rates(per, cells, per10)); assert not s['lamina_transient'] and s['lamina_transient_by_type']['L3']
    assert 'lamina_transient' not in score(rates(per, cells))  # old 100 ms records: no lamina verdict


def test_depression_kernel_is_skipped_when_use_is_zero():
    from pathlib import Path
    import doom_learning_v7
    src = Path(doom_learning_v7.__file__).with_name('kernel.cpp').read_text()
    assert 'if(depress_use>0.f && depress_pre[i])' in src
    assert '(depress_use>0.f && depress_edge[e])?weight[e]*resource_x:weight[e]' in src


def _filter_stub(mode):
    from types import SimpleNamespace
    from doom_learning_v7.brain import V7Brain
    s = SimpleNamespace(photoreceptor_filter=mode, dt=.1, luminance=np.zeros(1, dtype=np.float32),
                        retina_drive=np.zeros(1, dtype=np.float32), photoreceptor_dark_drive=0., antagonism_gain=0.)
    s._saturate = lambda x: V7Brain._saturate(s, x)
    return s


def test_drive_filter_removes_the_light_off_delay():
    from doom_learning_v6.brain import MemoryBrain
    from doom_learning_v7.brain import V7Brain
    old, new = _filter_stub('luminance'), _filter_stub('drive')
    step_old = lambda x: float(MemoryBrain._retina_drive(old, np.array([x], dtype=np.float32), 100)[0])
    step_new = lambda x: float(V7Brain._retina_drive(new, np.array([x], dtype=np.float32), 100)[0])
    for _ in range(50): step_old(1.); step_new(1.)
    assert step_old(1.) > 29 and step_new(1.) > 29  # same saturated level in steady light
    off_old = [step_old(0.) for _ in range(4)]; off_new = [step_new(0.) for _ in range(4)]
    assert off_old[2] > 20  # v6: still near full drive 30 ms after light-off
    np.testing.assert_allclose(off_new, [29.41 * np.exp(-k) for k in range(1, 5)], rtol=1e-2)  # 10 ms decay of the drive


def test_off_latency():
    from doom_learning_v7.benchmark import off_latency
    x = [10] * 400; x[200:300] = [2] * 100; x[300:303] = [2, 2, 2]  # light lowers the rate; recovers 30 ms after off
    assert off_latency(x) == 30
    x[300:303] = [10, 10, 10]; assert off_latency(x) == 0


def test_dark_drive_raises_only_the_dark_level():
    from types import SimpleNamespace
    from doom_learning_v7.brain import V7Brain
    for d in (0., 8., 15.):
        s = SimpleNamespace(photoreceptor_dark_drive=d)
        x = np.array([0., .02, 1e6], dtype=np.float32); f = V7Brain._saturate(s, x)
        np.testing.assert_allclose(f[[0, 2]], [d, 30.], rtol=1e-4)  # dark = d, saturated light unchanged
        np.testing.assert_allclose(f[1], d + (30 - d) / 2, rtol=1e-4)  # half-saturation point unchanged


def test_dark_drive_requires_drive_filter():
    import pytest
    from doom_learning_v7.brain import V7Brain
    with pytest.raises(ValueError):
        V7Brain(photoreceptor_dark_drive=8.)  # default filter is 'luminance'; checked before the graph loads


def test_lamina_robust_needs_a_margin_beyond_late_dark_windows():
    from doom_learning_v7.benchmark import lamina_robust
    per10 = {k: [10] * 400 for k in ('L1', 'L2', 'L3')}
    for k in ('L1', 'L2'): per10[k][200:300] = [6] * 100; per10[k][200:205] = [3] * 5
    for k in per10: per10[k][300:305] = [12] * 5
    assert lamina_robust(per10)['lamina_robust']
    per10['L1'][350] = 30  # one late-dark window now exceeds off50
    r = lamina_robust(per10); assert not r['lamina_robust'] and r['lamina_robust_by_type']['L2']


def test_antagonism_subtracts_presynaptically_and_undershoots_only_with_dark_drive():
    from doom_learning_v7.brain import V7Brain
    def trace(d, k, tau=30.):
        s = _filter_stub('drive'); s.photoreceptor_dark_drive = d; s.antagonism_gain = k; s.antagonism_tau = tau
        s.retina_drive = np.full(1, d, dtype=np.float32); s.antagonism = np.zeros(1, dtype=np.float32)
        return [float(V7Brain._retina_drive(s, np.array([x], dtype=np.float32), 100)[0]) for x in [0.] * 20 + [1.] * 100 + [0.] * 100]
    x = trace(10., .75); p = trace(10., 0.)
    np.testing.assert_allclose(x[:20], 10., rtol=1e-5)  # nothing happens in the dark
    assert x[20] == p[20]  # antagonism lags by one chunk
    assert max(x[20:40]) > x[119] + 5  # on-transient
    np.testing.assert_allclose(x[119], 10 + .25 * (p[119] - 10), rtol=1e-3)  # incomplete reset
    assert min(x[120:]) < 5 and abs(x[-1] - 10) < .01  # off undershoot below the dark level, then recovery
    assert min(p[120:]) >= 10 - 1e-4 and min(trace(0., .75)) == 0.  # none without antagonism; none below zero


def test_antagonism_requires_drive_filter():
    import pytest
    from doom_learning_v7.brain import V7Brain
    with pytest.raises(ValueError): V7Brain(antagonism_gain=.75)


def test_antagonism_is_silent_while_dark_drive_rises_after_reset():
    from doom_learning_v7.brain import V7Brain
    def trace(k):
        s = _filter_stub('drive'); s.photoreceptor_dark_drive = 7.5; s.antagonism_gain = k; s.antagonism_tau = 10.
        s.antagonism = np.zeros(1, dtype=np.float32)  # retina_drive starts at 0, as after reset()
        return [float(V7Brain._retina_drive(s, np.zeros(1, dtype=np.float32), 100)[0]) for _ in range(200)]
    assert trace(.75) == trace(0.)
