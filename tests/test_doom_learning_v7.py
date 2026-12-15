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
    assert all('adapt' in l or 'aa1' in l or l.startswith('//') for l in changed), changed


def test_v6_calibration_source_is_untouched():
    import inspect
    from doom_learning_v6 import calibration as v6
    assert 'medulla' not in inspect.getsource(v6) and 'lamina_adaptation' not in inspect.getsource(v6)
