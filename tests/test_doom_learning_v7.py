import numpy as np
from doom_learning_v7 import calibration


def test_v7_adds_current_only_on_medulla_types(monkeypatch):
    class B:
        ids = np.arange(6)
        tonic = np.zeros(6, dtype=np.float32)
        calibration = {'MBON_current': 9.87}
    b = B(); b.tonic[5] = 9.87
    monkeypatch.setattr(calibration, 'v6_calibrated_brain', lambda eta: b)
    import pandas as pd
    types = pd.DataFrame({'type': ['Mi1', 'Tm3', 'Tm1', 'Tm2', 'Mi4', 'MBON11']})
    monkeypatch.setattr(calibration, 'annotations', lambda ids: types)
    out = calibration.calibrated_brain()
    np.testing.assert_allclose(out.tonic, [12, 12, 12, 12, 0, 9.87], rtol=1e-6)
    assert out.calibration['medulla_cells'] == 4 and out.calibration['MBON_current'] == 9.87


def test_v6_calibration_is_untouched():
    import inspect
    from doom_learning_v6 import calibration as v6
    assert 'medulla' not in inspect.getsource(v6)
