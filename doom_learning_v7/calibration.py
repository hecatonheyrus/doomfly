"""v7 candidate: v6 calibrated brain plus a constant current on the medulla ON/OFF columnar cells.

Why (flyjack docs/RESULTS.md 2026-12-15, docs/PHYSIOLOGY.md): in v6, Mi1, Tm3, Tm1 and Tm2 rest silently 7 mV
below threshold. Photoreceptor output is inhibitory (histamine), so light can only lower lamina activity, and
releasing L1 inhibition can't move a silent cell. The medulla stays silent for every cue.

Evidence (Behnia et al. 2014, Nature 512:427-430, doi:10.1038/nature13427; in vivo whole-cell current clamp):
Mi1 and Tm3 depolarize at light onset and hyperpolarize below pre-stimulus level at offset; Tm1 and Tm2
hyperpolarize at onset and depolarize at offset; responses are sustained on a grey background. Each cell moves in
both directions around its baseline. The paper doesn't say whether the cells spike and reports no resting potential.

Model choice, fixed before any test: the four cell types get the same constant drive as the lamina (lamina_bias,
12, the existing stand-in for graded tonically depolarized cells), so they fire at a baseline that excitation can
raise and inhibition can lower. The value is not fitted: no target rate exists for these cells, and no gate or
game measure was used to choose it. Mi4, Mi9 and Tm9 are left unchanged: no recorded light response was checked
for them here.

Limits: a constant current on a spiking unit is a stand-in for graded signalling, not measured physiology.
The benchmark (benchmark.py) tests only the sign of the light-step responses, not their size or timing.
"""
import numpy as np
from doom_learning.common import annotations
from doom_learning_v6.calibration import calibrated_brain as v6_calibrated_brain

MEDULLA_TYPES = ('Mi1', 'Tm3', 'Tm1', 'Tm2')
MEDULLA_CURRENT = 12.  # same as the lamina bias in doom_learning_v6.brain.MemoryBrain._neural_step


def medulla_cells(b):
    a = annotations(b.ids)
    return np.flatnonzero(a.type.isin(MEDULLA_TYPES).to_numpy())


def calibrated_brain(eta=.001, medulla_current=MEDULLA_CURRENT):
    b = v6_calibrated_brain(eta=eta)
    ix = medulla_cells(b)
    if np.any(b.tonic[ix] != 0): raise ValueError('v6 already sets current on a medulla cell')
    b.tonic[ix] = medulla_current
    b.calibration = {**b.calibration, 'model': 'v7-medulla-baseline',
        'medulla_types': list(MEDULLA_TYPES), 'medulla_cells': int(len(ix)), 'medulla_current': float(medulla_current),
        'medulla_evidence': 'https://doi.org/10.1038/nature13427',
        'medulla_limits': 'Constant current equal to the lamina bias, not fitted; a stand-in for graded signalling. '
                          'Tested on the sign of light-step responses only.'}
    return b
