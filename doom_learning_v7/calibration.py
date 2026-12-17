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
import functools
import numpy as np
from doom_learning.common import annotations
import doom_learning_v6.calibration as v6c
from .brain import V7Brain


def v6_calibrated_brain(eta=.001, **brain_kwargs):
    """Run v6's own calibration on a V7Brain, so the v6 currents and targets are reused, not copied."""
    original = v6c.VisualMemoryBrain
    v6c.VisualMemoryBrain = functools.partial(V7Brain, **brain_kwargs)
    try: return v6c.calibrated_brain(eta=eta)
    finally: v6c.VisualMemoryBrain = original

MEDULLA_TYPES = ('Mi1', 'Tm3', 'Tm1', 'Tm2')
MEDULLA_CURRENT = 12.  # same as the lamina bias in doom_learning_v6.brain.MemoryBrain._neural_step


def medulla_cells(b):
    a = annotations(b.ids)
    return np.flatnonzero(a.type.isin(MEDULLA_TYPES).to_numpy())


def calibrated_brain(eta=.001, medulla_current=MEDULLA_CURRENT, lamina_adaptation_jump=0., lamina_adaptation_tau=100.,
                     depression_use=0., depression_tau=200., photoreceptor_filter='luminance', photoreceptor_dark_drive=0., lamina_bias=12.,
                     antagonism_gain=0., antagonism_tau=30.):
    """lamina_adaptation_jump=0, depression_use=0 and photoreceptor_filter='luminance' (defaults) are the v7 medulla working
    point alone, on v6 dynamics."""
    b = v6_calibrated_brain(eta=eta, lamina_adaptation_jump=lamina_adaptation_jump, lamina_adaptation_tau=lamina_adaptation_tau,
                            depression_use=depression_use, depression_tau=depression_tau, photoreceptor_filter=photoreceptor_filter,
                            photoreceptor_dark_drive=photoreceptor_dark_drive, lamina_bias=lamina_bias,
                            antagonism_gain=antagonism_gain, antagonism_tau=antagonism_tau)
    return apply_medulla(b, medulla_current)


def apply_medulla(b, medulla_current=MEDULLA_CURRENT):
    ix = medulla_cells(b)
    if np.any(b.tonic[ix] != 0): raise ValueError('v6 already sets current on a medulla cell')
    b.tonic[ix] = medulla_current
    b.calibration = {**b.calibration, 'model': 'v7-medulla-baseline',
        'medulla_types': list(MEDULLA_TYPES), 'medulla_cells': int(len(ix)), 'medulla_current': float(medulla_current),
        'medulla_evidence': 'https://doi.org/10.1038/nature13427',
        'medulla_limits': 'Constant current equal to the lamina bias, not fitted; a stand-in for graded signalling. '
                          'Tested on the sign of light-step responses only.',
        'lamina_adaptation_jump': float(getattr(b, 'lamina_adaptation_jump', 0.)), 'lamina_adaptation_tau': float(getattr(b, 'lamina_adaptation_tau', 0.)),
        'depression_use': float(getattr(b, 'depression_use', 0.)), 'depression_tau': float(getattr(b, 'depression_tau', 0.))}
    return b
