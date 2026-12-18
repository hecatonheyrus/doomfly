"""v7 brain: the v6 visual brain on the v7 kernel (per-neuron spike-triggered adaptation).

The only dynamic change is optional adaptation on lamina L1-L3, a stand-in for the transient (high-pass) light
response of fly lamina monopolar cells: "phasic" and "transient" in Drosophila (Zheng et al. 2006, J Gen Physiol
127:495, doi:10.1085/jgp.200509470); in blowfly L1/L2, faster decay of the response toward rest during a 250 ms step and
a depolarizing light-off transient (Rusanen & Weckstrom 2016, J Neurophysiol 115:2052, doi:10.1152/jn.00747.2015),
attributed there in part to the cells' own K+ conductances and to adaptation at the photoreceptor synapse.
Neither source gives step-response numbers, so lamina_adaptation_jump and lamina_adaptation_tau are unconstrained
by data. With lamina_adaptation_jump=0 the model equals v6 (KCs keep the v6 adaptation).

Second option (2026-12-16): short-term depression on every edge from a light-driven photoreceptor (R1-R6 retina,
mapped R8p/R8y) onto L1-L3. In the blowfly, the fast LMC on/off transient is made at this synapse, not inherited from
photoreceptor adaptation (Juusola, Uusitalo & Weckstrom 1995, J Gen Physiol 105:117, doi:10.1085/jgp.105.1.117).
depression_use (fraction of resource used per spike) and depression_tau (recovery, ms) have no quantitative source.
With depression_use=0 the depression code is skipped and the model equals v7 without it.

Third option (2026-12-17): photoreceptor_filter. v6 smooths the light (10 ms) and then saturates it,
drive = 30*L_s/(0.02+L_s). Because the half-saturation (0.02) is far below a white frame (L = 1), the smoothed light must
fall ~50-fold after light-off before the drive drops: ~40 ms of full drive in the dark (2026-12-16 10 ms benchmark).
'luminance' (default) keeps that order and equals v7 without the option. 'drive' saturates the instantaneous light first
and applies the same 10 ms smoothing to the drive, as a stand-in for transduction saturating on photon input with the
cell's response kinetics after it. No new parameter. Drosophila photoreceptor impulse time-to-peak is ~20-40 ms and bump
duration ~10-50 ms (Juusola & Hardie 2001, J Gen Physiol 117:3, doi:10.1085/jgp.117.1.3); the 10 ms constant is kept as
is, not fitted to these. Photoreceptor adaptation (steady state 39 +/- 9% of the dark maximum, same source) is not modelled.

Fourth option (2026-12-17): photoreceptor_dark_drive d, only with photoreceptor_filter='drive'. Fly photoreceptor
transmitter release "is tonic, even in dark" (Uusitalo, Juusola, Kouvalainen & Weckstrom 1995, J Neurophysiol 74:470,
doi:10.1152/jn.1995.74.1.470, abstract). The drive becomes d + (30-d)*L/(0.02+L), so the light-saturated drive (30) is
unchanged and only the dark level rises. With rest -52 mV and threshold -45 mV, d must exceed 7 for any dark spiking.
The size of dark release relative to light-driven release has no source read, so d is a free parameter.
lamina_bias: the constant current on L1, L2, L3, L5, which v6 passes as step(lamina_bias=12.). Here it becomes a brain
attribute (default 12, equal to v6) so that it can be recalibrated when dark drive changes the lamina dark rates.

Fifth option (2026-12-17): antagonism_gain k and antagonism_tau, only with photoreceptor_filter='drive'. Laughlin & Osorio
1989 (J Exp Biol 144:113, full text): antagonism acts "presynaptically to regulate transmitter release from
photoreceptors"; a mechanism "subtracting directly from the potential at the receptor terminal" fits because it removes
the background "without reducing the gain"; it "does not completely reset the level of synaptic activity". They argue
against transmitter depletion (LMCs "respond reliably and consistently to rapidly repeated flashes").
Here, for R1-R6 only: drive = max(0, p - k*a), with p the smoothed drive (dark level d included) and a following
max(0, p - d) with time constant antagonism_tau (the max only matters while p rises from 0 to d after a reset). a is 0 in the dark, so dark rates don't depend on k or tau. Within each 10 ms chunk the
drive uses a from the end of the previous chunk (a lag of one chunk). The LIF photoreceptor stands for its terminal, so
all its outputs are affected. Not modelled: lateral antagonism, and the slow (seconds) growth of antagonism with light.
With k=0 the model equals v7 without the option.
"""
import ctypes as C, hashlib, json, math, subprocess, sys
from pathlib import Path
import numpy as np
from doom_learning.common import OUT, save_json, annotations
from doom_learning_v6.visual import VisualMemoryBrain

SOURCE = Path(__file__).with_name('kernel.cpp')
LIBRARY = (OUT / 'physiology-v7') / ('libmemory.dylib' if sys.platform == 'darwin' else 'libmemory.so')
LAMINA_ADAPTING = ('L1', 'L2', 'L3')


def build():
    sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    meta = LIBRARY.with_suffix(LIBRARY.suffix + '.json')
    if LIBRARY.exists() and meta.exists():
        r = json.loads(meta.read_text())
        if r['source_sha256'] == sha and r['binary_sha256'] == hashlib.sha256(LIBRARY.read_bytes()).hexdigest(): return r
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    tmp = LIBRARY.with_suffix(LIBRARY.suffix + '.partial')
    subprocess.run(['clang++', '-O3', '-std=c++17', '-shared', '-fPIC', str(SOURCE), '-o', str(tmp)], check=True)
    tmp.replace(LIBRARY)
    r = {'model': 'v7-lamina-adaptation', 'source_sha256': sha, 'binary_sha256': hashlib.sha256(LIBRARY.read_bytes()).hexdigest(),
         'flags': ['-O3', '-std=c++17', '-shared', '-fPIC']}
    save_json(meta, r); return r


class V7Brain(VisualMemoryBrain):
    def __init__(self, *, lamina_adaptation_jump=0., lamina_adaptation_tau=100., depression_use=0., depression_tau=200.,
                 photoreceptor_filter='luminance', photoreceptor_dark_drive=0., lamina_bias=12.,
                 antagonism_gain=0., antagonism_tau=30., **kwargs):
        if photoreceptor_filter not in ('luminance', 'drive'): raise ValueError("photoreceptor_filter must be 'luminance' or 'drive'")
        if not np.isfinite(photoreceptor_dark_drive) or not 0 <= photoreceptor_dark_drive < 30: raise ValueError('Dark drive must be in [0, 30)')
        if photoreceptor_dark_drive > 0 and photoreceptor_filter != 'drive': raise ValueError("Dark drive needs photoreceptor_filter='drive'")
        if not np.isfinite(lamina_bias): raise ValueError('Invalid lamina bias')
        if not np.isfinite(antagonism_gain) or not 0 <= antagonism_gain <= 1: raise ValueError('Antagonism gain must be in [0, 1]')
        if not np.isfinite(antagonism_tau) or antagonism_tau <= 0: raise ValueError('Antagonism tau must be positive')
        if antagonism_gain > 0 and photoreceptor_filter != 'drive': raise ValueError("Antagonism needs photoreceptor_filter='drive'")
        self.antagonism_gain = float(antagonism_gain); self.antagonism_tau = float(antagonism_tau)
        self.photoreceptor_filter = photoreceptor_filter
        self.photoreceptor_dark_drive = float(photoreceptor_dark_drive); self.lamina_bias = float(lamina_bias)
        super().__init__(**kwargs)
        if not np.isfinite(lamina_adaptation_jump) or lamina_adaptation_jump < 0: raise ValueError('Invalid lamina adaptation jump')
        if not np.isfinite(lamina_adaptation_tau) or lamina_adaptation_tau <= 20: raise ValueError('Lamina adaptation tau must exceed 20 ms')
        self.build = build(); lib = C.CDLL(str(LIBRARY)); adv = lib.memory_advance
        if not np.isfinite(depression_use) or not 0 <= depression_use < 1: raise ValueError('Depression use must be in [0, 1)')
        if not np.isfinite(depression_tau) or depression_tau <= 0: raise ValueError('Depression tau must be positive')
        adv.argtypes = list(self.advance.argtypes) + [C.c_void_p, C.c_void_p, C.c_float] + [C.c_void_p] * 4 + [C.c_float, C.c_float]; adv.restype = None
        self.lamina_adaptation_jump = float(lamina_adaptation_jump); self.lamina_adaptation_tau = float(lamina_adaptation_tau)
        self.adapt_jump = np.zeros(self.n, dtype=np.float32); self.adapt_class = np.zeros(self.n, dtype=np.uint8)
        self.adapt_jump[self.circuit['kc_mask'].astype(bool)] = self.adaptation_jump
        t = annotations(self.ids).type.fillna('').to_numpy()
        self.lamina_adapting = np.flatnonzero(np.isin(t, LAMINA_ADAPTING))
        self.adapt_jump[self.lamina_adapting] = self.lamina_adaptation_jump; self.adapt_class[self.lamina_adapting] = 1
        self.depression_use = float(depression_use); self.depression_tau = float(depression_tau)
        photoreceptors = np.unique(np.r_[self.retina, self.r8]).astype(np.int64)
        lamina = np.zeros(self.n, dtype=bool); lamina[self.lamina_adapting] = True
        self.depress_pre = np.zeros(self.n, dtype=np.uint8); self.depress_edge = np.zeros(len(self.post), dtype=np.uint8)
        for i in photoreceptors:
            a, z = self.ptr[i], self.ptr[i + 1]; hit = lamina[self.post[a:z]]
            if hit.any(): self.depress_edge[a:z] = hit; self.depress_pre[i] = 1
        self.resource = np.ones(self.n, dtype=np.float32); self.resource_last = np.zeros(self.n, dtype=np.int64)
        for k in ('resource', 'resource_last'): self.fields.append(k); self.initial[k] = getattr(self, k).copy()
        self.retina_drive = np.zeros(len(self.retina), dtype=np.float32); self.r8_drive_state = np.zeros(len(self.r8), dtype=np.float32)
        self.antagonism = np.zeros(len(self.retina), dtype=np.float32)
        if photoreceptor_filter == 'drive':
            for k in ('retina_drive', 'r8_drive_state', 'antagonism'): self.fields.append(k); self.initial[k] = getattr(self, k).copy()
        self._adv7 = adv
        self.advance = lambda *a: adv(*a, self.adapt_jump.ctypes.data, self.adapt_class.ctypes.data, self.lamina_adaptation_tau,
                                      self.depress_pre.ctypes.data, self.depress_edge.ctypes.data, self.resource.ctypes.data,
                                      self.resource_last.ctypes.data, self.depression_use, self.depression_tau)

    def _saturate(self, x):
        f = 30 * x / (.02 + x); d = self.photoreceptor_dark_drive
        return f if d == 0 else d + (30 - d) / 30 * f

    def step(self, *args, **kwargs):
        kwargs.setdefault('lamina_bias', self.lamina_bias)
        return super().step(*args, **kwargs)

    def _retina_drive(self, light, steps):
        if self.photoreceptor_filter == 'luminance': return super()._retina_drive(light, steps)
        a = 1 - math.exp(-steps * self.dt / 10); x = np.clip(light, 0, 1)
        self.luminance += a * (x - self.luminance)  # kept for bookkeeping only; does not set the drive here
        self.retina_drive += a * (self._saturate(x) - self.retina_drive)
        if self.antagonism_gain == 0: return self.retina_drive
        out = np.maximum(0, self.retina_drive - self.antagonism_gain * self.antagonism)
        self.antagonism += (1 - math.exp(-steps * self.dt / self.antagonism_tau)) * (np.maximum(0, self.retina_drive - self.photoreceptor_dark_drive) - self.antagonism)
        return out

    def _r8_drive(self, values, duration_ms):
        if self.photoreceptor_filter == 'luminance': return super()._r8_drive(values, duration_ms)
        a = 1 - math.exp(-round(duration_ms / self.dt) * self.dt / 10)
        self.r8_light += a * (values - self.r8_light)
        self.r8_drive_state += a * (self._saturate(values) - self.r8_drive_state)
        return self.r8_drive_state.copy()

    def configuration_signature(self):
        from doom_learning.common import digest
        return {**super().configuration_signature(), 'photoreceptor_filter': self.photoreceptor_filter,
                'photoreceptor_dark_drive': self.photoreceptor_dark_drive, 'lamina_bias': self.lamina_bias,
                'antagonism_gain': self.antagonism_gain, 'antagonism_tau': self.antagonism_tau, 'adapt_jump': digest(self.adapt_jump), 'adapt_class': digest(self.adapt_class),
                'lamina_adaptation_tau': self.lamina_adaptation_tau, 'depress_edge': digest(self.depress_edge),
                'depression_use': self.depression_use, 'depression_tau': self.depression_tau, 'kernel_sha256': self.build['source_sha256']}
