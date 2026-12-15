"""v7 brain: the v6 visual brain on the v7 kernel (per-neuron spike-triggered adaptation).

The only dynamic change is optional adaptation on lamina L1-L3, a stand-in for the transient (high-pass) light
response of fly lamina monopolar cells: "phasic" and "transient" in Drosophila (Zheng et al. 2006, J Gen Physiol
127:495, doi:10.1085/jgp.200509470); in blowfly L1/L2, faster decay of the response toward rest during a 250 ms step and
a depolarizing light-off transient (Rusanen & Weckstrom 2016, J Neurophysiol 115:2052, doi:10.1152/jn.00747.2015),
attributed there in part to the cells' own K+ conductances and to adaptation at the photoreceptor synapse.
Neither source gives step-response numbers, so lamina_adaptation_jump and lamina_adaptation_tau are unconstrained
by data. With lamina_adaptation_jump=0 the model equals v6 (KCs keep the v6 adaptation).
"""
import ctypes as C, hashlib, json, subprocess, sys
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
    def __init__(self, *, lamina_adaptation_jump=0., lamina_adaptation_tau=100., **kwargs):
        super().__init__(**kwargs)
        if not np.isfinite(lamina_adaptation_jump) or lamina_adaptation_jump < 0: raise ValueError('Invalid lamina adaptation jump')
        if not np.isfinite(lamina_adaptation_tau) or lamina_adaptation_tau <= 20: raise ValueError('Lamina adaptation tau must exceed 20 ms')
        self.build = build(); lib = C.CDLL(str(LIBRARY)); adv = lib.memory_advance
        adv.argtypes = list(self.advance.argtypes) + [C.c_void_p, C.c_void_p, C.c_float]; adv.restype = None
        self.lamina_adaptation_jump = float(lamina_adaptation_jump); self.lamina_adaptation_tau = float(lamina_adaptation_tau)
        self.adapt_jump = np.zeros(self.n, dtype=np.float32); self.adapt_class = np.zeros(self.n, dtype=np.uint8)
        self.adapt_jump[self.circuit['kc_mask'].astype(bool)] = self.adaptation_jump
        t = annotations(self.ids).type.fillna('').to_numpy()
        self.lamina_adapting = np.flatnonzero(np.isin(t, LAMINA_ADAPTING))
        self.adapt_jump[self.lamina_adapting] = self.lamina_adaptation_jump; self.adapt_class[self.lamina_adapting] = 1
        self._adv7 = adv
        self.advance = lambda *a: adv(*a, self.adapt_jump.ctypes.data, self.adapt_class.ctypes.data, self.lamina_adaptation_tau)

    def configuration_signature(self):
        from doom_learning.common import digest
        return {**super().configuration_signature(), 'adapt_jump': digest(self.adapt_jump), 'adapt_class': digest(self.adapt_class),
                'lamina_adaptation_tau': self.lamina_adaptation_tau, 'kernel_sha256': self.build['source_sha256']}
