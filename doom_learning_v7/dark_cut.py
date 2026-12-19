"""Does the v7 dark runaway need the cholinergic LN -> LN edges of the antennal lobe? (2026-12-19). Written before any of these runs.

Why: in v6 this cut removed the runaway after three cues (2026-12-14). v7 ignites in the dark in 10 of 10 seeds (medulla_dark.py).
In the stored runs the cholinergic local neurons come on at the jump, and a "precursor" (VNC, central complex, DNg33) is on before it.

Runs: exactly medulla_dark.py's current-12 condition (d = 0, lamina bias 12, noise seeds 1-10, APL unchanged), with efficacy 0, in memory
only, on every edge from a cholinergic ALLN to an ALLN (must be 16,465 edges). 6 s dark instead of 3: the first 3 s are compared with the
10 stored uncut runs, the rest looks for a later jump by another route. 10 runs, all run, no early stopping.

Validity check, per seed: a cut edge carries nothing until a cholinergic ALLN fires, so every neuron's counts must equal the stored
uncut run in all 10 ms bins before the first bin with such a spike in the stored run. A mismatch stops the job.

Primary outcome, at 3 s: ignited as in medulla_dark.py (>= 10% of KCs fire in 2.5-3.0 s). Uncut: 10/10 (stored).
Rule, with nc ignited cut runs and the one-sided Fisher exact p for uncut > cut:
  necessary      nc = 0
  partly         nc >= 1 and p <= 0.05
  not necessary  p > 0.05
Secondary, scored separately:
  late ignition  the same KC test over 5.5-6.0 s
  precursor on   over 2.5-3.0 s and over 5.5-6.0 s: VNC + ascending >= 8,600, central complex >= 10,700 and DNg33 >= 200 spikes per s
                 (half the lowest level before the jump in the stored runs: 17,289, 21,400, 400)
  partial        no KC ignition, but total spikes in the last 0.5 s above 1.3x those at 0.1-0.2 s

Predictions:
  1. nc = 0.
  2. No late ignition in any run.
  3. The precursor is on in 10/10 runs, at 3 s and at 6 s.
  4. No partial run.

If 1 and 3 hold: the cut stops the jump but the dark network is still not at rest, so it is not a state to calibrate on. A cut is a
probe, not a model change, and shows necessity here only, not sufficiency or a physiological error.

Usage: python -m doom_learning_v7.dark_cut uncut_dir outdir   (uncut_dir: medulla_dark.py's outdir; resumes)
       python -m doom_learning_v7.dark_cut --verdict outdir
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from .medulla_dark import SEEDS, fisher, measure
from .robustness import NOISE_MV, load

BINS, EDGES = 600, 16465
PRECURSOR = {'VNC': 8600, 'CX': 10700, 'DNg33': 200}


def rates(x, groups, a, z): return {k: float(x[m][:, a:z].sum() / ((z - a) / 100)) for k, m in groups.items()}


def precursor(r): return all(r[k] >= v for k, v in PRECURSOR.items())


def verdict(rows):
    by = {r['seed']: r for r in rows}
    if set(by) != set(SEEDS): return {'verdict': 'incomplete', 'runs': len(by)}
    n = len(SEEDS); nc = sum(r['at3']['ignited'] for r in by.values()); p = fisher(n, nc, n)
    return {'verdict': 'necessary' if nc == 0 else 'partly' if p <= .05 else 'not necessary', 'cut_ignited': nc, 'uncut_ignited': n, 'fisher_p': p,
            'late_ignited': sum(r['at6']['ignited'] for r in by.values()),
            **{f'precursor_{t}': sum(precursor(r[f'rates_{t}']) for r in by.values()) for t in ('at3', 'at6')},
            **{f'partial_{t}': sum(r[t]['partial'] for r in by.values()) for t in ('at3', 'at6')}}


def main(uncut, outdir):
    import pyarrow.feather as feather
    from doom_learning.common import annotations, ROOT
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain
    uncut, out = Path(uncut), Path(outdir); out.mkdir(parents=True, exist_ok=True); res = out / 'runs.jsonl'
    stored = {r['seed']: r for r in load(uncut / 'runs.jsonl') if r['current'] == 12}
    assert all(stored[s]['ignited'] for s in SEEDS), 'stored uncut runs are not 10/10 ignited'
    b = calibrated_brain(medulla_current=12., photoreceptor_filter='drive'); b.weights_frozen = True
    assert b.photoreceptor_dark_drive == 0 and b.lamina_bias == 12
    a = annotations(b.ids); t, sc, cl = (a[c].fillna('').to_numpy().astype(str) for c in ('type', 'superclass', 'class'))
    nt = feather.read_table(ROOT / 'connectome_data/malecns_v1/neurotransmitters.feather').to_pandas().set_index('body').reindex(b.ids).consensus_nt.fillna('').to_numpy()
    alln = cl == 'ALLN'; ach = alln & (nt == 'acetylcholine'); sw = np.char.startswith
    G = {'VNC': sw(sc, 'vnc_') | sw(sc, 'ascending'), 'CX': cl == 'CX', 'DNg33': t == 'DNg33', 'ALLN_ach': ach, 'ALLN_gaba': alln & (nt == 'gaba'), 'ALPN': cl == 'ALPN'}
    pre = np.repeat(np.arange(b.n, dtype=np.int32), np.diff(b.ptr)); cut = ach[pre] & alln[b.post]; del pre
    assert cut.sum() == EDGES, f'{cut.sum()} edges'
    b.weight[cut] = 0; kc = np.flatnonzero(b.circuit['kc_mask']); v0 = b.initial['v'].copy(); dark = frame_for('black'); done = {r['seed'] for r in load(res)}
    for seed in SEEDS:
        if seed in done: continue
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        b.reset(); assert not b.weight[cut].any(), 'reset restored the cut edges'
        st = time.perf_counter(); x = np.zeros((BINS, b.n), np.uint8)
        for i in range(BINS):
            c = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert c.max() < 256; x[i] = c
        x = x.T; old = np.load(uncut / f'cur12-seed{seed:02d}.npz')['spikes']; first = int(np.flatnonzero(old[ach].sum(0))[0])
        assert np.array_equal(x[:, :first], old[:, :first]), f'seed {seed} differs from the stored run before any cholinergic LN spike'
        del old
        r = {'seed': seed, 'identical_bins': first, 'at3': measure(x[:, :300], kc), 'at6': measure(x, kc), 'rates_at3': rates(x, G, 250, 300),
             'rates_at6': rates(x, G, 550, 600), 'wall': time.perf_counter() - st}
        f = out / f'cut-seed{seed:02d}'; np.savez_compressed(f'{f}.partial.npz', spikes=x); os.replace(f'{f}.partial.npz', f'{f}.npz')
        with open(res, 'a') as h: h.write(json.dumps(r) + '\n')
        print(f"seed {seed} identical to {first * 10} ms; ignited 3 s {r['at3']['ignited']} 6 s {r['at6']['ignited']}; precursor {precursor(r['rates_at3'])} {precursor(r['rates_at6'])}; "
              f"total {r['at6']['early_total']:.0f} -> {r['at3']['late_total']:.0f} -> {r['at6']['late_total']:.0f}; { {k: round(v) for k, v in r['rates_at6'].items()} } wall {r['wall']:.0f}s", flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--verdict': print(json.dumps(verdict(load(Path(sys.argv[2]) / 'runs.jsonl'))))
    else: main(*sys.argv[1:3])
