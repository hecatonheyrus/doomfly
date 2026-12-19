"""What switches the dark state at d = 7.5? (2026-12-19). Written before any of these runs.

Seen before writing, in the dark parts of stored d = 7.5 runs (unperturbed + noise seeds 1-10): L3 always starts near 37 Hz;
in 7 of 11 runs it steps up to ~40 Hz at 0.2-1.2 s and stays there to 4 s; in seeds 1, 6, 8, 10 it never does.
So this looks like a one-way switch, not two states chosen at the start.

Runs: 3 s dark, d=7.5, stored lamina bias, k=0 (k and tau don't act in the dark), noise as in robustness.py. Seeds 1-10 are
discovery, seeds 11-20 are held out. Spikes of every neuron are saved per 10 ms. Check: for seeds 1-10 the first 2 s of L1, L2
and L3 must equal the stored runs spike for spike.

Definitions, fixed now:
  switched run   mean L3 rate over the last 0.5 s > 38.7 Hz (midway between the seen levels, 37.4 and 40.0)
  ignited type   a cell type whose mean rate in the last 1 s is, in every switched discovery run, >= 1 Hz per cell and >= 5x its
                 highest rate in any unswitched discovery run (0.1-3 s)
  onset          end of the first 50 ms window in which the type reaches half of that run's own last-1-s mean rate
  L3 step        best single-step (least squares) change point of the L3 count, 0.05-2.8 s
  candidates     the 5 ignited types with the earliest median (onset - L3 step) over switched discovery runs
Held-out test: the marker claim holds if every candidate, in seeds 11-20, reaches the ignition rates (>= 1 Hz and >= 5x the same
discovery reference) in every switched run and in no unswitched run. It needs at least 2 runs of each kind; otherwise
it is not testable. If fewer than 5 types ignite, all of them are candidates; if none does, the claim fails.

Predictions:
  1. All held-out runs start low (L3 over 0-0.2 s < 38.7 Hz).
  2. One-way: no switched run has a later 0.5 s window with L3 < 38.0 Hz, counted from 0.3 s after the L3 step.
  3. Ignited types exist, and the candidates lie outside the lamina and medulla (a recurrent central loop feeding back).
  4. The marker claim holds on the held-out seeds.
Order in time is not cause. A cut or silencing test must follow before any type is called the source.

Usage: python -m doom_learning_v7.darkstate grid.jsonl outdir check.jsonl [check.jsonl ...]   (resumes; finished seeds are skipped)
       python -m doom_learning_v7.darkstate --analyze outdir
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
from .robustness import NOISE_MV, key, load

D, DISCOVERY, HELD_OUT, BINS, LEVEL = 7.5, range(1, 11), range(11, 21), 300, 38.7


def step_point(x, lo=5, hi=280):
    """Bin at which splitting x into two constant levels leaves the smallest squared error."""
    x = np.asarray(x, float); n = len(x); c = np.cumsum(x); t = np.arange(lo, hi); a = c[t - 1]
    return int(t[np.argmax(a ** 2 / t + (c[-1] - a) ** 2 / (n - t))])


def onset(x):
    half = np.mean(x[-100:]) / 2; w = np.convolve(x, np.ones(5) / 5, 'valid'); hit = np.flatnonzero(w >= half)
    return int(hit[0]) + 5 if half > 0 and len(hit) else None


def analyze(runs, names, cells):
    """runs: {seed: counts[type, 10 ms bin]}; returns the preregistered quantities."""
    hz = lambda x, a, z: x[:, a:z].sum(1) / cells / ((z - a) / 100); l3 = list(names).index('L3')
    L3 = {s: x[l3] / cells[l3] * 100 for s, x in runs.items()}
    sw = {s: bool(v[-50:].mean() > LEVEL) for s, v in L3.items()}; step = {s: step_point(v) for s, v in L3.items() if sw[s]}
    back = {s: bool(min([v[i:i + 50].mean() for i in range(step[s] + 30, BINS - 49)], default=np.inf) < 38.0) for s, v in L3.items() if sw[s]}
    out = {'switched': sw, 'l3_step_ms': {s: 10 * t for s, t in step.items()}, 'returns': back,
           'l3_start_hz': {s: float(v[:20].mean()) for s, v in L3.items()}, 'l3_end_hz': {s: float(v[-50:].mean()) for s, v in L3.items()}}
    ds, du = [s for s in runs if s in DISCOVERY and sw[s]], [s for s in runs if s in DISCOVERY and not sw[s]]
    if not ds or not du: return {**out, 'claim': 'not testable'}
    ref = np.max([hz(runs[s], 10, BINS) for s in du], 0); need = np.maximum(1, 5 * ref)
    ig = np.flatnonzero(np.all([hz(runs[s], 200, 300) >= need for s in ds], 0))
    lead = {i: float(np.median([onset(runs[s][i]) - step[s] for s in ds])) * 10 for i in ig}
    order = sorted(ig, key=lambda i: (lead[i], names[i])); cand = order[:5]
    out['ignited'] = [{'type': str(names[i]), 'cells': int(cells[i]), 'low_hz': float(ref[i]), 'lead_ms': lead[i],
                       'high_hz': float(np.mean([hz(runs[s], 200, 300)[i] for s in ds]))} for i in order]
    out['candidates'] = [str(names[i]) for i in cand]
    hs, hu = [s for s in runs if s in HELD_OUT and sw[s]], [s for s in runs if s in HELD_OUT and not sw[s]]
    if set(HELD_OUT) - set(runs) or len(hs) < 2 or len(hu) < 2: return {**out, 'claim': 'not testable'}
    ok = {str(names[i]): {'switched': sum(bool(hz(runs[s], 200, 300)[i] >= need[i]) for s in hs), 'of_switched': len(hs),
                          'unswitched': sum(bool(hz(runs[s], 200, 300)[i] >= need[i]) for s in hu), 'of_unswitched': len(hu)} for i in cand}
    holds = bool(cand) and all(v['switched'] == len(hs) and v['unswitched'] == 0 for v in ok.values())
    return {**out, 'held_out': ok, 'claim': 'holds' if holds else 'fails'}


def type_table(ids):
    from doom_learning.common import annotations
    t = annotations(ids).type.fillna('').to_numpy().astype(str); names, code = np.unique(t, return_inverse=True)
    return names, code, np.bincount(code, minlength=len(names))


def by_type(spikes, code, n):
    return np.stack([np.bincount(code, weights=spikes[:, t], minlength=n) for t in range(spikes.shape[1])], 1)


def main(grid, outdir, *checks):
    from doom_learning_v2.vision import frame_for
    from .calibration import calibrated_brain
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    g = next(r for r in load(grid) if key(r)[:2] == (D, .9))
    old = {r['noise_seed']: r['per_10ms'] for c in checks for r in load(c) if r['photoreceptor_dark_drive'] == D}
    assert set(DISCOVERY) <= set(old), 'missing stored runs for the check'
    b = calibrated_brain(photoreceptor_filter='drive', photoreceptor_dark_drive=D); b.weights_frozen = True
    b.lamina_bias = g['lamina_bias']; v0 = b.initial['v'].copy(); names, code, cells = type_table(b.ids); dark = frame_for('black')
    if not (out / 'ids.npy').exists(): np.save(out / 'ids.npy', b.ids)
    for seed in [*DISCOVERY, *HELD_OUT]:
        f = out / f'seed{seed:02d}.npz'
        if f.exists(): continue
        b.initial['v'] = (v0 + np.random.default_rng(seed).uniform(-NOISE_MV, NOISE_MV, v0.shape)).astype(v0.dtype)
        assert (b.initial['v'] < -45).all(), 'noise puts a cell above threshold'
        b.reset(); st = time.perf_counter(); x = np.zeros((BINS, b.n), np.uint8)
        for i in range(BINS):
            c = np.asarray(b.rgb_step(dark, 10, learning=False)[0]); assert c.max() < 256; x[i] = c
        if seed in old:
            for t in ('L1', 'L2', 'L3'):
                assert x[:200, code == list(names).index(t)].sum(1).tolist() == old[seed][t][:200], f'{t} differs from the stored run'
        tmp = out / f'seed{seed:02d}.partial.npz'; np.savez_compressed(tmp, spikes=x.T); os.replace(tmp, f)
        L3 = x[:, code == list(names).index('L3')].mean(1) * 100
        print(f'seed {seed} L3 start {L3[:20].mean():.1f} end {L3[-50:].mean():.1f} checked {seed in old} wall {time.perf_counter() - st:.0f}s', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--analyze':
        out = Path(sys.argv[2]); names, code, cells = type_table(np.load(out / 'ids.npy')); runs = {}
        for s in [*DISCOVERY, *HELD_OUT]:
            f = out / f'seed{s:02d}.npz'
            if f.exists(): runs[s] = by_type(np.load(f)['spikes'], code, len(names))
        r = analyze(runs, names, cells); (out / 'analysis.json').write_text(json.dumps(r, indent=1)); print(json.dumps(r, indent=1))
    else: main(*sys.argv[1:])
