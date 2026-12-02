"""Degree-level intonation from octave-wrapped pitch histograms (real acoustic recordings).

Measurement, not modelling:
1. 240-bin pitch-class histogram (5 cents/bin, bin i centred on 5*i cents above A = 110 Hz, linear
   interpolation between bins) -- identical to MaqamNet's `pc_hist_240` so oud and Cairo agree.
2. Tonic located with a template of the *stable* degrees only. The half-flat degree being measured is
   never part of the template, so its measured position cannot be pulled toward a theory value.
3. Each degree's position = argmax of the smoothed histogram inside a search window around the
   written 12-TET key, refined by parabolic interpolation; reported as cents vs that key.

A histogram peak is dwell-weighted pitch: close to the stable note pitch (vibrato is centred, glides
are brief) but not identical to a note-level median. This is stated wherever results are used.
"""

import numpy as np

BINS = 240
CENTS_PER_BIN = 1200 / BINS
REF_HZ = 110.0

# Stable (non-half-flat) degrees in cents above the tonic, written 12-TET positions.
STABLE = {'Rast': (0, 200, 500, 700, 900), 'Bayati': (0, 300, 500, 700, 800, 1000)}
# Degrees measured: name -> (written 12-TET cents above tonic, window low, window high) in cents relative
# to the written key. Run 2 rule (2026-12-02, fixed after run 1 showed F-shoulder captures, see
# docs/AUDIO_MICROTONALITY_EXPERIMENT.md): every window stops >= 40 cents short of an adjacent degree
# of the maqam, so a neighbour's shoulder cannot be the argmax. Half-flats: -75..+40 (a written E
# with F 100 cents above). Run 1 used symmetric +-90 (half-flats) / +-50 windows.
DEGREES = {
    'Rast': {'I': (0, -30, 30), 'II': (200, -50, 50), 'III (segah, half-flat)': (400, -75, 40),
             'IV': (500, -40, 50), 'V': (700, -50, 50), 'VI': (900, -50, 50),
             'VII (awj, half-flat)': (1100, -75, 40), 'VII (ajam)': (1000, -40, 25)},
    'Bayati': {'I': (0, -30, 30), 'II (segah, half-flat)': (200, -75, 40), 'III': (300, -40, 50),
               'IV': (500, -50, 50), 'V': (700, -50, 50), 'VI': (800, -50, 40), 'VII': (1000, -50, 50)},
}
HALF_FLATS = {'Rast': ('III (segah, half-flat)', 'VII (awj, half-flat)'), 'Bayati': ('II (segah, half-flat)',)}
RULE_B = {('Rast', 'III (segah, half-flat)'): -46.0, ('Rast', 'VII (awj, half-flat)'): -50.0,
          ('Bayati', 'II (segah, half-flat)'): -50.0}   # src/microtonal/maqam_tuning.PROVISIONAL_DIARMAQAR


def pc_histogram(f0_hz, ref_hz=REF_HZ, fmin=60.0, fmax=1200.0):
    f = np.asarray(f0_hz, float)
    f = f[np.isfinite(f) & (f >= fmin) & (f <= fmax)]
    h = np.zeros(BINS)
    if f.size == 0:
        return h
    bf = ((1200.0 * np.log2(f / ref_hz)) % 1200.0) / CENTS_PER_BIN
    lo = np.floor(bf).astype(int) % BINS
    frac = bf - np.floor(bf)
    np.add.at(h, lo, 1 - frac)
    np.add.at(h, (lo + 1) % BINS, frac)
    return h


def smooth(h, sigma_bins=2.0):
    """Circular Gaussian smoothing (sigma 2 bins = 10 cents)."""
    k = np.arange(-4 * int(np.ceil(sigma_bins)), 4 * int(np.ceil(sigma_bins)) + 1)
    w = np.exp(-0.5 * (k / sigma_bins) ** 2)
    w /= w.sum()
    return sum(wi * np.roll(h, -ki) for ki, wi in zip(k, w))


def _template(maqam, sigma_cents=15.0, tonic_weight=2.0):
    x = np.arange(BINS) * CENTS_PER_BIN
    t = np.zeros(BINS)
    for d in STABLE[maqam]:
        dist = np.minimum(np.abs(x - d), 1200 - np.abs(x - d))
        t += (tonic_weight if d == 0 else 1.0) * np.exp(-0.5 * (dist / sigma_cents) ** 2)
    return t / np.linalg.norm(t)


def estimate_tonic(hist, maqam):
    """Tonic pitch class in cents above A (0..1200), from the stable-degree template only.

    Coarse: best circular shift of the template. Fine: parabolic peak of the histogram within
    +-25 cents of the coarse tonic."""
    h = smooth(hist)
    t = _template(maqam)
    scores = np.array([np.dot(np.roll(h, -s), t) for s in range(BINS)])
    s = int(np.argmax(scores))
    return refine_peak(h, s * CENTS_PER_BIN, 25.0)


def refine_peak(h, centre_cents, half_width_cents, high_cents=None, return_info=False):
    """Position (cents, circular) of the maximum of `h` within [centre - half_width, centre + high]
    (high defaults to half_width), parabolic refinement.

    With return_info=True also returns whether the maximum is an interior local maximum: at least
    10 cents from both window edges and higher than the histogram at both edges. A maximum that
    fails this is a neighbour's shoulder or a flat region, not a peak."""
    high_cents = half_width_cents if high_cents is None else high_cents
    c = centre_cents / CENTS_PER_BIN
    idx = np.arange(int(np.floor(c - half_width_cents / CENTS_PER_BIN)),
                    int(np.ceil(c + high_cents / CENTS_PER_BIN)) + 1)
    vals = h[idx % BINS]
    k = int(np.argmax(vals))
    i = idx[k]
    if 0 < k < len(idx) - 1:
        y0, y1, y2 = vals[k - 1], vals[k], vals[k + 1]
        den = y0 - 2 * y1 + y2
        delta = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        delta = 0.0
    pos = float(((i + delta) * CENTS_PER_BIN) % 1200.0)
    if not return_info:
        return pos
    margin = int(round(10 / CENTS_PER_BIN))
    interior = margin <= k <= len(idx) - 1 - margin and vals[k] > vals[0] and vals[k] > vals[-1]
    return pos, bool(interior)


def circ_diff(a, b, period=1200.0):
    """Signed circular difference a - b in (-period/2, period/2]."""
    d = (np.asarray(a, float) - np.asarray(b, float) + period / 2) % period - period / 2
    return d


def measure_degrees(hist, maqam, tonic_cents=None):
    """Return {'tonic_cents': ..., degree: {'offset_cents', 'peak_share', 'at_edge'}}.

    offset_cents = measured position - written 12-TET position (relative to the tonic).
    peak_share = histogram mass within +-25 cents of the measured peak (a reliability indicator)."""
    h = smooth(hist)
    total = h.sum()
    tonic = estimate_tonic(hist, maqam) if tonic_cents is None else float(tonic_cents) % 1200
    out = {'tonic_cents': tonic}
    for name, (written, lo, hi) in DEGREES[maqam].items():
        centre = (tonic + written) % 1200
        pos, interior = refine_peak(h, centre, -lo, hi, return_info=True)
        off = float(circ_diff(pos, centre))
        idx = (np.round(pos / CENTS_PER_BIN).astype(int) + np.arange(-5, 6)) % BINS
        out[name] = {'offset_cents': off, 'peak_share': float(h[idx].sum() / total) if total else 0.0,
                     'at_edge': not interior}
    return out
