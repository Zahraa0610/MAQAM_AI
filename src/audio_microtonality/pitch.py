"""Pitch math, f0 tracking and note-level intonation measurement (no I/O beyond decoding audio).

Conventions (stated, then validated per recording, never assumed):
    continuous_midi = 69 + 12 * log2(f0_hz / a4_hz)        a4_hz defaults to 440
    cents_offset    = 100 * (continuous_midi - reference_midi_note)

A recording's global reference is estimated from the circular mean of all reliable frames' deviation
from the nearest semitone (`estimate_reference`). For a maqam performance that legitimately contains
quarter tones this estimate is biased toward them, so the pilot reports it from the *non*-half-flat
degrees only (`estimate_reference(..., exclude_pcs=...)`).

Heavy dependencies (librosa, torchcrepe) are imported lazily so the pure functions stay testable
without them.
"""

from dataclasses import dataclass
import math

import numpy as np

A4_HZ = 440.0


# --------------------------------------------------------------------------------------------
# Pure conversions
# --------------------------------------------------------------------------------------------

def hz_to_midi(f0_hz, a4_hz=A4_HZ):
    """Continuous MIDI pitch; NaN for non-positive or NaN frequencies."""
    f = np.asarray(f0_hz, dtype=float)
    out = np.full(f.shape, np.nan)
    ok = np.isfinite(f) & (f > 0)
    out[ok] = 69.0 + 12.0 * np.log2(f[ok] / a4_hz)
    return out if out.shape else float(out)


def midi_to_hz(midi, a4_hz=A4_HZ):
    return a4_hz * 2.0 ** ((np.asarray(midi, dtype=float) - 69.0) / 12.0)


def cents_offset(continuous_midi, reference_midi):
    return 100.0 * (np.asarray(continuous_midi, dtype=float) - np.asarray(reference_midi, dtype=float))


def nearest_key(continuous_midi):
    """Nearest 12-TET key (ties away from zero cents are irrelevant in practice)."""
    return np.rint(np.asarray(continuous_midi, dtype=float))


def fold_octave(continuous_midi, reference_midi):
    """Shift continuous pitch by whole octaves so it lies within +-6 semitones of the reference.

    Used to absorb octave errors of the tracker (and octave doublings on qanun) when measuring the
    deviation from a *known* written note. Returns (folded_pitch, octave_shift)."""
    x = np.asarray(continuous_midi, dtype=float)
    shift = np.rint((np.asarray(reference_midi, dtype=float) - x) / 12.0)
    return x + 12.0 * shift, shift


def circular_mean_cents(cents):
    """Circular mean of deviations on a 100-cent circle, in (-50, 50]."""
    c = np.asarray(cents, dtype=float)
    c = c[np.isfinite(c)]
    if c.size == 0:
        return float('nan')
    ang = 2 * np.pi * c / 100.0
    m = math.atan2(np.sin(ang).mean(), np.cos(ang).mean())
    return float(100.0 * m / (2 * np.pi))


def estimate_reference(continuous_midi, weights=None, exclude_pcs=None, tonic_pc=0):
    """Global tuning offset of a recording in cents relative to A4 = 440 Hz.

    exclude_pcs: pitch classes (relative to tonic_pc) left out, e.g. the half-flat degrees, so that
    genuine quarter tones do not pull the reference estimate."""
    x = np.asarray(continuous_midi, dtype=float)
    ok = np.isfinite(x)
    if weights is not None:
        ok &= np.asarray(weights) > 0
    x = x[ok]
    if exclude_pcs:
        pcs = (np.rint(x).astype(int) - tonic_pc) % 12
        x = x[~np.isin(pcs, list(exclude_pcs))]
    return circular_mean_cents(100.0 * (x - np.rint(x)))


# --------------------------------------------------------------------------------------------
# f0 tracking
# --------------------------------------------------------------------------------------------

@dataclass
class Contour:
    """Frame-level f0 track. f0_hz is NaN where unvoiced."""
    method: str
    times: np.ndarray
    f0_hz: np.ndarray
    voiced: np.ndarray        # bool
    confidence: np.ndarray    # 0..1 (pYIN voiced probability or CREPE periodicity)

    def midi(self, a4_hz=A4_HZ):
        return hz_to_midi(np.where(self.voiced, self.f0_hz, np.nan), a4_hz)

    def to_arrays(self):
        return {'times': self.times, 'f0_hz': self.f0_hz, 'voiced': self.voiced, 'confidence': self.confidence}

    @classmethod
    def from_arrays(cls, method, d):
        return cls(method, np.asarray(d['times']), np.asarray(d['f0_hz']), np.asarray(d['voiced']).astype(bool),
                   np.asarray(d['confidence']))


def load_audio(path_or_file, sr=22050):
    """Decode to mono float32 at `sr` (libsndfile >= 1.1 decodes MP3)."""
    import librosa
    import soundfile as sf
    y, file_sr = sf.read(path_or_file, dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if file_sr != sr:
        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y, sr


def track_pyin(y, sr, fmin=65.4, fmax=1046.5, hop=256, frame_length=2048):
    import librosa
    f0, voiced, prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop, frame_length=frame_length)
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    return Contour('pyin', times, np.asarray(f0, float), np.asarray(voiced, bool), np.nan_to_num(prob))


def track_crepe(y, sr, fmin=65.4, fmax=1046.5, hop_s=0.010, model='full', periodicity_threshold=0.5,
                device=None, batch_size=1024):
    """torchcrepe at 16 kHz with Viterbi decoding; voicing = periodicity >= threshold."""
    import librosa
    import torch
    import torchcrepe
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        sr = 16000
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    audio = torch.tensor(y, dtype=torch.float32)[None]
    hop = int(round(hop_s * sr))
    f0, per = torchcrepe.predict(audio, sr, hop, fmin, fmax, model, decoder=torchcrepe.decode.viterbi,
                                 return_periodicity=True, batch_size=batch_size, device=device)
    per = torchcrepe.filter.median(per, 3)
    f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    voiced = per >= periodicity_threshold
    times = np.arange(f0.size) * hop / sr
    return Contour(f'crepe_{model}', times, np.where(voiced, f0, np.nan), voiced, per)


def fix_octave_jumps(midi, max_run=5):
    """Replace short runs that sit ~12 semitones away from both neighbours (typical tracker octave
    errors) by their octave-corrected value. Long runs are kept: they may be real register changes."""
    x = np.array(midi, dtype=float)
    n = x.size
    i = 0
    while i < n:
        if not np.isfinite(x[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(x[j + 1]) and abs(x[j + 1] - x[j]) < 6:
            j += 1
        run = j - i + 1
        before = x[i - 1] if i > 0 and np.isfinite(x[i - 1]) else None
        after = x[j + 1] if j + 1 < n and np.isfinite(x[j + 1]) else None
        if run <= max_run and before is not None and after is not None and abs(before - after) < 6:
            ref = (before + after) / 2
            k = np.rint((ref - np.median(x[i:j + 1])) / 12.0)
            if k != 0:
                x[i:j + 1] += 12 * k
        i = j + 1
    return x


# --------------------------------------------------------------------------------------------
# Note-level stable pitch
# --------------------------------------------------------------------------------------------

def stable_note_pitch(times, midi, confidence, onset, offset, written_pitch, trim=0.2, min_conf=0.5,
                      min_frames=3, min_dur=0.08):
    """Robust static pitch of one note from frames inside [onset, offset].

    Drops the first and last `trim` fraction of the note (attack scoops and release glides), keeps
    frames with confidence >= min_conf, folds octaves toward the written pitch, then takes the median.
    Within-note variation is the interquartile range in cents (vibrato/glide indicator).
    Returns None when the note is too short or has too few reliable frames."""
    dur = offset - onset
    if dur < min_dur:
        return None
    a, b = onset + trim * dur, offset - trim * dur
    sel = (times >= a) & (times <= b) & np.isfinite(midi) & (confidence >= min_conf)
    if sel.sum() < min_frames:
        return None
    folded, shift = fold_octave(midi[sel], written_pitch)
    cents = 100.0 * (folded - written_pitch)
    q1, med, q3 = np.percentile(cents, [25, 50, 75])
    return {'stable_cents': float(med), 'iqr_cents': float(q3 - q1), 'frames': int(sel.sum()),
            'octave_folded_share': float(np.mean(shift != 0)), 'mean_confidence': float(confidence[sel].mean())}
