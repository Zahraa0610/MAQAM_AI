"""Audio/MIDI alignment by chroma DTW, plus an alignment-quality check that does not trust DTW.

DTW always returns a path, even between unrelated signals, so quality is measured independently:
after warping, the share of MIDI notes whose written pitch class matches the tracked audio pitch class
(within +-1 semitone tolerance band ignored -> exact class of the nearest key) is compared with the
same share under a random circular time shift (chance level).
"""

import numpy as np


def midi_chroma(notes, frame_times, hop_s):
    """12 x T binary-ish chroma from note dicts (onset, offset, pitch)."""
    C = np.zeros((12, frame_times.size))
    for n in notes:
        a = int(np.searchsorted(frame_times, n['onset']))
        b = max(a + 1, int(np.searchsorted(frame_times, n['offset'])))
        C[n['pitch'] % 12, a:b] += 1.0
    return C


def audio_chroma(y, sr, hop):
    import librosa
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)


def _norm(C):
    C = C + 1e-6
    return C / np.linalg.norm(C, axis=0, keepdims=True)


def dtw_align(notes, y, sr, hop=2048, band=None):
    """Return a monotone mapping function midi_time -> audio_time and the raw path (seconds)."""
    import librosa
    hop_s = hop / sr
    A = audio_chroma(y, sr, hop)
    end = max(n['offset'] for n in notes)
    mt = np.arange(int(np.ceil(end / hop_s)) + 1) * hop_s
    M = midi_chroma(notes, mt, hop_s)
    D, wp = librosa.sequence.dtw(X=_norm(M), Y=_norm(A), metric='cosine', subseq=True,
                                 global_constraints=band is not None, band_rad=band or 0.25)
    wp = wp[::-1]
    m_s, a_s = wp[:, 0] * hop_s, wp[:, 1] * hop_s
    # collapse duplicates to a strictly increasing map
    um, idx = np.unique(m_s, return_index=True)
    ua = np.maximum.accumulate(a_s[idx])

    def warp(t):
        return np.interp(t, um, ua)
    return warp, np.stack([m_s, a_s], 1)


def pitch_class_agreement(notes, times, midi, confidence, warp=None, offset_s=0.0, min_conf=0.5):
    """Share of notes (>= 3 reliable frames) whose median tracked pitch class equals the written one."""
    hits = total = 0
    for n in notes:
        a, b = n['onset'], n['offset']
        if warp is not None:
            a, b = float(warp(a)), float(warp(b))
        a, b = a + offset_s, b + offset_s
        d = b - a
        sel = (times >= a + 0.2 * d) & (times <= b - 0.2 * d) & np.isfinite(midi) & (confidence >= min_conf)
        if sel.sum() < 3:
            continue
        total += 1
        hits += int(int(np.rint(np.median(midi[sel]))) % 12 == n['pitch'] % 12)
    return (hits / total if total else float('nan')), total
