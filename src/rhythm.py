"""Bounded inference-time pace matching for generated continuations (no retraining).

Why: the training performances play 2.8-7.4 notes/s (median 5.1). A slower prompt is
tokenized correctly into long duration classes, but the model only partly follows it
and drifts back toward its training tempo. This module rescales the DECODED timing of
a continuation toward the prompt's pace:

  factor = clip((prompt IOI / continuation IOI) ** strength, 1/max_factor, max_factor)

where IOI is a robust median inter-onset interval inside phrases (gaps longer than the
BREAK threshold are ignored). Every note and rest duration is multiplied by the same
factor, so relative durations are preserved; BREAKs (phrase boundaries) keep their
decoded length. Pitches and the event sequence never change, and the continuation stays
monophonic (notes remain strictly sequential), so no overlaps or negative durations
can appear.
"""

from dataclasses import dataclass
import math

import numpy as np

from src import playback as R
from src import taqasim_preprocessing as P

DEFAULT_STRENGTH = 1.0
DEFAULT_MAX_FACTOR = 2.5


@dataclass(frozen=True)
class RhythmMatch:
    factor: float
    prompt_ioi_s: float | None
    continuation_ioi_s: float | None
    clamped: bool
    applied: bool

    def as_dict(self):
        return {'factor': self.factor, 'prompt_ioi_s': self.prompt_ioi_s,
                'continuation_ioi_s': self.continuation_ioi_s, 'clamped': self.clamped, 'applied': self.applied}


def phrase_ioi(onsets, break_gap=P.BREAK_THRESHOLD_S):
    """Median inter-onset interval within phrases; None if fewer than 3 usable intervals."""
    onsets = sorted(onsets)
    intervals = [b - a for a, b in zip(onsets, onsets[1:]) if 0 < b - a <= break_gap]
    return float(np.median(intervals)) if len(intervals) >= 3 else None


def match_factor(prompt_ioi, continuation_ioi, strength=DEFAULT_STRENGTH, max_factor=DEFAULT_MAX_FACTOR):
    if not 0 <= strength <= 1 or not math.isfinite(max_factor) or max_factor < 1:
        raise ValueError('strength must be in [0, 1] and max_factor >= 1')
    if not prompt_ioi or not continuation_ioi:
        return RhythmMatch(1.0, prompt_ioi, continuation_ioi, False, False)
    raw = (prompt_ioi / continuation_ioi) ** strength
    factor = min(max(raw, 1 / max_factor), max_factor)
    return RhythmMatch(float(factor), prompt_ioi, continuation_ioi, not math.isclose(raw, factor), True)


def decoded_durations(tokens, maqam, edges, decoder=None):
    return [P.decode_duration(t, edges) if decoder is None else decoder(t, maqam) for t in tokens]


def scaled_timeline(tokens, maqam, edges, decoder=None, factor=1.0, velocity=80):
    """Like playback.token_timeline, with notes and rests scaled by `factor` and BREAKs kept."""
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('factor must be finite and positive')
    now, notes, silences = 0.0, [], []
    for token, seconds in zip(tokens, decoded_durations(tokens, maqam, edges, decoder)):
        if token == P.BREAK:
            silences.append({'kind': 'break', 'onset': now, 'duration_s': seconds})
            now += seconds
            continue
        duration = seconds * factor
        if token.startswith('N:'):
            pitch = P.TONIC_REFERENCE[maqam] + int(token.split(':')[1])
            notes.append({'onset': now, 'offset': now + duration, 'pitch': pitch, 'velocity': velocity})
        elif token.startswith('R:'):
            silences.append({'kind': 'rest', 'onset': now, 'duration_s': duration})
        else:
            raise ValueError(f'Unrenderable token: {token}')
        now += duration
    return R.Timeline(tuple(notes), now, tuple(silences))


def match(prompt_onsets, tokens, maqam, edges, decoder=None, strength=DEFAULT_STRENGTH, max_factor=DEFAULT_MAX_FACTOR):
    """Return (adjusted Timeline, RhythmMatch) for one continuation."""
    plain = scaled_timeline(tokens, maqam, edges, decoder, 1.0)
    info = match_factor(phrase_ioi(prompt_onsets), phrase_ioi([n['onset'] for n in plain.notes]), strength, max_factor)
    return (scaled_timeline(tokens, maqam, edges, decoder, info.factor) if info.applied else plain), info
