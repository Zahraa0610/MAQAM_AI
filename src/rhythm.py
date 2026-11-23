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


def phrase_ioi(onsets, break_gap=P.BREAK_THRESHOLD_S, offsets=None):
    """Median inter-onset interval within phrases; None if fewer than 3 usable intervals.

    Without offsets (the validated research setting), an interval longer than `break_gap` is
    treated as a phrase break. With offsets, an interval is excluded only if it contains more
    than `break_gap` of SILENCE, so slow legato melodies (long notes, no gaps) keep their pace.
    """
    if offsets is None:
        onsets = sorted(onsets)
        intervals = [b - a for a, b in zip(onsets, onsets[1:]) if 0 < b - a <= break_gap]
    else:
        notes = sorted(zip(onsets, offsets))
        intervals = [b[0] - a[0] for a, b in zip(notes, notes[1:])
                     if b[0] - a[0] > 0 and b[0] - max(a[1], a[0]) <= break_gap]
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


def scale_timeline_slots(timeline, factor):
    """Scale any sequential monophonic timeline: every note/rest slot by `factor`, BREAK slots unchanged.

    A slot runs from an item's onset to the next item's onset (or the end). Notes keep their
    gate ratio within the slot (so detached v3 notes stay detached). Works for v1 and v3 timelines.
    """
    if not math.isfinite(factor) or factor <= 0:
        raise ValueError('factor must be finite and positive')
    items = sorted([('note', n['onset'], n) for n in timeline.notes] +
                   [(s['kind'], s['onset'], s) for s in timeline.silences], key=lambda item: item[1])
    now, notes, silences = 0.0, [], []
    for i, (kind, onset, item) in enumerate(items):
        end = items[i + 1][1] if i + 1 < len(items) else timeline.duration_s
        slot = max(end - onset, 0.0)
        scaled = slot if kind == 'break' else slot * factor
        if kind == 'note':
            gate = (item['offset'] - item['onset']) / slot if slot else 1.0
            notes.append({**item, 'onset': now, 'offset': now + max(scaled * min(gate, 1.0), 1e-6)})
        else:
            silences.append({**item, 'onset': now, 'duration_s': scaled})
        now += scaled
    return R.Timeline(tuple(notes), now, tuple(silences))


def match_timeline(prompt_onsets, timeline, strength=DEFAULT_STRENGTH, max_factor=DEFAULT_MAX_FACTOR, prompt_offsets=None):
    """Pace-match an already decoded continuation (any representation).

    Pass prompt_offsets (as the website does) to measure both paces with the silence-aware rule."""
    if prompt_offsets is None:
        continuation = phrase_ioi([n['onset'] for n in timeline.notes])
    else:
        continuation = phrase_ioi([n['onset'] for n in timeline.notes], offsets=[n['offset'] for n in timeline.notes])
    info = match_factor(phrase_ioi(prompt_onsets, offsets=prompt_offsets), continuation, strength, max_factor)
    return (scale_timeline_slots(timeline, info.factor) if info.applied else timeline), info
