"""EXPERIMENTAL expressive pitch-bend layer (vibrato and glides), separate from static maqam tuning.

Professor feedback: "pitch bends make generated melodies sound more like Arabic music". This module
adds DYNAMIC pitch movement to notes that the models already generated; it never changes a note's key,
onset, offset or velocity, and it is independent of the static tuning in src/microtonal (the two add).

Where the numbers come from (docs/EXPRESSIVE_PITCH_BEND_STUDY.md, src/pitchbend_study.py):
* Only TRAINING performances are used. In the Taqasim MIDI, pitch bends occur only in some "Johnny"
  recordings (20 of 139 training performances, mostly violin); the "Rami" files contain no bend data at all.
  Bends there are ornaments (vibrato, glides), not static microtonal offsets: at note onset the bend is
  0 cents on half-flat degrees in more than 99 % of notes.
* Rates are estimated per context (duration class x phrase-final or not) from notes in those 20
  performances, with back-off to the duration class when a cell has fewer than MIN_CELL notes.
* Vibrato uses the training medians of rate, half peak-to-peak depth and onset delay. The source vibrato is
  centred above the written note (median about +40 cents), most likely a transcription artefact; we use a
  zero-mean sinusoid so the perceived pitch centre stays where static tuning puts it.
* A glide is a short late-note inflection with the training median size and delay. Its direction is the
  training majority direction (upward in these recordings); glides are NOT aimed at the next note, because
  only about a third of training glides move toward it. If no direction has a 60 % majority, glides are omitted.

Decisions are seeded (numpy Generator([seed, note index])), so identical notes and seed give identical
trajectories. The total bend (static cents + ornament) is clamped to the ±2-semitone MIDI bend range.
"""

from collections import Counter, defaultdict
import io
import json
import math
from pathlib import Path
import zipfile
import zlib

import numpy as np

PROFILE_PATH = Path('models/pitchbend_v1/expression_profile.json')
DURATION_EDGES = (0.15, 0.40)            # short < 0.15 s <= mid < 0.40 s <= long
MIN_CELL = 30
STEPS_PER_CYCLE = 12
BEND_LIMIT_CENTS = 199.0                 # ±2 semitones (RPN 0), minus a margin
MIN_ORNAMENT_CENTS = 5.0


def duration_class(seconds):
    return 'short' if seconds < DURATION_EDGES[0] else 'mid' if seconds < DURATION_EDGES[1] else 'long'


# ------------------------------------------------------------------ reading source bends

def bend_range_semitones(midi):
    semis = 2
    for track in midi.tracks:
        state = {}
        for msg in track:
            if msg.type == 'control_change':
                state[msg.control] = msg.value
                if msg.control == 6 and state.get(101) == 0 and state.get(100) == 0:
                    semis = msg.value
    return semis


def notes_with_bends(midi):
    """Notes (onset, offset, channel, pitch) with the bend trajectory active during each note, in cents.

    trajectory = [(seconds from onset, cents)], starting with the value active at onset.
    """
    semis = bend_range_semitones(midi)
    now, active, notes, bends = 0.0, {}, [], defaultdict(list)
    for msg in midi:
        now += msg.time
        if msg.type == 'pitchwheel':
            bends[msg.channel].append((now, msg.pitch / 8192 * semis * 100))
        elif msg.type == 'note_on' and msg.velocity > 0:
            active[(msg.channel, msg.note)] = now
        elif msg.type in ('note_off', 'note_on') and (msg.channel, msg.note) in active:
            start = active.pop((msg.channel, msg.note))
            notes.append((start, now, msg.channel, msg.note))
    notes.sort()
    out = []
    for onset, offset, channel, pitch in notes:
        before = [c for t, c in bends[channel] if t <= onset]
        trajectory = [(0.0, before[-1] if before else 0.0)] + [(t - onset, c) for t, c in bends[channel] if onset < t < offset]
        out.append({'onset': onset, 'offset': offset, 'channel': channel, 'pitch': pitch, 'trajectory': trajectory})
    return out, semis


def classify(trajectory, duration):
    """none / static / vibrato / glide, plus measured features (same rule for data and rendered output)."""
    cents = [c for _, c in trajectory]
    peak = max(abs(c) for c in cents)
    if peak < MIN_ORNAMENT_CENTS:
        return {'type': 'none'}
    spread = max(cents) - min(cents)
    reversals = sum(1 for a, b, c in zip(cents, cents[1:], cents[2:]) if (b - a) * (c - b) < 0)
    moving = [t for t, c in trajectory[1:] if abs(c - cents[0]) >= MIN_ORNAMENT_CENTS]
    delay = (moving[0] / duration) if moving and duration > 0 else 0.0
    if spread < 10:
        return {'type': 'static', 'cents': float(np.mean(cents))}
    if reversals >= 2:
        return {'type': 'vibrato', 'depth': spread / 2, 'rate': reversals / 2 / duration if duration else 0.0,
                'delay': min(1.0, delay), 'centre': float(np.mean(cents))}
    return {'type': 'glide', 'start': cents[0], 'end': cents[-1], 'delay': min(1.0, delay)}


# ------------------------------------------------------------------ profile (training only)

def note_contexts(notes):
    """Duration class, phrase-final flag (gap > 1 s or last note) and next interval for each note."""
    out = []
    for i, n in enumerate(notes):
        nxt = notes[i + 1] if i + 1 < len(notes) else None
        final = nxt is None or nxt['onset'] - n['offset'] > 1.0
        out.append({'duration_class': duration_class(n['offset'] - n['onset']), 'phrase_final': final,
                    'next_interval': (nxt['pitch'] - n['pitch']) if nxt and not final else None})
    return out


def fit_profile(performances, zip_path):
    """Ornament rates and parameters from the bend-bearing TRAINING performances."""
    import mido
    if any(p['split'] != 'train' for p in performances):
        raise ValueError('The expression profile must be fitted on training performances only')
    archive = zipfile.ZipFile(zip_path)
    cells, vib, glide, used = defaultdict(Counter), [], [], []
    for p in performances:
        notes, _ = notes_with_bends(mido.MidiFile(file=io.BytesIO(archive.read(p['archive_path']))))
        if not any(abs(c) >= MIN_ORNAMENT_CENTS for n in notes for _, c in n['trajectory']):
            continue      # no bend data recorded in this file: not evidence of "no ornament"
        used.append(p['performance_id'])
        for n, ctx in zip(notes, note_contexts(notes)):
            kind = classify(n['trajectory'], n['offset'] - n['onset'])
            for key in (f"{ctx['duration_class']}|{'final' if ctx['phrase_final'] else 'inner'}", ctx['duration_class']):
                cells[key]['notes'] += 1
                cells[key][kind['type']] += 1
            if kind['type'] == 'vibrato':
                vib.append(kind)
            elif kind['type'] == 'glide':
                glide.append({**kind, 'next_interval': ctx['next_interval']})
    med = lambda xs: float(np.median(xs)) if xs else None
    aligned = [g for g in glide if g['next_interval']]
    toward = [np.sign(g['end'] - g['start']) == np.sign(g['next_interval']) for g in aligned]
    profile = {
        'version': 1, 'status': 'experimental', 'reviewed_by_expert': False,
        'fitted_on': f'{len(used)} bend-bearing training performances (of {len(performances)})',
        'performances_used': used, 'duration_edges_s': list(DURATION_EDGES), 'min_cell': MIN_CELL,
        'rates': {k: {'notes': c['notes'], 'vibrato': c['vibrato'] / c['notes'], 'glide': c['glide'] / c['notes'],
                      'static': c['static'] / c['notes']} for k, c in sorted(cells.items())},
        'vibrato': {'count': len(vib), 'rate_hz': med([v['rate'] for v in vib]), 'depth_cents': med([v['depth'] for v in vib]),
                    'delay_fraction': med([v['delay'] for v in vib]), 'source_centre_cents': med([v['centre'] for v in vib])},
        'glide': {'count': len(glide), 'end_cents': med([abs(g['end'] - g['start']) for g in glide]),
                  'upward_share': float(np.mean([g['end'] > g['start'] for g in glide])) if glide else None,
                  'delay_fraction': med([g['delay'] for g in glide]),
                  'toward_next_note_share': float(np.mean(toward)) if toward else None,
                  'with_next_note': len(aligned)},
    }
    return profile


def load_profile(path=PROFILE_PATH):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


# ------------------------------------------------------------------ rendering plan

def rates_for(profile, ctx):
    cell = profile['rates'].get(f"{ctx['duration_class']}|{'final' if ctx['phrase_final'] else 'inner'}")
    if not cell or cell['notes'] < profile['min_cell']:
        cell = profile['rates'].get(ctx['duration_class'], {'vibrato': 0.0, 'glide': 0.0})
    return cell['vibrato'], cell['glide']


def plan(notes, profile, seed=0, static_cents=None):
    """Per-note ornament: {'type', 'bend': [(seconds from onset, cents relative to the static tuning)]}.

    notes: dicts with onset, offset, pitch (MIDI). static_cents: optional per-note static offsets, used
    only to keep the total within the MIDI bend range.
    """
    if profile is None:
        return [{'type': 'none', 'bend': []} for _ in notes]
    static_cents = static_cents or [0.0] * len(notes)
    out = []
    for i, (n, ctx) in enumerate(zip(notes, note_contexts(notes))):
        duration = n['offset'] - n['onset']
        p_vib, p_glide = rates_for(profile, ctx)
        u = np.random.default_rng([seed, i]).random()
        headroom = BEND_LIMIT_CENTS - abs(static_cents[i])
        if u < p_vib and duration >= 1 / profile['vibrato']['rate_hz']:
            v = profile['vibrato']
            depth = min(v['depth_cents'], headroom)
            start, period = v['delay_fraction'] * duration, 1 / v['rate_hz']
            times = np.arange(start, duration, period / STEPS_PER_CYCLE)
            fade = np.clip((times - start) / period, 0, 1)
            cents = depth * fade * np.sin(2 * np.pi * v['rate_hz'] * (times - start))
            out.append({'type': 'vibrato', 'bend': [(round(float(t), 4), round(float(c), 2)) for t, c in zip(times, cents)]})
        elif u < p_vib + p_glide and glide_direction(profile):
            g = profile['glide']
            size = min(g['end_cents'], headroom)
            sign = glide_direction(profile)
            start = g['delay_fraction'] * duration
            steps = np.linspace(start, max(start, duration - 0.005), 6)
            cents = sign * size * (steps - start) / max(1e-6, steps[-1] - start)
            out.append({'type': 'glide', 'bend': [(round(float(t), 4), round(float(c), 2)) for t, c in zip(steps, cents)]})
        else:
            out.append({'type': 'none', 'bend': []})
    return out


def glide_direction(profile, majority=0.6):
    """+1 / -1 if training glides have a clear majority direction, else 0 (glides are then omitted)."""
    up = profile['glide'].get('upward_share')
    if up is None:
        return 0
    return 1 if up >= majority else -1 if up <= 1 - majority else 0


def seed_for(notes):
    """Deterministic seed from the notes themselves (same notes -> same ornaments)."""
    key = ';'.join(f"{n['pitch']}:{n['onset']:.4f}:{n['offset']:.4f}" for n in notes)
    return zlib.crc32(key.encode())


def attach(notes, ornaments, static_cents=None):
    """Notes with 'cents' (static) and 'bend' (dynamic, relative) ready for src.microtonal.render."""
    static_cents = static_cents or [0.0] * len(notes)
    return [{**n, 'cents': float(c), 'bend': o['bend']} for n, o, c in zip(notes, ornaments, static_cents)]
