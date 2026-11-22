"""Reproducible symbolic diagnostics for continuations (proxies, never quality verdicts).

All maqam statistics are 12-tone and relative to the fixed tonic reference used in
taqasim_v1 (Rast C=60, Bayati D=62). Half-flat degrees are written as 12-tone MIDI
keys in the source data (for example Rast's E half-flat appears as offset +4), so
"pitch-class agreement" can only say whether generated keys follow the TRAINING
key distribution of a maqam; it cannot verify intonation or authentic maqam
practice.
"""

from collections import Counter
import math

import numpy as np

from src import taqasim_preprocessing as P

SILENCE = (P.BREAK, 'R:r1', 'R:r2')
LARGE_LEAP = 12  # semitones


def note_offsets(tokens):
    return [int(t.split(':')[1]) for t in tokens if t.startswith('N:') and not t.startswith('N:UNK')]


def duration_bins(tokens):
    return [t.rsplit(':', 1)[1] for t in tokens if t.startswith('N:')]


def repeated_share(sequence, n=4):
    grams = [tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def longest_loop(sequence, max_period=4):
    """Most adjacent repetitions of any motif of period 1..max_period."""
    best = 1 if sequence else 0
    for period in range(1, max_period + 1):
        for start in range(len(sequence) - period):
            motif, count = sequence[start:start + period], 1
            while sequence[start + count * period:start + (count + 1) * period] == motif:
                count += 1
            best = max(best, count)
    return best


def total_variation(a, b):
    keys = set(a) | set(b)
    sa, sb = sum(a.values()), sum(b.values())
    if not sa or not sb:
        return None
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


def pitch_class_profiles(performances):
    """Training-only relative pitch-class distribution per maqam (offset mod 12)."""
    profiles = {}
    for maqam in P.MAQAMS:
        counts = Counter()
        for p in performances:
            if p['split'] != 'train':
                raise ValueError('Pitch-class profiles must be fitted on training performances only')
            if p['maqam'] == maqam:
                counts.update(o % 12 for o in note_offsets(p['tokens']))
        total = sum(counts.values())
        profiles[maqam] = {pc: counts.get(pc, 0) / total for pc in range(12)}
    return profiles


def continuation_metrics(prompt_tokens, tokens, maqam, profiles, rare_threshold=0.02):
    """One row of symbolic statistics for one continuation."""
    prompt_p, out_p = note_offsets(prompt_tokens), note_offsets(tokens)
    path = prompt_p[-1:] + out_p
    leaps = [abs(b - a) for a, b in zip(path, path[1:])]
    intervals = [b - a for a, b in zip(out_p, out_p[1:])]
    profile = profiles[maqam]
    classes = Counter(o % 12 for o in out_p)
    rare = {pc for pc, share in profile.items() if share < rare_threshold}
    low, high = (min(prompt_p), max(prompt_p)) if prompt_p else (None, None)
    centre_prompt = float(np.mean(prompt_p)) if prompt_p else 0.0
    n = len(tokens)
    return {
        'events': n, 'notes': len(out_p),
        'distinct_pitches': len(set(out_p)),
        'pitch_range': (max(out_p) - min(out_p)) if out_p else 0,
        'large_leap_fraction': float(np.mean([v >= LARGE_LEAP for v in leaps])) if leaps else 0.0,
        'mean_abs_interval': float(np.mean([abs(i) for i in intervals])) if intervals else 0.0,
        'boundary_jump': leaps[0] if leaps else 0,
        'repeated_token_4gram': repeated_share(tokens),
        'repeated_pitch_4gram': repeated_share(out_p),
        'longest_pitch_loop': longest_loop(out_p),
        'immediate_repeat_fraction': float(np.mean([i == 0 for i in intervals])) if intervals else 0.0,
        'outside_prompt_register': float(np.mean([p < low or p > high for p in out_p])) if out_p and prompt_p else 0.0,
        'register_drift': (float(np.mean(out_p)) - centre_prompt) if out_p else 0.0,
        'abs_register_drift': abs(float(np.mean(out_p)) - centre_prompt) if out_p else 0.0,
        'rest_frequency': sum(t.startswith('R:') for t in tokens) / n if n else 0.0,
        'break_frequency': tokens.count(P.BREAK) / n if n else 0.0,
        'rare_pitch_class_fraction': float(np.mean([o % 12 in rare for o in out_p])) if out_p else 0.0,
        'pitch_class_tvd_vs_training': total_variation(classes, {pc: s for pc, s in profile.items()}) if out_p else None,
        'ends_on_tonic_class': bool(out_p and out_p[-1] % 12 == 0),
        'duration_bins': dict(Counter(duration_bins(tokens))),
    }


def standardized_distance(condition_means, reference_means, reference_sds, metrics):
    """Mean |condition - human| / human SD over metrics; 0 = matches human averages."""
    parts = {}
    for metric in metrics:
        sd = reference_sds[metric]
        parts[metric] = abs(condition_means[metric] - reference_means[metric]) / (sd if sd > 1e-9 else 1.0)
    return float(np.mean(list(parts.values()))), parts


def summarize(rows, metrics):
    out = {}
    for metric in metrics:
        values = [r[metric] for r in rows if r[metric] is not None]
        out[metric] = float(np.mean(values)) if values else math.nan
        out[metric + '_sd'] = float(np.std(values)) if values else math.nan
    bins = sum((Counter(r['duration_bins']) for r in rows), Counter())
    out['duration_bins'] = dict(sorted(bins.items()))
    return out
