"""Autoregressive-drift measures for v3 continuations (pure numpy; no project imports beyond v3).

Shared by the fine-tuning probe (src/v3/finetune.py, also run on Colab) and the local evaluation
(src/v3/finetune_evaluate.py), so both use exactly one definition of every number.

All pitch classes are 12-tone offsets from the fixed tonic reference (Rast C, Bayati D), as stored in
the data. "Characteristic" classes are each maqam's less-common TRAINING classes (src.v3.train.rare_classes,
threshold 2.5%: Bayati +1, +4, +6, +11, i.e. the Hijaz/Saba colours of the audit). They are descriptive
statistics, not musical rules: nothing here is used to steer generation.
"""

from collections import Counter

import numpy as np

LARGE_LEAP = 12      # semitones; same as src.musical_metrics.LARGE_LEAP
WIDE_LEAP = 7        # a fifth or more
POSITION_BIN = 8     # events per position bin


def events(tokens):
    """v3 token strings -> list of events: ('note', pitch|None) / ('rest',) / ('break',).

    A note counts once its duration token arrives (an incomplete trailing pitch is dropped, as in
    representation.decode). P:UNK notes are kept as pitch None so event positions stay aligned."""
    out, pending = [], False
    pitch = None
    for t in tokens:
        if t.startswith('P:'):
            pending, pitch = True, (None if t == 'P:UNK' else int(t[2:]))
        elif t.startswith('D:'):
            if pending:
                out.append(('note', pitch))
            pending = False
        elif t.startswith('R:'):
            out.append(('rest',))
        elif t.startswith('B:'):
            out.append(('break',))
    return out


def pitches(event_list):
    return [e[1] for e in event_list if e[0] == 'note' and e[1] is not None]


def repeated_share(sequence, n=4):
    """Share of n-grams that repeat an earlier n-gram (src.musical_metrics.repeated_share)."""
    grams = [tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def longest_loop(sequence, max_period=4):
    """Most adjacent repetitions of any motif of period 1..max_period (src.musical_metrics.longest_loop)."""
    best = 1 if sequence else 0
    for period in range(1, max_period + 1):
        for start in range(len(sequence) - period):
            motif, count = sequence[start:start + period], 1
            while sequence[start + count * period:start + (count + 1) * period] == motif:
                count += 1
            best = max(best, count)
    return best


def class_distribution(pitch_list):
    counts = np.bincount([p % 12 for p in pitch_list], minlength=12).astype(float)
    return counts / counts.sum() if counts.sum() else None


def tvd(p, q):
    if p is None or q is None:
        return None
    return float(0.5 * np.abs(np.asarray(p) - np.asarray(q)).sum())


def share(pitch_list, classes):
    return float(np.mean([p % 12 in classes for p in pitch_list])) if pitch_list else None


def continuation_measures(prompt_events, cont_events, characteristic, profile):
    """One row of drift measures for one continuation.

    prompt_events / cont_events: outputs of events() (or the same layout built from data);
    characteristic: set of pitch classes; profile: length-12 training pitch-class distribution."""
    prompt_p, cont_p = pitches(prompt_events), pitches(cont_events)
    path = prompt_p[-1:] + cont_p
    leaps = [abs(b - a) for a, b in zip(path, path[1:])]
    intervals = [abs(b - a) for a, b in zip(cont_p, cont_p[1:])]
    n = len(cont_events)
    half = cont_events[n // 2:]
    late_p = pitches(half)
    low, high = (min(prompt_p), max(prompt_p)) if prompt_p else (None, None)
    centre = float(np.mean(prompt_p)) if prompt_p else None
    row = {
        'events': n, 'notes': len(cont_p),
        'characteristic_share': share(cont_p, characteristic),
        'characteristic_share_late': share(late_p, characteristic),          # second half of the continuation
        'prompt_characteristic_share': share(prompt_p, characteristic),
        'pc_tvd_training': tvd(class_distribution(cont_p), profile),
        'pc_tvd_training_late': tvd(class_distribution(late_p), profile),
        'pc_tvd_prompt': tvd(class_distribution(cont_p), class_distribution(prompt_p)),
        'repeated_pitch_4gram': repeated_share(cont_p),
        'longest_pitch_loop': longest_loop(cont_p),
        'distinct_pitch_ratio': len(set(cont_p)) / len(cont_p) if cont_p else None,
        'step_fraction': float(np.mean([1 <= i <= 2 for i in intervals])) if intervals else None,
        'immediate_repeat_fraction': float(np.mean([i == 0 for i in intervals])) if intervals else None,
        'large_leap_fraction': float(np.mean([v >= LARGE_LEAP for v in leaps])) if leaps else None,
        'wide_leap_fraction': float(np.mean([v >= WIDE_LEAP for v in leaps])) if leaps else None,
        'boundary_jump': leaps[0] if leaps else None,
        'outside_prompt_register': float(np.mean([p < low or p > high for p in cont_p])) if cont_p and prompt_p else None,
        'abs_register_drift': abs(float(np.mean(cont_p)) - centre) if cont_p and prompt_p else None,
        'abs_register_drift_late': abs(float(np.mean(late_p)) - centre) if late_p and prompt_p else None,
        'rest_ratio': sum(e[0] == 'rest' for e in cont_events) / n if n else None,
        'break_ratio': sum(e[0] == 'break' for e in cont_events) / n if n else None,
    }
    for start in range(0, n, POSITION_BIN):
        row[f'characteristic_share_{start + 1}_{start + POSITION_BIN}'] = share(
            pitches(cont_events[start:start + POSITION_BIN]), characteristic)
    return row


def arrays_to_events(arrays, start, end):
    """Data events [start, end) of a performance (representation.performance_arrays layout)."""
    out = []
    for i in range(start, min(end, len(arrays['kind']))):
        kind = int(arrays['kind'][i])
        out.append(('note', int(arrays['pitch'][i])) if kind == 0 else ('rest',) if kind == 1 else ('break',))
    return out


def training_profiles(train_performances):
    """Per maqam, length-12 pitch-class distribution of TRAINING notes."""
    out = {}
    for maqam in sorted({p['maqam'] for p in train_performances}):
        counts = Counter()
        for p in train_performances:
            if p['split'] != 'train':
                raise ValueError('profiles must be fitted on training performances only')
            if p['maqam'] == maqam:
                a = p['arrays']
                counts.update((a['pitch'][a['kind'] == 0] % 12).tolist())
        total = sum(counts.values())
        out[maqam] = np.array([counts.get(pc, 0) / total for pc in range(12)])
    return out
