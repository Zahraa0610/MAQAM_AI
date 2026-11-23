"""taqasim_v3 event representation (pure numpy; no project imports).

Each v1 event becomes one v3 event, in the same order (so frozen v1 task indices
still point at the same musical events):

  note  -> P:<pitch offset>  D:<bin><articulation>    (two tokens)
  rest  -> R:<bin>                                     (one token)
  break -> B:<bin>                                     (one token)

Differences from v1 (all fitted on TRAINING performances only):
  * 16 log-spaced note-duration bins from the 0.5th to the 99.9th percentile (v1: 8 bins,
    1st-99th), so long held notes (~1-3 s) get their own classes;
  * articulation: 's' (detached) when the v1 preprocessing merged a silent gap of at least
    DETACHED_GAP_S into the note's inter-onset duration, else 'l' (legato);
  * 3 rest bins (v1: 2) and 3 phrase-break length bins (v1: one fixed BREAK);
  * a causal local-tempo bucket per event (median within-phrase IOI of the previous
    TEMPO_WINDOW notes) used as a conditioning input, not a predicted token.
Pitch offsets are relative to the same fixed tonic references as v1 (Rast C4, Bayati D4).
"""

import math

import numpy as np

VERSION = 'taqasim_v3'
PAD, BOS, EOS = '<PAD>', '<BOS>', '<EOS>'
SPECIALS = [PAD, BOS, EOS]
MAQAM_TO_ID = {'Bayati': 0, 'Rast': 1}
TONIC_REFERENCE = {'Rast': 60, 'Bayati': 62}
NOTE_BINS = 16
NOTE_PERCENTILES = (0.5, 99.9)
DETACHED_GAP_S = 0.05
REST_EDGES = (0.2, 0.35, 0.6, 1.0)          # v1 rests are 0.2 < gap <= 1.0 s
BREAK_EDGES = (1.0, 2.0, 4.0, math.inf)     # v1 breaks are gaps > 1.0 s
TEMPO_WINDOW = 16
TEMPO_MIN_NOTES = 4
# Fixed (not fitted) within-phrase IOI edges in seconds: training phrases sit at roughly
# 0.09-0.15 s, so fitted quantiles would lump every slow melody (e.g. a 0.34 s upload) into
# one bucket. Time-stretch augmentation populates the slow buckets during training.
TEMPO_EDGES_S = (0.08, 0.10, 0.125, 0.16, 0.21, 0.28, 0.37)
TEMPO_BUCKETS = len(TEMPO_EDGES_S) + 1       # plus id 0 = "not enough history yet"
PHRASE_GAP_S = 1.0
KINDS = {'note': 0, 'rest': 1, 'break': 2}


def build_vocabulary(pitch_offsets):
    tokens = list(SPECIALS)
    tokens += [f'P:{o:+d}' for o in sorted(pitch_offsets)] + ['P:UNK']
    tokens += [f'D:{b:02d}{a}' for b in range(1, NOTE_BINS + 1) for a in 'ls']
    tokens += [f'R:{b}' for b in range(1, len(REST_EDGES))]
    tokens += [f'B:{b}' for b in range(1, len(BREAK_EDGES))]
    return {t: i for i, t in enumerate(tokens)}


def performance_arrays(performance):
    """Numpy event arrays from one exported taqasim_v1 performance (columnar events)."""
    ev = performance['events']
    kinds = np.array([KINDS[k] for k in ev['kind']], dtype=np.int8)
    seconds = np.asarray(ev['duration_s'], dtype=float)
    pitch = np.array([p if p is not None else 0 for p in ev['pitch_offset']], dtype=np.int16)
    onset = np.asarray(ev['onset_s'], dtype=float)
    offset = np.array([o if o is not None else np.nan for o in ev['offset_s']], dtype=float)
    basis = ev['duration_basis']
    gap = np.where(kinds == 0, seconds - (offset - onset), 0.0)
    detached = np.array([b == 'ioi' for b in basis]) & (np.nan_to_num(gap) >= DETACHED_GAP_S)
    arrays = {'kind': kinds, 'seconds': seconds, 'pitch': pitch, 'detached': detached, 'onset': onset,
              'sounding': np.where(kinds == 0, offset - onset, 0.0)}
    arrays['tempo_s'] = local_tempo(arrays)  # uniform stretching scales it exactly: tempo(s) = s * tempo(1)
    return arrays


def local_tempo(arrays, stretch=1.0):
    """Causal median within-phrase IOI (seconds) of up to TEMPO_WINDOW notes BEFORE each event.

    NaN where fewer than TEMPO_MIN_NOTES intervals are available. A phrase break resets
    the history (tempo is measured inside phrases)."""
    kinds, seconds = arrays['kind'], arrays['seconds'] * stretch
    out = np.full(len(kinds), np.nan)
    history = []
    for i, kind in enumerate(kinds):
        if len(history) >= TEMPO_MIN_NOTES:
            out[i] = float(np.median(history[-TEMPO_WINDOW:]))
        if kind == 0:
            history.append(seconds[i])
        elif kind == 2:
            history = []
    return out


def fit(train_performances):
    """All bins, decoding medians and tempo edges from training performances only."""
    if any(p['split'] != 'train' for p in train_performances):
        raise ValueError('v3 statistics may only be fitted on training performances')
    arrays = [performance_arrays(p) for p in train_performances]
    notes = np.concatenate([a['seconds'][a['kind'] == 0] for a in arrays])
    low, high = np.percentile(notes, NOTE_PERCENTILES)
    edges = np.geomspace(low, high, NOTE_BINS + 1)
    stats = {'note_edges_s': edges.tolist(), 'rest_edges_s': list(REST_EDGES),
             'break_edges_s': [e if math.isfinite(e) else None for e in BREAK_EDGES]}
    note_bins = np.concatenate([note_bin(a['seconds'][a['kind'] == 0], edges) for a in arrays])
    stats['note_medians_s'] = [float(np.median(notes[note_bins == b])) if np.any(note_bins == b)
                               else float(math.sqrt(edges[b - 1] * edges[b])) for b in range(1, NOTE_BINS + 1)]
    for kind, name, edge_list in ((1, 'rest', REST_EDGES), (2, 'break', BREAK_EDGES)):
        values = np.concatenate([a['seconds'][a['kind'] == kind] for a in arrays])
        bins = np.clip(np.searchsorted(edge_list, values, side='left'), 1, len(edge_list) - 1)
        stats[f'{name}_medians_s'] = [float(np.median(values[bins == b])) if np.any(bins == b) else
                                      float(edge_list[b - 1] * 1.5) for b in range(1, len(edge_list))]
    gate = np.concatenate([(a['sounding'] / a['seconds'])[(a['kind'] == 0) & a['detached']] for a in arrays])
    stats['detached_gate_ratio'] = float(np.median(gate)) if len(gate) else 0.7
    tempos = np.concatenate([a['tempo_s'] for a in arrays])
    tempos = tempos[np.isfinite(tempos)]
    stats['tempo_log_edges'] = [math.log(e) for e in TEMPO_EDGES_S]
    stats['training_tempo_quantiles_s'] = {str(q): float(np.quantile(tempos, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)}
    stats['training_notes'] = int(len(notes))
    return stats


def note_bin(seconds, edges):
    """1-based bins; values outside the fitted range go to the first/last bin."""
    return np.clip(np.searchsorted(np.asarray(edges)[1:-1], seconds, side='right') + 1, 1, NOTE_BINS)


def silence_bin(seconds, edges):
    return np.clip(np.searchsorted(edges, seconds, side='left'), 1, len(edges) - 1)


def tempo_ids(tempo_seconds, stats):
    ids = np.zeros(len(tempo_seconds), dtype=np.int64)
    known = np.isfinite(tempo_seconds)
    ids[known] = np.searchsorted(stats['tempo_log_edges'], np.log(tempo_seconds[known])) + 1
    return ids


def encode(arrays, vocab, stats, stretch=1.0, start=0, end=None, bos=False, eos=False):
    """Token ids and per-token tempo ids for events [start, end), optionally time-stretched.

    Stretching multiplies every note, rest and break duration; event kinds (rest vs
    phrase break) are structural and never change."""
    end = len(arrays['kind']) if end is None else end
    tempo_s = arrays['tempo_s'] if 'tempo_s' in arrays else local_tempo(arrays)
    tempo = tempo_ids(tempo_s * stretch, stats)
    seconds = arrays['seconds'] * stretch
    nb = note_bin(seconds, stats['note_edges_s'])
    rb = silence_bin(seconds, REST_EDGES)
    bb = silence_bin(seconds, BREAK_EDGES)
    unk = vocab['P:UNK']
    ids, tempos = ([vocab[BOS]], [0]) if bos else ([], [])
    for i in range(start, end):
        kind = arrays['kind'][i]
        if kind == 0:
            ids += [vocab.get(f"P:{int(arrays['pitch'][i]):+d}", unk),
                    vocab[f"D:{int(nb[i]):02d}{'s' if arrays['detached'][i] else 'l'}"]]
            tempos += [int(tempo[i])] * 2
        elif kind == 1:
            ids.append(vocab[f'R:{int(rb[i])}'])
            tempos.append(int(tempo[i]))
        else:
            ids.append(vocab[f'B:{int(bb[i])}'])
            tempos.append(int(tempo[i]))
    if eos:
        ids.append(vocab[EOS])
        tempos.append(tempos[-1] if tempos else 0)
    return np.asarray(ids, dtype=np.int64), np.asarray(tempos, dtype=np.int64)


def token_kinds(vocab):
    """Arrays over ids: 0 special, 1 pitch, 2 duration, 3 rest, 4 break."""
    kinds = np.zeros(len(vocab), dtype=np.int8)
    for token, i in vocab.items():
        kinds[i] = {'P': 1, 'D': 2, 'R': 3, 'B': 4}.get(token[0], 0)
    return kinds


def decode(tokens, stats, maqam, velocity=80):
    """Token strings -> (notes, silences, total seconds). Incomplete trailing notes are dropped."""
    now, notes, silences, pending = 0.0, [], [], None
    for token in tokens:
        if token.startswith('P:'):
            pending = None if token == 'P:UNK' else int(token[2:])
        elif token.startswith('D:'):
            if pending is None:
                continue
            ioi = stats['note_medians_s'][int(token[2:4]) - 1]
            gate = ioi * (stats['detached_gate_ratio'] if token.endswith('s') else 1.0)
            notes.append({'onset': now, 'offset': now + gate, 'pitch': TONIC_REFERENCE[maqam] + pending,
                          'velocity': velocity})
            now += ioi
            pending = None
        elif token.startswith(('R:', 'B:')):
            medians = stats['rest_medians_s'] if token[0] == 'R' else stats['break_medians_s']
            seconds = medians[int(token[2:]) - 1]
            silences.append({'kind': 'rest' if token[0] == 'R' else 'break', 'onset': now, 'duration_s': seconds})
            now += seconds
    return notes, silences, now


def events_to_v1_like(tokens):
    """Pseudo v1 tokens (N:<offset>:d0 / R:r1 / <BREAK>) for reusing src.musical_metrics."""
    out, pending = [], None
    for token in tokens:
        if token.startswith('P:'):
            pending = token[2:]
        elif token.startswith('D:') and pending is not None:
            out.append(f'N:{pending}:d0' if pending != 'UNK' else 'N:UNK:d0')
            pending = None
        elif token.startswith('R:'):
            out.append('R:r1')
        elif token.startswith('B:'):
            out.append('<BREAK>')
    return out
