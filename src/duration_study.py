"""Phase 2: duration reconstruction with the FROZEN taqasim_v1 tokens (validation only).

Compares three decoders that see only tokens (never source seconds):
  legacy        geometric bin centres (Notebook 04)
  median        training medians per (maqam, class)            models/playback_duration_v1
  median_ctx    training medians per (maqam, class, next event kind), next kind in
                {note, rest, break, end}; falls back to `median` for sparse cells (<20 events)

The context decoder is backward compatible: it needs no new tokens, only the
already-decoded sequence. It cannot restore information removed by tokenization
(durations above the top edge share d8; gaps <=0.2 s were merged into the note).

    python -m src.duration_study
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src import taqasim as T
from src import taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder, duration_class

OUTPUT = Path('models/duration_study_v1')
MIN_CELL = 20


def next_kind(tokens, i):
    if i + 1 >= len(tokens):
        return 'end'
    t = tokens[i + 1]
    return 'break' if t == P.BREAK else 'rest' if t.startswith('R:') else 'note'


def fit_context(train, base):
    buckets = defaultdict(list)
    for p in train:
        if p['split'] != 'train':
            raise ValueError('Context decoder may only be fitted on training performances')
        for i, (token, seconds) in enumerate(zip(p['tokens'], p['events']['duration_s'])):
            buckets[p['maqam'], duration_class(token), next_kind(p['tokens'], i)].append(seconds)
    table = {f'{m}|{c}|{k}': float(np.median(v)) for (m, c, k), v in buckets.items() if len(v) >= MIN_CELL}
    counts = {f'{m}|{c}|{k}': len(v) for (m, c, k), v in buckets.items()}

    def decode(tokens, maqam):
        return [table.get(f'{maqam}|{duration_class(t)}|{next_kind(tokens, i)}', base(t, maqam))
                for i, t in enumerate(tokens)]
    return decode, table, counts


def distribution_distance(actual, decoded):
    """Wasserstein-1 (seconds) and Kolmogorov-Smirnov statistic between two samples."""
    a, d = np.sort(np.asarray(actual, float)), np.sort(np.asarray(decoded, float))
    grid = np.sort(np.concatenate([a, d]))
    cdf_a = np.searchsorted(a, grid, side='right') / len(a)
    cdf_d = np.searchsorted(d, grid, side='right') / len(d)
    ks = float(np.max(np.abs(cdf_a - cdf_d)))
    quantiles = np.linspace(0, 1, 201)
    w1 = float(np.mean(np.abs(np.quantile(a, quantiles) - np.quantile(d, quantiles))))
    return {'wasserstein_1_s': w1, 'ks_statistic': ks}


def run(root='.'):
    root = Path(root).resolve()
    out_dir = root / P.OUTPUT_DIR
    vocab_sha = T.sha256((out_dir / 'vocabulary.json').read_bytes())
    vocabulary = json.loads((out_dir / 'vocabulary.json').read_text(encoding='utf-8'))
    edges = vocabulary['duration_edges_s']
    performances = [json.loads(line) for line in (out_dir / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    train = [p for p in performances if p['split'] == 'train']
    validation = [p for p in performances if p['split'] == 'validation']
    tasks = [t for t in json.loads((root / P.CONFIG_DIR / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
             if t['split'] == 'validation']
    median = DurationDecoder.load(root / 'models/playback_duration_v1/decoder_profile.json', vocab_sha)
    context, table, counts = fit_context(train, median)
    decoders = {
        'legacy': lambda tokens, maqam: [P.decode_duration(t, edges) for t in tokens],
        'median': lambda tokens, maqam: [median(t, maqam) for t in tokens],
        'median_ctx': context,
    }
    by_id = {p['performance_id']: p for p in validation}
    report = {'decoders': list(decoders), 'validation_performances': len(validation), 'tasks': len(tasks),
              'context_table': table, 'context_counts': counts, 'min_cell': MIN_CELL, 'test_set_used': False,
              'top_edge_s': edges[-1], 'events': {}, 'notes': {}, 'windows': {}}
    actual_notes = [s for p in validation for t, s in zip(p['tokens'], p['events']['duration_s']) if t.startswith('N:')]
    report['notes']['actual'] = {'count': len(actual_notes), 'median_s': float(np.median(actual_notes)),
                                 'p90_s': float(np.quantile(actual_notes, .9)), 'max_s': float(np.max(actual_notes)),
                                 'share_above_top_edge': float(np.mean(np.asarray(actual_notes) > edges[-1]))}
    for name, decode in decoders.items():
        errors, notes, long_errors = [], [], []
        for p in validation:
            decoded = decode(p['tokens'], p['maqam'])
            for token, actual, value in zip(p['tokens'], p['events']['duration_s'], decoded):
                errors.append(abs(value - actual))
                if token.startswith('N:'):
                    notes.append(value)
                    if actual > edges[-1]:
                        long_errors.append(value - actual)
        report['events'][name] = {'mae_s': float(np.mean(errors))}
        report['notes'][name] = {'median_s': float(np.median(notes)), 'p90_s': float(np.quantile(notes, .9)),
                                 'max_s': float(np.max(notes)), **distribution_distance(actual_notes, notes),
                                 'long_note_mean_error_s': float(np.mean(long_errors))}
        for length in (16, 32):
            window_errors, onset_errors = [], []
            for task in tasks:
                p = by_id[task['performance_id']]
                tokens = p['tokens'][task['cut']:task['cut'] + length]
                actual = np.asarray(p['events']['duration_s'][task['cut']:task['cut'] + length])
                # Decode with the true following event available, as in a generated sequence.
                full = decode(p['tokens'][task['cut']:task['cut'] + length + 1], p['maqam'])[:length]
                window_errors.append(abs(float(np.sum(full) - actual.sum())))
                onset_errors.append(float(np.mean(np.abs(np.cumsum(np.asarray(full) - actual)))))
            report['windows'][f'{name}_{length}'] = {'window_duration_mae_s': float(np.mean(window_errors)),
                                                    'cumulative_onset_mae_s': float(np.mean(onset_errors))}
    out = root / OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    r = run()
    print(json.dumps({k: r[k] for k in ('events', 'notes', 'windows')}, indent=2))
