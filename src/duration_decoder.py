"""Training-only scalar duration calibration for playback of frozen tokens.

This does not change event classes, vocabulary, preprocessing, or model weights.
The estimator sees only (maqam, note bin/rest class/break), never validation
timing or source-note identity when decoding. Individual lost durations and
absorbed articulation gaps cannot be recovered from these classes.
"""

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
import re

import numpy as np

from src import taqasim_preprocessing as P


def duration_class(token):
    if token in (P.BREAK, 'R:r1', 'R:r2'):
        return token
    match = re.fullmatch(r'N:(?:[+-]\d+|UNK):d([1-8])', token)
    if not match:
        raise ValueError(f'No musical duration for token {token}')
    return 'd' + match.group(1)


@dataclass
class DurationDecoder:
    method: str
    edges: list
    seconds: dict
    counts: dict
    training_ids: list
    training_fingerprint: str
    vocabulary_sha256: str = ''

    def __call__(self, token, maqam):
        if maqam not in P.MAQAM_TO_ID:
            raise ValueError('Unknown maqam')
        category = duration_class(token)
        return self.seconds.get(maqam, {}).get(category, P.decode_duration(token, self.edges))

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), sort_keys=True, indent=2) + '\n', encoding='utf-8')

    @classmethod
    def load(cls, path, expected_vocabulary_sha256=None):
        decoder = cls(**json.loads(Path(path).read_text(encoding='utf-8')))
        if expected_vocabulary_sha256 is not None and decoder.vocabulary_sha256 != expected_vocabulary_sha256:
            raise ValueError('Duration decoder vocabulary fingerprint differs')
        if any(not np.isfinite(v) or v <= 0 for values in decoder.seconds.values() for v in values.values()):
            raise ValueError('Invalid duration values in decoder')
        return decoder


def fit_decoder(performances, authorized_training_ids, edges, method='median', vocabulary_sha256=''):
    """Fit 22 scalar values when all 11 classes occur in both maqams.

    Median minimizes per-event absolute error within each class; mean is an
    explicit alternative, not silently substituted. Sparse/unseen classes fall
    back to the legacy decoder at inference. No gold-source lookup is allowed.
    """
    if method not in ('mean', 'median'):
        raise ValueError('Choose mean or median')
    ids = [p['performance_id'] for p in performances]
    if len(set(ids)) != len(ids) or set(ids) != set(authorized_training_ids) or not ids:
        raise ValueError('Training membership differs from authorized IDs')
    if any(p['split'] != 'train' for p in performances):
        raise ValueError('Only frozen training performances may fit a duration decoder')
    buckets = defaultdict(list)
    fingerprint = []
    for p in sorted(performances, key=lambda p: p['performance_id']):
        if p['maqam'] not in P.MAQAM_TO_ID or len(p['tokens']) != len(p['events']['duration_s']):
            raise ValueError('Invalid maqam or event alignment')
        if len(p['events']['kind']) != len(p['tokens']):
            raise ValueError('Event-kind alignment differs')
        for token, duration, kind in zip(p['tokens'], p['events']['duration_s'], p['events']['kind']):
            category = duration_class(token)
            expected = 'note' if category.startswith('d') else 'break' if category == P.BREAK else 'rest'
            if expected != kind or not np.isfinite(duration) or duration <= 0:
                raise ValueError('Invalid source duration or event kind')
            buckets[p['maqam'], category].append(duration)
        fingerprint.append([p['performance_id'], p['maqam'], p['tokens'], p['events']['duration_s']])
    reduce = np.median if method == 'median' else np.mean
    seconds, counts = {}, {}
    for (maqam, category), durations in sorted(buckets.items()):
        seconds.setdefault(maqam, {})[category] = float(reduce(durations))
        counts.setdefault(maqam, {})[category] = len(durations)
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    return DurationDecoder(method, list(edges), seconds, counts, sorted(ids), digest, vocabulary_sha256)


def training_cross_validation(performances, authorized_training_ids, edges, folds=5, seed=42):
    """Choose mean vs median using only training performances.

    Fixed folds are internal decoder checks, not new exported dataset splits.
    Objective: mean of performance-level 32-event non-overlapping window MAEs.
    Every held-in-training performance counts once, regardless of its length.
    """
    fit_decoder(performances, authorized_training_ids, edges)  # guard before making any folds
    if folds < 2:
        raise ValueError('At least two folds are required')
    assignments, rng = {}, random.Random(seed)
    for maqam in sorted(P.MAQAM_TO_ID):
        ids = sorted(p['performance_id'] for p in performances if p['maqam'] == maqam)
        rng.shuffle(ids)
        assignments.update({pid: i % folds for i, pid in enumerate(ids)})
    rows = []
    for fold in range(folds):
        fit = [p for p in performances if assignments[p['performance_id']] != fold]
        held = [p for p in performances if assignments[p['performance_id']] == fold]
        profiles = {m: fit_decoder(fit, [p['performance_id'] for p in fit], edges, m) for m in ('mean', 'median')}
        for p in held:
            for method in ('legacy', 'mean', 'median'):
                errors = []
                for start in range(0, len(p['tokens']) - 31, 32):
                    tokens = p['tokens'][start:start + 32]
                    actual = sum(p['events']['duration_s'][start:start + 32])
                    decoded = sum(P.decode_duration(t, edges) if method == 'legacy' else profiles[method](t, p['maqam'])
                                  for t in tokens)
                    errors.append(abs(decoded - actual))
                if errors:
                    rows.append({'performance_id': p['performance_id'], 'fold': fold, 'method': method,
                                 'windows': len(errors), 'duration_mae_s': float(np.mean(errors))})
    scores = {method: float(np.mean([r['duration_mae_s'] for r in rows if r['method'] == method]))
              for method in ('legacy', 'mean', 'median')}
    selected = min(('mean', 'median'), key=lambda m: (scores[m], m))
    return {'selected_method': selected, 'scores_seconds': scores, 'folds': assignments,
            'objective': 'equal-performance mean absolute duration error of non-overlapping 32-event windows',
            'seed': seed, 'per_performance': rows, 'validation_used_for_selection': False}


def _error_summary(actual, predicted):
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    error = predicted - actual
    return {'count': len(actual), 'mae_s': float(np.mean(abs(error))),
            'rmse_s': float(np.sqrt(np.mean(error ** 2))), 'bias_s': float(np.mean(error)),
            'actual_total_s': float(actual.sum()), 'decoded_total_s': float(predicted.sum())}


def validation_metrics(performances, tasks, edges, decoder):
    """Compare fixed real tokens, never generated tokens, against their known seconds.

    Full performance event errors exclude BOS/EOS. Frozen window totals use the
    exact stored pre-quantization event durations, which describe the source onset
    timeline. These are not claims about correct timing for newly generated music.
    """
    if not performances or not tasks:
        raise ValueError('Validation performances and tasks are required')
    if any(p['split'] != 'validation' for p in performances) or any(t['split'] != 'validation' for t in tasks):
        raise ValueError('Only validation data may be measured; test evaluation is disabled')
    by_id = {p['performance_id']: p for p in performances}
    events, windows = [], []
    for p in performances:
        for token, actual, kind in zip(p['tokens'], p['events']['duration_s'], p['events']['kind']):
            events.append({'performance_id': p['performance_id'], 'maqam': p['maqam'], 'kind': kind,
                           'category': duration_class(token), 'actual': actual,
                           'legacy': P.decode_duration(token, edges), 'proposed': decoder(token, p['maqam']),
                           'long': kind == 'note' and actual > edges[-1]})
    for task in tasks:
        p = by_id[task['performance_id']]
        if task['maqam'] != p['maqam']:
            raise ValueError('Task maqam differs from performance')
        for length in (16, 32):
            start, end = task['cut'], task[f'end_{length}']
            if start < 0 or end > len(p['tokens']) or end - start != length:
                raise ValueError('Task bounds differ')
            tokens = p['tokens'][start:end]
            actual = np.asarray(p['events']['duration_s'][start:end])
            row = {'performance_id': p['performance_id'], 'task_id': task['task_id'], 'maqam': p['maqam'],
                   'length': length, 'actual_s': float(actual.sum())}
            for method in ('legacy', 'proposed'):
                predicted = np.asarray([P.decode_duration(t, edges) if method == 'legacy' else decoder(t, p['maqam'])
                                        for t in tokens])
                row[method + '_s'] = float(predicted.sum())
                row[method + '_absolute_error_s'] = abs(float((predicted - actual).sum()))
                row[method + '_absolute_percent_error'] = 100 * abs(float(predicted.sum() / actual.sum() - 1))
                note_mask = np.array([t.startswith('N:') for t in tokens])
                onset_errors = (np.cumsum(predicted - actual) - (predicted - actual))[note_mask]
                row[method + '_note_onset_mae_s'] = float(np.mean(abs(onset_errors))) if len(onset_errors) else 0.0
            windows.append(row)
    event_summary, window_summary = [], []
    for maqam in ('all', 'Bayati', 'Rast'):
        subset = [e for e in events if maqam == 'all' or e['maqam'] == maqam]
        for label, predicate in [('all', lambda e: True), ('notes', lambda e: e['kind'] == 'note'),
                                 ('top_bin_notes', lambda e: e['category'] == 'd8'),
                                 ('clipped_long_notes', lambda e: e['long']),
                                 ('rests', lambda e: e['kind'] == 'rest'),
                                 ('rest_r1', lambda e: e['category'] == 'R:r1'),
                                 ('rest_r2', lambda e: e['category'] == 'R:r2'),
                                 ('breaks', lambda e: e['kind'] == 'break')]:
            selected = [e for e in subset if predicate(e)]
            if not selected:
                continue
            for method in ('legacy', 'proposed'):
                event_summary.append({'maqam': maqam, 'event_type': label, 'decoder': method,
                                      **_error_summary([e['actual'] for e in selected], [e[method] for e in selected])})
        for length in (16, 32):
            selected = [w for w in windows if w['length'] == length and (maqam == 'all' or w['maqam'] == maqam)]
            if not selected:
                continue
            for method in ('legacy', 'proposed'):
                stats = _error_summary([w['actual_s'] for w in selected], [w[method + '_s'] for w in selected])
                performance_maes = defaultdict(list)
                for w in selected:
                    performance_maes[w['performance_id']].append(w[method + '_absolute_error_s'])
                stats.update(equal_performance_mae_s=float(np.mean([np.mean(v) for v in performance_maes.values()])),
                             mean_absolute_percent_error=float(np.mean([w[method + '_absolute_percent_error'] for w in selected])),
                             note_onset_mae_s=float(np.mean([w[method + '_note_onset_mae_s'] for w in selected])))
                window_summary.append({'maqam': maqam, 'length': length, 'decoder': method, **stats})
    # Paired bootstrap of performance means: the 106 tasks are not 106 recordings.
    bootstrap = []
    for length in (16, 32):
        by_perf = defaultdict(list)
        for w in windows:
            if w['length'] == length:
                by_perf[w['performance_id']].append(w['proposed_absolute_error_s'] - w['legacy_absolute_error_s'])
        values = np.array([np.mean(by_perf[pid]) for pid in sorted(by_perf)])
        rng = np.random.default_rng(42)
        draws = values[rng.integers(0, len(values), size=(2000, len(values)))].mean(axis=1)
        bootstrap.append({'length': length, 'performances': len(values), 'new_minus_old_mae_s': float(values.mean()),
                          'percentile_95_ci_s': np.quantile(draws, [.025, .975]).tolist(), 'resamples': 2000,
                          'unit': 'performance; all its tasks stay together', 'seed': 42})
    return {'events': event_summary, 'windows': window_summary, 'per_task': windows, 'bootstrap': bootstrap}
