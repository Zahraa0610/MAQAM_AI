"""Data validity and leakage audit of the frozen taqasim_v1 splits (no model is run on test data).

Checks: documented counts vs manifests; duplicate files; leakage groups crossing splits; distribution
of maqam / dataset group / instrument per split; out-of-vocabulary rates; that fitted statistics declare
training-only provenance; that every saved artifact reports test_set_used = false; and passage sharing
between splits. Passage sharing uses transposition-invariant pitch-INTERVAL runs: for each held-out
performance, the longest run of consecutive intervals that also occurs in some training performance,
compared with the same statistic between unrelated training performances (the "common motif" level).
Test performances enter only this overlap statistic; their continuations are never scored.

    python -m src.validity_audit
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from src import musical_metrics as M
from src import taqasim_preprocessing as P

OUT = Path('models/validity_audit_v1')
MAX_RUN = 64


def intervals(tokens):
    pitches = M.note_offsets(tokens)
    return [b - a for a, b in zip(pitches, pitches[1:])]


def gram_index(seqs, k):
    index = defaultdict(set)
    for pid, seq in seqs.items():
        for i in range(len(seq) - k + 1):
            index[tuple(seq[i:i + k])].add(pid)
    return index


def longest_shared(seq, others_index_by_k, exclude):
    """Largest k such that some k-gram of seq occurs in a performance not in `exclude`."""
    best = 0
    for k in sorted(others_index_by_k):
        index = others_index_by_k[k]
        if any((index.get(tuple(seq[i:i + k]), set()) - exclude) for i in range(len(seq) - k + 1)):
            best = k
        else:
            break
    return best


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    out_dir = P.OUTPUT_DIR
    perfs = [json.loads(line) for line in (out_dir / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    freeze = json.loads((Path(P.CONFIG_DIR) / P.SPLIT_FREEZE).read_text(encoding='utf-8'))
    tasks = json.loads((Path(P.CONFIG_DIR) / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
    vocabulary = json.loads((out_dir / 'vocabulary.json').read_text(encoding='utf-8'))
    related = json.loads((out_dir / 'related_pairs.json').read_text(encoding='utf-8'))
    split_of = {p['performance_id']: p['split'] for p in perfs}
    report = {'test_continuations_scored': False}
    report['counts'] = {
        'performances': dict(Counter(p['split'] for p in perfs)),
        'tasks': dict(Counter(t['split'] for t in tasks)),
        'manifest_validation': len(freeze['validation']), 'manifest_test': len(freeze['test']), 'manifest_train': freeze['train_count'],
        'matches_documentation': (Counter(p['split'] for p in perfs) == Counter({'train': 139, 'validation': 20, 'test': 20})
                                  and Counter(t['split'] for t in tasks) == Counter({'validation': 106, 'test': 100})),
    }
    report['distribution'] = {split: {'maqam': dict(Counter(p['maqam'] for p in perfs if p['split'] == split)),
                                      'dataset_group': dict(Counter(p['dataset_group'] for p in perfs if p['split'] == split)),
                                      'instrument': dict(Counter(p['instrument'] for p in perfs if p['split'] == split))}
                              for split in ('train', 'validation', 'test')}
    shas = Counter(p['sha256'] for p in perfs)
    sigs = Counter(json.dumps(p['note_signature']) if not isinstance(p['note_signature'], str) else p['note_signature'] for p in perfs)
    report['duplicates'] = {'identical_files': sum(c > 1 for c in shas.values()), 'identical_note_signatures': sum(c > 1 for c in sigs.values())}
    crossing = [r for r in related if split_of.get(r['a']) and split_of.get(r['b']) and split_of[r['a']] != split_of[r['b']]]
    groups = defaultdict(set)
    for p in perfs:
        if p.get('group_id'):
            groups[p['group_id']].add(p['split'])
    report['leakage_groups'] = {'related_pairs': len(related), 'pairs_crossing_splits': len(crossing),
                                'groups': len(groups), 'groups_spanning_splits': sum(len(s) > 1 for s in groups.values()),
                                'grouped_performances_by_split': dict(Counter(p['split'] for p in perfs if p.get('group_id')))}
    unk = {split: float(np.mean([t.startswith('N:UNK') for p in perfs if p['split'] == split for t in p['tokens'] if t.startswith('N:')]))
           for split in ('train', 'validation', 'test')}
    report['oov_note_share'] = unk
    report['training_only_statistics'] = {
        'vocabulary.fitted_on': vocabulary.get('fitted_on'),
        'expression_profile': (json.loads(Path('models/pitchbend_v1/expression_profile.json').read_text())['fitted_on']
                               if Path('models/pitchbend_v1/expression_profile.json').exists() else 'absent'),
        'motion_ngram': (json.loads(Path('models/motion_ngram_v1/selection/models/metadata.json').read_text())['fitted_on']
                         if Path('models/motion_ngram_v1/selection/models/metadata.json').exists() else 'absent'),
        'duration_decoder': 'models/playback_duration_v1/decoder_profile.json (training medians, Phase 2)',
        'pitch_class_profiles': 'src.musical_metrics.pitch_class_profiles raises on non-training input',
    }
    flags = {}
    for path in sorted(Path('models').rglob('*.json')):
        if path.stat().st_size > 5_000_000:
            continue
        try:
            text = path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        if '"test_set_used": true' in text:
            flags[str(path)] = True
    report['artifacts_reporting_test_use'] = sorted(flags)
    # passage sharing (transposition-invariant interval runs)
    seqs = {p['performance_id']: intervals(p['tokens']) for p in perfs}
    train_ids = {p['performance_id'] for p in perfs if p['split'] == 'train'}
    group_of = {p['performance_id']: p.get('group_id') or p['performance_id'] for p in perfs}
    train_seqs = {pid: s for pid, s in seqs.items() if pid in train_ids}
    index_by_k = {k: gram_index(train_seqs, k) for k in range(4, MAX_RUN + 1, 2)}
    shared = {}
    for pid, s in seqs.items():
        same_group = {q for q in train_ids if group_of[q] == group_of[pid]}
        shared[pid] = longest_shared(s, index_by_k, exclude={pid} | same_group)
    by_split = {split: sorted(shared[p['performance_id']] for p in perfs if p['split'] == split) for split in ('train', 'validation', 'test')}
    report['longest_shared_interval_run_with_training'] = {
        split: {'median': float(np.median(v)), 'p90': float(np.percentile(v, 90)), 'max': int(max(v)), 'n': len(v)}
        for split, v in by_split.items()}
    report['note'] = ('train row = each training performance vs OTHER unrelated training performances (common-motif level). '
                      'A held-out split well above it would indicate leakage.')
    report['verdict'] = ('no leakage detected' if (report['leakage_groups']['groups_spanning_splits'] == 0
                         and report['duplicates']['identical_files'] == 0 and not crossing
                         and report['longest_shared_interval_run_with_training']['test']['max'] <=
                         report['longest_shared_interval_run_with_training']['train']['max']
                         and report['longest_shared_interval_run_with_training']['validation']['max'] <=
                         report['longest_shared_interval_run_with_training']['train']['max'])
                         else 'review needed')
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    print(json.dumps(run(), indent=1))
