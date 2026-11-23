"""Build data/processed/taqasim_v3 from the frozen taqasim_v1 export (local, seconds to run).

* Verifies performances.jsonl against the v1 artifact manifest and the tracked split
  freeze (configs/taqasim_v1/split_freeze.json); split identities are reused unchanged.
* Writes ONLY training and validation performances. Test performances never leave
  this machine and never enter v3 statistics.
* Fits bins, decoding medians and tempo edges on the training performances that pass
  the documented filter (configs/taqasim_v3/data_filter.json).
* Writes a manifest of SHA-256 hashes that the Colab notebook re-checks.

    python -m src.v3.build
    python -m src.v3.build --filter configs/taqasim_v3/data_filter_keep_conflicts.json --output data/processed/taqasim_v3_keep_conflicts
"""

import hashlib
import json
from pathlib import Path

from src.v3 import representation as V

SOURCE = Path('data/processed/taqasim_v1')
SPLIT_FREEZE = Path('configs/taqasim_v1/split_freeze.json')
TASK_FREEZE = Path('configs/taqasim_v1/continuation_tasks.json')
FILTER = Path('configs/taqasim_v3/data_filter.json')
OUTPUT = Path('data/processed/taqasim_v3')
KEEP = ('performance_id', 'maqam', 'dataset_group', 'instrument', 'split')
EVENT_KEYS = ('kind', 'pitch_offset', 'duration_s', 'onset_s', 'offset_s', 'duration_basis')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=1) + '\n', encoding='utf-8')


def run(root='.', filter_path=FILTER, output=OUTPUT):
    root = Path(root).resolve()
    manifest = json.loads((root / SOURCE / 'artifact_manifest.json').read_text(encoding='utf-8'))
    raw = (root / SOURCE / 'performances.jsonl').read_bytes()
    if sha256(raw) != manifest['performances.jsonl']:
        raise RuntimeError('taqasim_v1 performances.jsonl differs from its artifact manifest')
    vocab_v1 = json.loads((root / SOURCE / 'vocabulary.json').read_text(encoding='utf-8'))
    freeze = json.loads((root / SPLIT_FREEZE).read_text(encoding='utf-8'))
    data_filter = json.loads((root / filter_path).read_text(encoding='utf-8'))
    performances = [json.loads(line) for line in raw.decode('utf-8').splitlines()]
    for split in ('validation', 'test'):
        if {p['performance_id'] for p in freeze[split]} != {p['performance_id'] for p in performances if p['split'] == split}:
            raise RuntimeError(f'{split} membership differs from the tracked split freeze')
    excluded = set(data_filter['exclude_from_training'])
    if any(p['split'] != 'train' for p in performances if p['performance_id'] in excluded):
        raise RuntimeError('The data filter may only exclude training performances')
    train = [p for p in performances if p['split'] == 'train' and p['performance_id'] not in excluded]
    validation = [p for p in performances if p['split'] == 'validation']
    pitch_offsets = vocab_v1['pitch_offsets']  # same pitch vocabulary as v1 (keeps pitch metrics comparable)
    vocab = V.build_vocabulary(pitch_offsets)
    stats = V.fit(train)
    out = root / output
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (('train', train), ('validation', validation)):
        with (out / f'v3_{split}.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
            for p in sorted(rows, key=lambda q: q['performance_id']):
                handle.write(json.dumps({**{k: p[k] for k in KEEP},
                                         'events': {k: p['events'][k] for k in EVENT_KEYS}}, sort_keys=True) + '\n')
    tasks = [t for t in json.loads((root / TASK_FREEZE).read_text(encoding='utf-8'))['tasks'] if t['split'] == 'validation']
    write_json(out / 'v3_validation_tasks.json', {'source': str(TASK_FREEZE), 'tasks': tasks,
                                                  'note': 'Event indices are identical in v1 and v3.'})
    write_json(out / 'v3_vocabulary.json', {
        'version': V.VERSION, 'token_to_id': vocab, 'maqam_to_id': V.MAQAM_TO_ID, 'stats': stats,
        'tonic_reference_midi': V.TONIC_REFERENCE, 'pitch_offsets': pitch_offsets,
        'tempo_buckets': V.TEMPO_BUCKETS, 'tempo_window': V.TEMPO_WINDOW, 'detached_gap_s': V.DETACHED_GAP_S,
        'fitted_on': f'{len(train)} training performances after the data filter',
        'excluded_from_training': sorted(excluded)})
    files = sorted(p.name for p in out.iterdir() if p.name.startswith('v3_') and p.name != 'v3_manifest.json')
    write_json(out / 'v3_manifest.json', {
        'version': V.VERSION, 'files': {name: sha256((out / name).read_bytes()) for name in files},
        'source': {'taqasim_v1_performances_sha256': manifest['performances.jsonl'],
                   'split_freeze_sha256': sha256((root / SPLIT_FREEZE).read_bytes()),
                   'data_filter_sha256': sha256((root / filter_path).read_bytes())},
        'counts': {'train_performances': len(train), 'validation_performances': len(validation),
                   'validation_tasks': len(tasks), 'vocabulary_size': len(vocab)},
        'test_performances_included': 0})
    return {'train': len(train), 'validation': len(validation), 'vocabulary': len(vocab), 'excluded': sorted(excluded),
            'note_edges_s': [round(x, 3) for x in stats['note_edges_s']], 'tempo_log_edges': stats['tempo_log_edges']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--filter', default=str(FILTER), help='data filter JSON (training exclusions)')
    parser.add_argument('--output', default=str(OUTPUT), help='output folder (use a new one for ablation packages)')
    args = parser.parse_args()
    print(json.dumps(run('.', Path(args.filter), Path(args.output)), indent=1))
