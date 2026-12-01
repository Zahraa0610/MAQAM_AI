"""Final, confirmatory evaluation on the frozen benchmark (run on TEST once, after team approval).

    python -m src.final_evaluation --split validation                 # dry run / debugging (allowed any time)
    python -m src.final_evaluation --split test --confirm <manifest sha256>

Safeguards: the manifest (configs/final_evaluation/manifest_v1.json) fixes models, orders, decoding, seeds,
metrics and the primary comparison. A TEST run refuses to start unless the manifest lists at least two
approvers, the --confirm value equals the manifest's SHA-256, every artifact exists, and the output folder
does not exist yet (results are never overwritten). Every run records the git commit and SHA-256 of the
manifest, data export, task freeze and every checkpoint, plus per-task and aggregate results.
"""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np

from src import generation as G
from src import motion_ngram as MN
from src import motion_study as S
from src import musical_metrics as M
from src import ngram as N
from src import taqasim as T
from src import taqasim_preprocessing as P

MANIFEST = Path('configs/final_evaluation/manifest_v1.json')
BOOTSTRAP = 1000


def sha(path):
    path = Path(path)
    if path.is_dir():
        h = hashlib.sha256()
        for f in sorted(p for p in path.rglob('*') if p.is_file()):
            h.update(f.relative_to(path).as_posix().encode())
            h.update(f.read_bytes())
        return h.hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit():
    try:
        commit = subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], capture_output=True, text=True).stdout.strip())
        return {'commit': commit, 'uncommitted_tracked_changes': dirty}
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'uncommitted_tracked_changes': None}


def scorer_factories(manifest, data):
    from src.lstm_model import load_checkpoint
    vocab_sha = T.sha256((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_bytes())
    out = {}
    for name, spec in manifest['candidates'].items():
        if spec['kind'] == 'lstm':
            model, meta = load_checkpoint(spec['path'], expected_vocabulary_sha256=vocab_sha)
            if meta.get('test_set_used'):
                raise RuntimeError(f'{name} reports test-set use')
            out[name] = lambda m, model=model: G.LSTMScorer(model, m)
        elif spec['kind'] == 'ngram':
            models = {m: N.load(Path(spec['path']) / f"{m.lower()}_order{spec['order']}.json.gz") for m in P.MAQAMS}
            out[name] = lambda m, models=models: G.NGramScorer(models[m])
        elif spec['kind'] == 'motion_product':
            cache = {}
            out[name] = lambda m, cache=cache, path=spec['path']: MN.product_scorer(path, data['vocabulary'], m, cache=cache)
        else:
            raise ValueError(spec['kind'])
    return out


def artifact_hashes(manifest):
    hashes = {'manifest': sha(MANIFEST), 'performances.jsonl': sha(Path(P.OUTPUT_DIR) / 'performances.jsonl'),
              'vocabulary.json': sha(Path(P.OUTPUT_DIR) / 'vocabulary.json'),
              'continuation_tasks.json': sha(Path(P.CONFIG_DIR) / P.TASK_FREEZE)}
    for name, spec in manifest['candidates'].items():
        hashes[name] = sha(spec['path'])
    return hashes


def run(split, output, confirm=None):
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))
    out = Path(output)
    if out.exists():
        raise RuntimeError(f'{out} exists; results are never overwritten')
    missing = [spec['path'] for spec in manifest['candidates'].values() if not Path(spec['path']).exists()]
    if missing:
        raise RuntimeError(f'Missing artifacts: {missing}')
    if split == 'test':
        if len(manifest.get('approved_by') or []) < 2:
            raise RuntimeError('The manifest has not been approved by the team; the test split stays closed')
        if confirm != sha(MANIFEST):
            raise RuntimeError('--confirm must equal the SHA-256 of the frozen manifest')
    out.mkdir(parents=True)
    data = N.load_dataset('.')       # verifies frozen exports and every task's content hash
    train = [p for p in data['performances'] if p['split'] == 'train']
    held = {p['performance_id']: p for p in data['performances'] if p['split'] == split}
    tasks = sorted((t for t in data['tasks'] if t['split'] == split), key=lambda t: t['task_id'])
    vocab = data['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    profiles = M.pitch_class_profiles(train)
    config = G.DecodingConfig(**manifest['decoding'])
    factories = scorer_factories(manifest, data)
    length, seeds = manifest['benchmark']['length_events'], manifest['benchmark']['seeds']
    train_pitch = defaultdict(set)
    for p in train:
        pitches = M.note_offsets(p['tokens'])
        for i in range(len(pitches)):
            for j in range(i + 1, min(len(pitches), i + 40) + 1):
                train_pitch[p['maqam']].add(tuple(pitches[i:j]))
    rows, started = [], time.perf_counter()
    for task in tasks:
        p = held[task['performance_id']]
        maqam = p['maqam']
        prompt_ids, prompt = p['token_ids'][task['prompt_start']:task['cut']], p['tokens'][task['prompt_start']:task['cut']]
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': maqam}
        reference = p['tokens'][task['cut']:task['cut'] + length]
        rows.append(S.row(base, 'human', None, length, prompt, reference, maqam, profiles, train_pitch, 0.0))
        for name, factory in factories.items():
            scorer = factory(maqam)
            for seed in seeds:
                t0 = time.perf_counter()
                g = G.generate(scorer, prompt_ids, length, vocab, N.task_rng(seed, f"{task['task_id']}:{length}"), config)
                tokens = [id_to_token[i] for i in g['ids']]
                rows.append(S.row(base, name, seed, length, prompt, tokens, maqam, profiles, train_pitch, time.perf_counter() - t0))
    generation_seconds = time.perf_counter() - started
    # teacher-forced common metrics on the held-out performances
    pitch_space = MN.MotionSpace('pitch', data['vocabulary'])
    teacher = {name: S.scoped(MN.evaluate_scorer(factory, pitch_space, list(held.values())))
               for name, factory in factories.items()}
    summary = summarize(rows, list(factories))
    report = {'split': split, 'manifest': manifest['version'], 'approved_by': manifest.get('approved_by'),
              'git': git_commit(), 'artifact_sha256': artifact_hashes(manifest), 'tasks': len(tasks),
              'performances': len(held), 'seeds': seeds, 'length': length, 'decoding': config.as_dict(),
              'teacher_forced': teacher, 'generation': summary, 'generation_seconds': generation_seconds}
    (out / 'per_task.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    return report


def summarize(rows, models, rng=None):
    rng = rng or np.random.default_rng(42)
    human = [r for r in rows if r['model'] == 'human']
    sds = {k: float(np.std([r[k] for r in human if r.get(k) is not None])) or 1.0 for k in S.RANKED}
    hper = {k: S.per_performance(human, k) for k in S.RANKED}
    pids = sorted(hper[S.RANKED[0]])
    per_model = {m: {k: S.per_performance([r for r in rows if r['model'] == m], k) for k in S.RANKED + ('bayati_colour_share',
                 'rare_pitch_class_fraction', 'longest_training_copy')} for m in models}
    def distance(m, sample):
        return float(np.mean([abs(np.mean([per_model[m][k][x] for x in sample]) - np.mean([hper[k][x] for x in sample])) / sds[k]
                              for k in S.RANKED]))
    draws = [rng.choice(pids, len(pids)) for _ in range(BOOTSTRAP)]
    out = {'models': {}, 'paired': {}}
    from collections import Counter
    hiv = Counter(max(-13, min(13, i)) for r in human for i in r['intervals'])
    for m in models:
        d = [distance(m, s) for s in draws]
        sel = [r for r in rows if r['model'] == m]
        iv = Counter(max(-13, min(13, i)) for r in sel for i in r['intervals'])
        mean = lambda k: float(np.mean(list(per_model[m][k].values()))) if per_model[m][k] else None
        out['models'][m] = {'distance_to_human': distance(m, pids), 'ci95': np.quantile(d, [.025, .975]).tolist(),
                            'jump_tvd': M.total_variation(iv, hiv), 'rare_pitch_class_fraction': mean('rare_pitch_class_fraction'),
                            'bayati_colour_share': mean('bayati_colour_share'), 'longest_training_copy': mean('longest_training_copy'),
                            'continuations': len(sel)}
    hb = [r['bayati_colour_share'] for r in human if r.get('bayati_colour_share') is not None]
    out['human'] = {'bayati_colour_share': float(np.mean(list(S.per_performance(human, 'bayati_colour_share').values()))) if hb else None,
                    'rare_pitch_class_fraction': float(np.mean(list(S.per_performance(human, 'rare_pitch_class_fraction').values())))}
    for a, b in (('lstm_v1', 'pitch_ngram'), ('lstm_v1', 'pitch_x_interval_ngram'), ('lstm_v2', 'lstm_v1')):
        if a in models and b in models:
            diffs = [distance(a, s) - distance(b, s) for s in draws]
            point = distance(a, pids) - distance(b, pids)
            ci = np.quantile(diffs, [.025, .975]).tolist()
            out['paired'][f'{a} - {b}'] = {'difference': point, 'ci95': ci,
                                           'conclusion': f'{a} closer to human' if ci[1] < 0 else f'{b} closer to human' if ci[0] > 0 else 'inconclusive'}
    return out


def markdown(r):
    g = r['generation']
    lines = [f"# Final evaluation — {r['split']} split ({r['manifest']})", '',
             f"{r['tasks']} tasks from {r['performances']} performances, seeds {r['seeds']}, {r['length']} events, decoding {r['decoding']}. "
             f"Git {r['git']['commit']}{' (uncommitted tracked changes)' if r['git']['uncommitted_tracked_changes'] else ''}. "
             f"Approved by: {r['approved_by'] or 'nobody (dry run)'}.", '',
             '## Teacher-forced (common 374-event space)', '', '| model | bits/event | pitch bits/note | pitch top-1 | direction top-1 |', '|---|---|---|---|---|']
    for m, t in r['teacher_forced'].items():
        a = t['all']
        lines.append(f"| {m} | {a['bits_per_event']:.4f} | {a['pitch_bits_per_note']:.4f} | {a['pitch_top1']:.1%} | {a['direction_top1']:.1%} |")
    lines += ['', '## Generation vs human continuations', '', '| model | distance to human (95% CI) | jump TVD | rare PC | Bayati colour | longest copy |', '|---|---|---|---|---|---|']
    for m, s in sorted(g['models'].items(), key=lambda kv: kv[1]['distance_to_human']):
        lines.append(f"| {m} | {s['distance_to_human']:.3f} [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}] | {s['jump_tvd']:.3f} | "
                     f"{s['rare_pitch_class_fraction']:.1%} | {(s['bayati_colour_share'] or 0):.1%} | {s['longest_training_copy']:.1f} |")
    lines.append(f"| human | 0 | 0 | {g['human']['rare_pitch_class_fraction']:.1%} | {(g['human']['bayati_colour_share'] or 0):.1%} | – |")
    lines += ['', '## Pre-specified comparisons (paired performance bootstrap)', '']
    for k, v in g['paired'].items():
        lines.append(f"- **{k}**: {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] → {v['conclusion']}")
    lines += ['', '## Artifact SHA-256', ''] + [f"- {k}: `{v}`" for k, v in r['artifact_sha256'].items()] + ['']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--split', choices=('validation', 'test'), required=True)
    parser.add_argument('--output', default=None)
    parser.add_argument('--confirm', default=None)
    args = parser.parse_args()
    output = args.output or f'models/final_evaluation_v1/{args.split}'
    report = run(args.split, output, args.confirm)
    print((Path(output) / 'REPORT.md').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
