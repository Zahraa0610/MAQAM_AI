"""Phase 2, Priority A: controlled decoding comparison on frozen VALIDATION tasks.

Every condition uses the same 106 frozen validation prompts, the same lengths and
the same per-task random streams, so differences come from decoding alone.
Conditions are fixed here before any result is seen. Selection uses only
validation data: each condition's mean statistics are compared with the human
reference continuations of the same tasks (standardized by the human spread).
Statistics are proxies; a smaller distance is not proof of better music.

Run from the repository root (writes only the chosen output directory):
    python -m src.generation_study
    python -m src.generation_study --checkpoint models/lstm_v2/lstm_v2_long/best.pt --output models/generation_study_v2
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from src import generation as G
from src import musical_metrics as M
from src import ngram as N
from src import playback as R
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder
from src.lstm_model import load_checkpoint

DECODER_PROFILE = Path('models/playback_duration_v1/decoder_profile.json')
CONDITIONS = {
    'T1.0': G.DecodingConfig(),                                   # Notebook 06 protocol
    'greedy': G.DecodingConfig(temperature=0),
    'T0.9': G.DecodingConfig(temperature=0.9),
    'T1_p0.9': G.DecodingConfig(top_p=0.9),
    'T0.9_p0.95': G.DecodingConfig(temperature=0.9, top_p=0.95),
    'T1_rep1.2': G.DecodingConfig(repetition_penalty=1.2),
    'T1_reg12': G.DecodingConfig(register_margin=12),
    'T0.9_p0.95_rep1.1_reg12': G.DecodingConfig(temperature=0.9, top_p=0.95, repetition_penalty=1.1,
                                                register_margin=12),
    'T1_eos': G.DecodingConfig(stop_at_eos=True, min_events_before_eos=8),  # EOS handling probe
}
NGRAM_CONDITIONS = ('T1.0', 'T0.9_p0.95_rep1.1_reg12')
LENGTHS = (16, 32, 64)        # 64 has no human reference (frozen tasks stop at 32)
SEEDS = (42, 43)
RANKED_METRICS = ('distinct_pitches', 'pitch_range', 'large_leap_fraction', 'mean_abs_interval',
                  'repeated_pitch_4gram', 'longest_pitch_loop', 'immediate_repeat_fraction',
                  'outside_prompt_register', 'abs_register_drift', 'rest_frequency', 'break_frequency',
                  'rare_pitch_class_fraction', 'pitch_class_tvd_vs_training', 'notes_per_s')
ALL_METRICS = RANKED_METRICS + ('boundary_jump', 'repeated_token_4gram', 'register_drift', 'ends_on_tonic_class',
                                'events', 'duration_s')


def load_inputs(root, checkpoint):
    root = Path(root)
    out = root / P.OUTPUT_DIR
    manifest = json.loads((out / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name in ('performances.jsonl', 'vocabulary.json'):
        if T.sha256((out / name).read_bytes()) != manifest[name]:
            raise RuntimeError(f'{name} differs from the frozen export')
    vocabulary = json.loads((out / 'vocabulary.json').read_text(encoding='utf-8'))
    vocab_sha = T.sha256((out / 'vocabulary.json').read_bytes())
    performances = [json.loads(line) for line in (out / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    tasks = [t for t in json.loads((root / P.CONFIG_DIR / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
             if t['split'] == 'validation']
    model, metadata = load_checkpoint(root / checkpoint, expected_vocabulary_sha256=vocab_sha)
    if metadata.get('test_set_used'):
        raise RuntimeError('Checkpoint reports test-set use')
    ngrams = {m: N.load(root / N.MODEL_DIR / f'{m.lower()}_order4.json.gz') for m in P.MAQAMS}
    decoder = DurationDecoder.load(root / DECODER_PROFILE, vocab_sha)
    train = [p for p in performances if p['split'] == 'train']
    validation = {p['performance_id']: p for p in performances if p['split'] == 'validation'}
    return {'vocabulary': vocabulary, 'model': model, 'ngrams': ngrams, 'decoder': decoder, 'tasks': tasks,
            'validation': validation, 'profiles': M.pitch_class_profiles(train), 'vocab_sha': vocab_sha}


def row_for(prompt, tokens, maqam, inputs):
    row = M.continuation_metrics(prompt, tokens, maqam, inputs['profiles'])
    timeline = R.token_timeline(tokens, maqam, inputs['vocabulary']['duration_edges_s'],
                                duration_decoder=inputs['decoder']) if tokens else None
    row['duration_s'] = timeline.duration_s if timeline else 0.0
    row['notes_per_s'] = (len(timeline.notes) / timeline.duration_s) if timeline and timeline.duration_s else 0.0
    return row


def run(root='.', checkpoint='models/lstm_v1/best.pt', output='models/generation_study_v1', conditions=None):
    root = Path(root).resolve()
    out = root / output
    out.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(root, checkpoint)
    vocab = inputs['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    chosen = {k: CONDITIONS[k] for k in (conditions or CONDITIONS)}
    torch.set_num_threads(1)  # one-sample steps: extra threads only add overhead and starve other jobs
    rows, started = [], time.perf_counter()
    for number, task in enumerate(sorted(inputs['tasks'], key=lambda t: t['task_id']), 1):
        if number % 10 == 0:
            print(f'{number}/{len(inputs["tasks"])} tasks, {time.perf_counter() - started:.0f}s', flush=True)
        p = inputs['validation'][task['performance_id']]
        prompt_ids = p['token_ids'][task['prompt_start']:task['cut']]
        prompt = p['tokens'][task['prompt_start']:task['cut']]
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': p['maqam'],
                'dataset_group': p['dataset_group']}
        for length in (16, 32):
            reference = p['tokens'][task['cut']:task['cut'] + length]
            rows.append({**base, 'model': 'human', 'condition': 'reference', 'length': length, 'seed': None,
                         'tokens': reference, **row_for(prompt, reference, p['maqam'], inputs)})
        scorers = {'lstm': G.LSTMScorer(inputs['model'], p['maqam']), 'ngram': G.NGramScorer(inputs['ngrams'][p['maqam']])}
        for length in LENGTHS:
            for seed in SEEDS:
                stream = f"{task['task_id']}:{length}"
                for model_name, scorer in scorers.items():
                    for name, config in chosen.items():
                        if model_name == 'ngram' and name not in NGRAM_CONDITIONS:
                            continue
                        g = G.generate(scorer, prompt_ids, length, vocab, N.task_rng(seed, stream), config)
                        tokens = [id_to_token[i] for i in g['ids']]
                        rows.append({**base, 'model': model_name, 'condition': name, 'length': length, 'seed': seed,
                                     'ended_with_eos': g['ended_with_eos'], 'tokens': tokens,
                                     **row_for(prompt, tokens, p['maqam'], inputs)})
    seconds = time.perf_counter() - started
    with (out / 'records.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    summary = summarize(rows)
    report = {'checkpoint': checkpoint, 'conditions': {k: v.as_dict() for k, v in chosen.items()},
              'ngram_conditions': list(NGRAM_CONDITIONS), 'lengths': list(LENGTHS), 'seeds': list(SEEDS),
              'validation_tasks': len(inputs['tasks']), 'validation_performances': len(inputs['validation']),
              'generation_seconds': seconds, 'ranked_metrics': list(RANKED_METRICS),
              'selection_rule': ('Rank fixed-length conditions at 32 events by the mean, over ranked metrics, of '
                                 '|condition mean - human mean| / human SD (equal-performance means). '
                                 'Validation only; proxies, not listening evidence.'),
              'test_set_used': False, **summary}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    return report


def performance_means(rows, metrics):
    """Equal-performance weighting: average within each performance first."""
    by_perf = defaultdict(list)
    for row in rows:
        by_perf[row['performance_id']].append(row)
    per = {pid: {m: float(np.mean([r[m] for r in values if r[m] is not None])) for m in metrics}
           for pid, values in by_perf.items()}
    return per


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['model'], row['condition'], row['length'])].append(row)
    table = []
    for (model, condition, length), selected in sorted(groups.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
        per = performance_means(selected, ALL_METRICS)
        means = {m: float(np.mean([v[m] for v in per.values()])) for m in ALL_METRICS}
        entry = {'model': model, 'condition': condition, 'length': length, 'samples': len(selected),
                 'performances': len(per), **means,
                 'duration_bins': M.summarize(selected, ())['duration_bins']}
        if any('ended_with_eos' in r for r in selected):
            entry['ended_with_eos_fraction'] = float(np.mean([r.get('ended_with_eos', False) for r in selected]))
        table.append(entry)
    ranking = []
    for length in (16, 32):
        human = [r for r in rows if r['model'] == 'human' and r['length'] == length]
        human_per = performance_means(human, RANKED_METRICS)
        ref_means = {m: float(np.mean([v[m] for v in human_per.values()])) for m in RANKED_METRICS}
        ref_sds = {m: float(np.std([r[m] for r in human if r[m] is not None])) for m in RANKED_METRICS}
        ref_bins = M.summarize(human, ())['duration_bins']
        for entry in table:
            if entry['length'] != length or entry['model'] == 'human' or entry['condition'] == 'T1_eos':
                continue
            distance, parts = M.standardized_distance(entry, ref_means, ref_sds, RANKED_METRICS)
            selected = [r for r in rows if r['model'] == entry['model'] and r['condition'] == entry['condition']
                        and r['length'] == length]
            # Paired performance bootstrap of the distance (resample the 20 recordings).
            per = performance_means(selected, RANKED_METRICS)
            pids = sorted(per)
            rng = np.random.default_rng(42)
            draws = []
            for _ in range(500):
                sample = rng.choice(pids, len(pids))
                cond = {m: float(np.mean([per[s][m] for s in sample])) for m in RANKED_METRICS}
                href = {m: float(np.mean([human_per[s][m] for s in sample])) for m in RANKED_METRICS}
                draws.append(M.standardized_distance(cond, href, ref_sds, RANKED_METRICS)[0])
            ranking.append({'length': length, 'model': entry['model'], 'condition': entry['condition'],
                            'distance_to_human': distance, 'bootstrap_95': np.quantile(draws, [.025, .975]).tolist(),
                            'per_metric': parts,
                            'duration_tvd_vs_human': M.total_variation(entry['duration_bins'], ref_bins)})
    ranking.sort(key=lambda r: (r['length'], r['distance_to_human']))
    return {'table': table, 'ranking': ranking}


def markdown(report):
    lines = ['# Generation study (validation only)', '',
             f"Checkpoint: `{report['checkpoint']}`. {report['validation_tasks']} frozen validation tasks from "
             f"{report['validation_performances']} performances; seeds {report['seeds']}; lengths {report['lengths']}.",
             '', report['selection_rule'], '',
             '## Ranking at 32 events (lower = closer to human-reference averages)', '',
             '| Rank | Model | Condition | Distance | 95% bootstrap | Duration TVD |', '|---:|---|---|---:|---|---:|']
    ranked = [r for r in report['ranking'] if r['length'] == 32]
    for i, r in enumerate(ranked, 1):
        lo, hi = r['bootstrap_95']
        lines.append(f"| {i} | {r['model']} | {r['condition']} | {r['distance_to_human']:.3f} | "
                     f"[{lo:.3f}, {hi:.3f}] | {r['duration_tvd_vs_human']:.3f} |")
    lines += ['', '## Key statistics at 32 events (equal-performance means)', '',
              '| Model | Condition | Leaps >=12 | Pitch 4-gram rep. | Longest loop | Outside prompt register | '
              '|Drift| | Rests | Breaks | Rare pitch classes | Notes/s | Seconds |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for e in report['table']:
        if e['length'] == 32:
            lines.append(f"| {e['model']} | {e['condition']} | {100 * e['large_leap_fraction']:.1f}% | "
                         f"{100 * e['repeated_pitch_4gram']:.1f}% | {e['longest_pitch_loop']:.2f} | "
                         f"{100 * e['outside_prompt_register']:.1f}% | {e['abs_register_drift']:.2f} | "
                         f"{100 * e['rest_frequency']:.1f}% | {100 * e['break_frequency']:.1f}% | "
                         f"{100 * e['rare_pitch_class_fraction']:.1f}% | {e['notes_per_s']:.2f} | {e['duration_s']:.2f} |")
    lines += ['', '## 64-event continuations (no human reference; drift and loops over longer spans)', '',
              '| Model | Condition | Pitch 4-gram rep. | Longest loop | |Drift| | Outside prompt register | Breaks |',
              '|---|---|---:|---:|---:|---:|---:|']
    for e in report['table']:
        if e['length'] == 64:
            lines.append(f"| {e['model']} | {e['condition']} | {100 * e['repeated_pitch_4gram']:.1f}% | "
                         f"{e['longest_pitch_loop']:.2f} | {e['abs_register_drift']:.2f} | "
                         f"{100 * e['outside_prompt_register']:.1f}% | {100 * e['break_frequency']:.1f}% |")
    eos = [e for e in report['table'] if e['condition'] == 'T1_eos']
    if eos:
        lines += ['', '## EOS probe (EOS allowed after 8 events)', '']
        for e in eos:
            lines.append(f"- {e['model']} {e['length']} events requested: mean {e['events']:.1f} produced, "
                         f"{100 * e.get('ended_with_eos_fraction', 0):.1f}% ended with EOS.")
    lines += ['', 'All statistics are 12-tone symbolic proxies. Half-flat degrees are written as 12-tone keys in the '
              'data, so pitch-class agreement cannot verify intonation. No condition is claimed to sound better '
              'without listening ratings.']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='models/lstm_v1/best.pt')
    parser.add_argument('--output', default='models/generation_study_v1')
    parser.add_argument('--conditions', nargs='*')
    args = parser.parse_args()
    result = run('.', args.checkpoint, args.output, args.conditions)
    for r in result['ranking']:
        if r['length'] == 32:
            print(f"{r['model']:6s} {r['condition']:28s} {r['distance_to_human']:.3f}")
