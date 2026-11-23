"""Validation-only comparison of a trained v3 checkpoint with LSTM v1/v2 (run locally, CPU is fine).

    python -m src.v3.evaluate --checkpoint models/v3/v3_main/best.pt
    python -m src.v3.evaluate --checkpoint models/v3/v3_main/best.pt --listening

1. Pitch predictability, comparable across representations: bits per note for the PITCH
   of each validation note. v3 predicts the pitch token directly; for v1/v2 the joint
   N:<pitch>:d<bin> distribution is summed over duration bins. Same validation notes,
   same 46-symbol pitch vocabulary (45 offsets + UNK).
2. Generation on the 106 frozen validation tasks at the real tempo and with prompts
   slowed 2x (as in models/rhythm_study_v1), T=1 with the website's +/-12 register guard,
   seeds 42 and 43, 32 events. v3 runs with tempo 'lock' and 'dynamic'. v1/v2 rows are
   recomputed from the saved rhythm-study records (seed 42) with the same metric code.
3. Optional blind listening package (<out>/listening_package): human / v1 / v2 / v3.

No test data is read. Statistics are proxies; listening decides musical quality.
"""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import random
import zlib

import numpy as np
import torch

from src import musical_metrics as M
from src import playback as R
from src.v3 import representation as V
from src.v3.model import generate, load
from src.v3.train import evaluate as v3_evaluate, load_package

DATA = Path('data/processed/taqasim_v3')
RHYTHM_RECORDS = Path('models/rhythm_study_v1/records.jsonl')
STRETCHES = (1.0, 2.0)
SEEDS = (42, 43)
LENGTH = 32


def pseudo_tokens(arrays, start, end):
    out = []
    for i in range(start, end):
        kind = arrays['kind'][i]
        out.append(f"N:{int(arrays['pitch'][i]):+d}:d0" if kind == 0 else 'R:r1' if kind == 1 else '<BREAK>')
    return out


def excerpt_end(arrays, end):
    """Absolute end of events [start, end) on the SAME clock as the note onsets/offsets.

    The export stores absolute onsets/offsets and per-event durations, each rounded to 6
    decimals, so summing durations drifts by microseconds from the absolute clock. A legato
    note whose offset was cut at the next onset would then end after a summed timeline.
    The next event's onset is the exact end. If the excerpt reaches the end of the
    performance, it ends where its final event ends, computed exactly as human_timeline
    computes it (a note's onset + sounding length; a silence's onset + duration).
    """
    if end < len(arrays['onset']):
        return float(arrays['onset'][end])
    last = end - 1
    length = arrays['sounding'][last] if arrays['kind'][last] == 0 else arrays['seconds'][last]
    return float(arrays['onset'][last] + length)


def human_timeline(arrays, start, end, stretch):
    base = arrays['onset'][start]
    notes, silences = [], []
    for i in range(start, end):
        onset = (arrays['onset'][i] - base) * stretch
        if arrays['kind'][i] == 0:
            notes.append({'onset': onset, 'offset': onset + arrays['sounding'][i] * stretch, 'pitch': int(arrays['pitch'][i]),
                          'velocity': 80})
        else:
            silences.append({'kind': 'rest' if arrays['kind'][i] == 1 else 'break', 'onset': onset,
                             'duration_s': arrays['seconds'][i] * stretch})
    return R.Timeline(tuple(notes), (excerpt_end(arrays, end) - base) * stretch, tuple(silences))


def timing(timeline, n_events):
    from src.rhythm_study import timing_row
    return timing_row(timeline, n_events)


# ------------------------------------------------------------------ 1. pitch predictability

def v1_pitch_bits(checkpoint):
    """Pitch bits/note for a v1-vocabulary LSTM (duration bins marginalized), by maqam."""
    from src import lstm_training as L
    from src.lstm_model import load_checkpoint
    data = L.load_frozen_data('.')
    model, _ = load_checkpoint(checkpoint, expected_vocabulary_sha256=data['vocabulary_sha256'])
    vocab = data['vocabulary']['token_to_id']
    groups = defaultdict(list)
    for token, i in vocab.items():
        if token.startswith('N:'):
            groups[token.split(':')[1]].append(i)
    pitch_of = {i: token.split(':')[1] for token, i in vocab.items() if token.startswith('N:')}
    totals = defaultdict(float)
    counts = defaultdict(int)
    dataset = data['validation']
    with torch.inference_mode():
        for x, lengths, maqams, targets, indices in L.make_loader(dataset, 512):
            logp = torch.log_softmax(model(x, lengths, maqams).double(), dim=-1)
            for row, (target, index) in enumerate(zip(targets.tolist(), indices.tolist())):
                if target not in pitch_of:
                    continue
                nll = -float(torch.logsumexp(logp[row, groups[pitch_of[target]]], dim=0))
                maqam = dataset.performances[dataset.examples[index]['performance_id']]['maqam']
                for scope in ('all', f'maqam/{maqam}'):
                    totals[scope] += nll
                    counts[scope] += 1
    return {scope: totals[scope] / counts[scope] / math.log(2) for scope in totals}


# ------------------------------------------------------------------ 2. generation

def generation_rows(model, package, tasks, profiles, tempo_mode):
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    by_id = {p['performance_id']: p for p in package['validation']}
    rows = []
    for task in sorted(tasks, key=lambda t: t['task_id']):
        p = by_id[task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        prompt_offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']],
                                                 a['kind'][task['prompt_start']:task['cut']]) if k == 0]
        register = (min(prompt_offsets) - 12, max(prompt_offsets) + 12)
        prompt_pseudo = pseudo_tokens(a, task['prompt_start'], task['cut'])
        for stretch in STRETCHES:
            ids, tempo = V.encode(a, vocab, stats, stretch, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
            prompt_time = human_timeline(a, task['prompt_start'], task['cut'], stretch)
            prompt_rate = len(prompt_time.notes) / (prompt_time.notes[-1]['offset'] - prompt_time.notes[0]['onset'])
            human = timing(human_timeline(a, task['cut'], task['cut'] + LENGTH, stretch), LENGTH)
            for seed in SEEDS:
                rng = np.random.default_rng([seed, zlib.crc32(task['task_id'].encode()), int(stretch * 10)])
                g = generate(model, ids, tempo, maqam, vocab, LENGTH, rng, tempo_mode=tempo_mode, stats=stats,
                             register=register)
                notes, silences, total = V.decode(g['tokens'], stats, maqam)
                notes = [{**n, 'pitch': n['pitch'] - V.TONIC_REFERENCE[maqam]} for n in notes]
                row_timing = timing(R.Timeline(tuple(notes), total, tuple(silences)), LENGTH)
                pseudo = V.events_to_v1_like(g['tokens'])
                rows.append({'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': maqam,
                             'model': f'v3_{tempo_mode}', 'stretch': stretch, 'seed': seed, 'prompt_rate': prompt_rate,
                             'tokens': pseudo, 'prompt_tokens': prompt_pseudo,
                             'human_notes_per_s': human['notes_per_s'], **row_timing,
                             'log_density_error': abs(math.log(row_timing['notes_per_s'] / human['notes_per_s']))
                             if row_timing['notes_per_s'] and human['notes_per_s'] else None,
                             **{k: v for k, v in M.continuation_metrics(prompt_pseudo, pseudo, maqam, profiles).items()
                                if k != 'duration_bins'}})
    return rows


def baseline_rows(package, profiles):
    """v1/v2 rows from the saved rhythm study (seed 42), with the same metric code."""
    by_id = {p['performance_id']: p for p in package['validation']}
    tasks = {t['task_id']: t for t in json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']}
    rows = []
    for line in RHYTHM_RECORDS.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        if r['model'] == 'human' or r['mode'] not in ('original', 'match_s1.0_x2.5') or r['stretch'] not in STRETCHES:
            continue
        task, p = tasks[r['task_id']], by_id[r['performance_id']]
        prompt_pseudo = pseudo_tokens(p['arrays'], task['prompt_start'], task['cut'])
        label = f"{r['model']}_{'paced' if r['mode'] != 'original' else 'original'}"
        rows.append({'task_id': r['task_id'], 'performance_id': r['performance_id'], 'maqam': r['maqam'], 'model': label,
                     'stretch': r['stretch'], 'seed': 42, 'prompt_rate': r['prompt_rate'],
                     'tokens': r['tokens'], 'prompt_tokens': prompt_pseudo,
                     **{k: r[k] for k in ('notes_per_s', 'duration_s', 'median_note_s', 'ioi_p50', 'ioi_cv', 'rest_ratio',
                                          'break_ratio', 'log_density_error', 'overlaps')},
                     **{k: v for k, v in M.continuation_metrics(prompt_pseudo, r['tokens'], r['maqam'], profiles).items()
                        if k != 'duration_bins'}})
    return rows


def human_rows(package, tasks, profiles):
    by_id = {p['performance_id']: p for p in package['validation']}
    rows = []
    for task in tasks:
        p = by_id[task['performance_id']]
        a = p['arrays']
        prompt_pseudo = pseudo_tokens(a, task['prompt_start'], task['cut'])
        for stretch in STRETCHES:
            prompt_time = human_timeline(a, task['prompt_start'], task['cut'], stretch)
            row = timing(human_timeline(a, task['cut'], task['cut'] + LENGTH, stretch), LENGTH)
            rows.append({'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': p['maqam'],
                         'model': 'human', 'stretch': stretch, 'seed': None, 'log_density_error': 0.0,
                         'tokens': pseudo_tokens(a, task['cut'], task['cut'] + LENGTH), 'prompt_tokens': prompt_pseudo,
                         'prompt_rate': len(prompt_time.notes) / (prompt_time.notes[-1]['offset'] - prompt_time.notes[0]['onset']),
                         **row, **{k: v for k, v in M.continuation_metrics(prompt_pseudo, pseudo_tokens(a, task['cut'], task['cut'] + LENGTH),
                                                                          p['maqam'], profiles).items() if k != 'duration_bins'}})
    return rows


SUMMARY_METRICS = ('notes_per_s', 'log_density_error', 'ioi_cv', 'rest_ratio', 'break_ratio', 'median_note_s',
                   'large_leap_fraction', 'repeated_pitch_4gram', 'longest_pitch_loop', 'outside_prompt_register',
                   'rare_pitch_class_fraction', 'pitch_class_tvd_vs_training', 'ends_on_tonic_class', 'distinct_pitches',
                   'overlaps')


def summarize(rows):
    table = []
    keys = sorted({(r['model'], r['stretch'], scope) for r in rows for scope in ('all', r['maqam'])})
    for model, stretch, scope in keys:
        selected = [r for r in rows if r['model'] == model and r['stretch'] == stretch and (scope == 'all' or r['maqam'] == scope)]
        by_perf = defaultdict(list)
        for r in selected:
            by_perf[r['performance_id']].append(r)
        entry = {'model': model, 'stretch': stretch, 'maqam': scope, 'samples': len(selected)}
        for metric in SUMMARY_METRICS:
            values = [np.mean([float(r[metric]) for r in rs if r.get(metric) is not None]) for rs in by_perf.values()
                      if any(r.get(metric) is not None for r in rs)]
            entry[metric] = float(np.mean(values)) if values else None
        table.append(entry)
    pace = {}
    for model, stretch in sorted({(r['model'], r['stretch']) for r in rows}):
        selected = [r for r in rows if r['model'] == model and r['stretch'] == stretch]
        pace[f'{model}@{stretch}'] = float(np.corrcoef(np.log([r['prompt_rate'] for r in selected]),
                                                       np.log([max(r['notes_per_s'], 1e-6) for r in selected]))[0, 1])
    return table, pace


def markdown(report):
    lines = ['# v3 validation comparison', '', f"Checkpoint: `{report['checkpoint']}`. Validation only; no test data.", '',
             '## Pitch predictability (bits per note, lower is better; comparable across v1/v2/v3)', '',
             '| Model | All | Bayati | Rast |', '|---|---:|---:|---:|']
    for name, values in report['pitch_bits_per_note'].items():
        lines.append(f"| {name} | {values['all']:.4f} | {values.get('maqam/Bayati', float('nan')):.4f} | "
                     f"{values.get('maqam/Rast', float('nan')):.4f} |")
    for stretch in STRETCHES:
        lines += ['', f'## Generation, prompts at {stretch}x duration (equal-performance means)', '',
                  '| Model | Maqam | notes/s | pace error | IOI CV | rests | breaks | leaps | pitch 4-gram rep | outside register | '
                  'rare pitch classes | ends on tonic |', '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for e in report['table']:
            if e['stretch'] == stretch:
                f = lambda k, pct=False: '' if e[k] is None else (f'{100 * e[k]:.1f}%' if pct else f'{e[k]:.3f}')
                lines.append(f"| {e['model']} | {e['maqam']} | {f('notes_per_s')} | {f('log_density_error')} | {f('ioi_cv')} | "
                             f"{f('rest_ratio', True)} | {f('break_ratio', True)} | {f('large_leap_fraction', True)} | "
                             f"{f('repeated_pitch_4gram', True)} | {f('outside_prompt_register', True)} | "
                             f"{f('rare_pitch_class_fraction', True)} | {f('ends_on_tonic_class', True)} |")
    lines += ['', '## Pace following (correlation of log prompt notes/s with log continuation notes/s; human = 0.52 at 1x)', '']
    lines += [f'- {k}: r = {v:.2f}' for k, v in report['pace_following'].items()]
    lines += ['', 'Pace error = |log(generated notes/s / human notes/s)|. v1/v2 rows use seed 42 only (saved records); v3 '
              'uses seeds 42 and 43. "paced" = website pace matching applied to v1/v2. Statistics are proxies; '
              'do not claim better music without the listening evaluation.']
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ 3. listening package

def listening_package(model, package, out_dir):
    from src import generation as G, ngram as N, rhythm as H, playback_diagnostics as D
    from src.duration_decoder import DurationDecoder
    from src.lstm_model import load_checkpoint
    from src.listening_package import choose_tasks
    import src.taqasim as T
    out = Path(out_dir)
    if (out / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError(f'{out} already exists; choose a new directory')
    vocab3, stats3 = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    v1_vocab = json.loads(Path('data/processed/taqasim_v1/vocabulary.json').read_text(encoding='utf-8'))
    vocab_sha = T.sha256(Path('data/processed/taqasim_v1/vocabulary.json').read_bytes())
    decoder = DurationDecoder.load('models/playback_duration_v1/decoder_profile.json', vocab_sha)
    v1_perf = {json.loads(l)['performance_id']: json.loads(l) for l in
               Path('data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines()}
    lstms = {name: load_checkpoint(path, expected_vocabulary_sha256=vocab_sha)[0]
             for name, path in (('lstm_v1', 'models/lstm_v1/best.pt'), ('lstm_v2', 'models/lstm_v2/lstm_v2_long/best.pt'))}
    id_to_token = {i: t for t, i in v1_vocab['token_to_id'].items()}
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    by_id = {p['performance_id']: p for p in package['validation']}
    chosen = choose_tasks(tasks, {pid: {'maqam': p['maqam'], 'dataset_group': p['dataset_group']} for pid, p in by_id.items()})
    bank = R.SampleBank(Path(D.OUTPUT) / D.SFZ, release_s=0.15)
    key, sheet = [], []
    for number, task in enumerate(chosen, 1):
        p, a, maqam = by_id[task['performance_id']], by_id[task['performance_id']]['arrays'], by_id[task['performance_id']]['maqam']
        tonic = V.TONIC_REFERENCE[maqam]
        prompt = human_timeline(a, task['prompt_start'], task['cut'], 1.0)
        prompt = R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in prompt.notes), prompt.duration_s, prompt.silences)
        human = human_timeline(a, task['cut'], task['cut'] + LENGTH, 1.0)
        systems = {'human_reference': R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in human.notes),
                                                 human.duration_s, human.silences)}
        prompt_ids = v1_perf[p['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
        prompt_onsets = [n['onset'] for n in prompt.notes]
        for name, lstm in lstms.items():  # website default: T=1, +/-12 guard, pace matching
            g = G.generate(G.LSTMScorer(lstm, maqam), prompt_ids, LENGTH, v1_vocab['token_to_id'],
                           N.task_rng(42, f"{task['task_id']}:{LENGTH}"), G.DecodingConfig(register_margin=12))
            timeline, _ = H.match(prompt_onsets, [id_to_token[i] for i in g['ids']], maqam, v1_vocab['duration_edges_s'], decoder)
            systems[name] = timeline
        ids, tempo = V.encode(a, vocab3, stats3, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
        offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']], a['kind'][task['prompt_start']:task['cut']]) if k == 0]
        g3 = generate(model, ids, tempo, maqam, vocab3, LENGTH, np.random.default_rng([42, number]), tempo_mode='lock',
                      stats=stats3, register=(min(offsets) - 12, max(offsets) + 12))
        notes, silences, total = V.decode(g3['tokens'], stats3, maqam)
        systems['lstm_v3'] = R.Timeline(tuple(notes), total, tuple(silences))
        names = sorted(systems)
        random.Random(f'42:listening-v3:{task["task_id"]}').shuffle(names)
        folder = out / 'stimuli' / f'task{number:02d}'
        R.write_wav(folder / 'prompt_only.wav', bank.synthesize(prompt))
        for label, name in zip('ABCDE', names):
            R.render_pair_wav(prompt, systems[name], bank, folder / f'{label}.wav')
            R.render_timeline_midi(R.join_timelines(prompt, systems[name], 1.0), folder / f'{label}.mid', program=24,
                                   marker_s=prompt.duration_s + 1.0)
            key.append({'task': number, 'label': label, 'system': name, 'task_id': task['task_id'], 'maqam': maqam})
            sheet.append({'rater': '', 'task': number, 'maqam': maqam, 'label': label, 'continuity_with_prompt': '',
                          'maqam_coherence': '', 'melodic_phrase_quality': '', 'rhythmic_naturalness': '', 'overall': '',
                          'comments': ''})
    (out / 'PRIVATE_answer_key.json').write_text(json.dumps({'stimuli': key, 'test_set_used': False,
        'systems': {'human_reference': 'exact source seconds (monophonic)', 'lstm_v1': 'website default (T1, guard 12, pace matched)',
                    'lstm_v2': 'same settings as v1', 'lstm_v3': 'T1, guard 12, tempo lock, v3 decoder'}}, indent=1) + '\n',
        encoding='utf-8')
    with (out / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    (out / 'README.md').write_text(
        '# MAQAM AI listening evaluation v3 (validation excerpts)\n\nSame instructions and caveats as models/listening_eval_v1/README.md. '
        'Every file plays the SAME exact human prompt (original timing), a 1 s pause, then one continuation. The original continuation '
        'uses its exact source timing; models use their own duration decoders. Guitar samples, 12-tone pitches. Remove '
        'PRIVATE_answer_key.json before sending to raters.\n', encoding='utf-8')
    return len(key)


def run(checkpoint, out_dir, with_listening=False):
    package = load_package(DATA)
    model, metadata = load(checkpoint, expected_vocabulary_sha256=package['vocabulary_sha256'])
    if metadata.get('test_set_used'):
        raise RuntimeError('Checkpoint reports test-set use')
    torch.set_num_threads(1)
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    v3_scores = v3_evaluate(model, package['validation'], vocab, stats, torch.device('cpu'))
    pitch = {'lstm_v3': {k: v['pitch_bits_per_note'] for k, v in v3_scores.items() if not k.startswith('group')}}
    for name, path in (('lstm_v1', 'models/lstm_v1/best.pt'), ('lstm_v2', 'models/lstm_v2/lstm_v2_long/best.pt')):
        pitch[name] = v1_pitch_bits(path)
    train_pseudo = [{'split': 'train', 'maqam': p['maqam'], 'tokens': pseudo_tokens(p['arrays'], 0, len(p['arrays']['kind']))}
                    for p in package['train']]
    profiles = M.pitch_class_profiles(train_pseudo)
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    rows = human_rows(package, tasks, profiles) + baseline_rows(package, profiles)
    for mode in ('lock', 'dynamic'):
        rows += generation_rows(model, package, tasks, profiles, mode)
    table, pace = summarize(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {'checkpoint': str(checkpoint), 'v3_validation': v3_scores, 'pitch_bits_per_note': pitch, 'table': table,
              'pace_following': pace, 'test_set_used': False}
    (out / 'comparison.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    (out / 'COMPARISON.md').write_text(markdown(report), encoding='utf-8')
    with (out / 'generation_records.jsonl').open('w', encoding='utf-8') as handle:
        for row in rows:
            handle.write(json.dumps(row, default=float) + '\n')
    if with_listening:
        report['listening_stimuli'] = listening_package(model, package, out / 'listening_package')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out')
    parser.add_argument('--listening', action='store_true')
    args = parser.parse_args()
    out = args.out or str(Path(args.checkpoint).parent / 'evaluation')
    result = run(args.checkpoint, out, args.listening)
    print((Path(out) / 'COMPARISON.md').read_text(encoding='utf-8'))
