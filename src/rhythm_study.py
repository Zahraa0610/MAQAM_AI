"""Rhythmic continuity on frozen VALIDATION tasks: original vs pace-matched decoding.

For every validation task the prompt is re-encoded exactly as an uploaded MIDI would
be (src.taqasim_preprocessing.encode_events on the prompt's monophonic notes). Besides
the real tempo (stretch 1.0), prompts are also slowed by 1.5x, 2x and 2.5x to simulate
slow uploads like a 2 notes/s melody (training performances play 2.8-7.4 notes/s).
This is a controlled simulation, not new human data: the human reference
continuation is slowed by the same factor so that "following the prompt's pace" has a
defined target.

Each prompt is continued once per model (seed 42, 32 events, the website's T=1 +
register-guard preset). The SAME tokens are then decoded with the median duration
decoder (original) and with bounded pace matching (src.rhythm) at several settings.
Pitches and event order are identical across decodings by construction.

    python -m src.rhythm_study
"""

from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from src import generation as G
from src import musical_metrics as M
from src import ngram as N
from src import rhythm as H
from src import taqasim_preprocessing as P
from src.generation_study import CONDITIONS, load_inputs
from src.lstm_model import load_checkpoint

OUTPUT = Path('models/rhythm_study_v1')
STRETCHES = (1.0, 1.5, 2.0, 2.5)
LENGTH = 32
SEED = 42
PRESET = 'T1_reg12'
MODELS = {'lstm_v1': 'models/lstm_v1/best.pt', 'lstm_v2': 'models/lstm_v2/lstm_v2_long/best.pt'}
MATCH_SETTINGS = {'original': None, 'match_s0.5_x2.5': (0.5, 2.5), 'match_s1.0_x2.0': (1.0, 2.0),
                  'match_s1.0_x2.5': (1.0, 2.5), 'match_s1.0_x3.0': (1.0, 3.0)}


def prompt_notes(p, start, end, stretch):
    """Monophonic prompt notes (as kept by preprocessing), time-scaled by `stretch`."""
    ev = p['events']
    notes = []
    for i in range(start, end):
        if ev['kind'][i] != 'note':
            continue
        onset, offset = ev['onset_s'][i] * stretch, ev['offset_s'][i] * stretch
        notes.append({'onset': onset, 'offset': offset, 'offset_original': offset, 'pitch': ev['pitch'][i],
                      'velocity': ev['velocity'][i], 'source_note_index': ev['source_note_index'][i]})
    base = notes[0]['onset']
    return [{**n, 'onset': n['onset'] - base, 'offset': n['offset'] - base, 'offset_original': n['offset_original'] - base}
            for n in notes]


def timing_row(timeline, n_events):
    notes = sorted(timeline.notes, key=lambda n: n['onset'])
    onsets = [n['onset'] for n in notes]
    intervals = [b - a for a, b in zip(onsets, onsets[1:]) if 0 < b - a <= P.BREAK_THRESHOLD_S]
    rests = sum(s['kind'] == 'rest' for s in timeline.silences)
    breaks = sum(s['kind'] == 'break' for s in timeline.silences)
    return {'duration_s': timeline.duration_s, 'notes': len(notes),
            'notes_per_s': len(notes) / timeline.duration_s if timeline.duration_s else 0.0,
            'median_note_s': float(np.median([n['offset'] - n['onset'] for n in notes])) if notes else 0.0,
            'ioi_p25': float(np.quantile(intervals, .25)) if intervals else 0.0,
            'ioi_p50': float(np.median(intervals)) if intervals else 0.0,
            'ioi_p75': float(np.quantile(intervals, .75)) if intervals else 0.0,
            'ioi_cv': float(np.std(intervals) / np.mean(intervals)) if len(intervals) > 1 else 0.0,
            'rest_ratio': rests / n_events if n_events else 0.0, 'break_ratio': breaks / n_events if n_events else 0.0,
            'overlaps': sum(b['onset'] < a['offset'] - 1e-9 for a, b in zip(notes, notes[1:])),
            'nonpositive': sum(n['offset'] <= n['onset'] for n in notes)}


def human_timeline(p, start, end, stretch):
    """Exact source seconds of the reference continuation (monophonic), time-scaled."""
    ev = p['events']
    base = ev['onset_s'][start]
    notes = tuple({'onset': (ev['onset_s'][i] - base) * stretch, 'offset': (ev['offset_s'][i] - base) * stretch,
                   'pitch': ev['pitch'][i], 'velocity': 80} for i in range(start, end) if ev['kind'][i] == 'note')
    silences = tuple({'kind': ev['kind'][i], 'onset': (ev['onset_s'][i] - base) * stretch,
                      'duration_s': ev['duration_s'][i] * stretch} for i in range(start, end) if ev['kind'][i] != 'note')
    total = (sum(ev['duration_s'][start:end])) * stretch
    from src.playback import Timeline
    return Timeline(notes, total, silences)


def run(root='.'):
    root = Path(root).resolve()
    torch.set_num_threads(1)
    inputs = load_inputs(root, MODELS['lstm_v1'])
    vocab = inputs['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    edges, decoder = inputs['vocabulary']['duration_edges_s'], inputs['decoder']
    pitch_offsets = set(inputs['vocabulary']['pitch_offsets'])
    models = {name: load_checkpoint(root / path, expected_vocabulary_sha256=inputs['vocab_sha'])[0]
              for name, path in MODELS.items()}
    rows, started = [], time.perf_counter()
    for task in sorted(inputs['tasks'], key=lambda t: t['task_id']):
        p = inputs['validation'][task['performance_id']]
        maqam = p['maqam']
        reference_tokens = p['tokens'][task['cut']:task['cut'] + LENGTH]
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': maqam}
        for stretch in STRETCHES:
            kept = prompt_notes(p, task['prompt_start'], task['cut'], stretch)
            events = P.encode_events(kept, maqam)
            prompt_tokens = [P.event_token(e, edges, pitch_offsets) for e in events]
            prompt_ids = [vocab[t] for t in prompt_tokens]
            prompt_onsets = [n['onset'] for n in kept]
            prompt_span = kept[-1]['offset'] - kept[0]['onset']
            prompt_rate = len(kept) / prompt_span
            prompt_ioi = H.phrase_ioi(prompt_onsets)
            prompt_pitches = [n['pitch'] - P.TONIC_REFERENCE[maqam] for n in kept]
            human = timing_row(human_timeline(p, task['cut'], task['cut'] + LENGTH, stretch), LENGTH)
            rows.append({**base, 'stretch': stretch, 'model': 'human', 'mode': 'reference', 'prompt_rate': prompt_rate,
                         'prompt_ioi': prompt_ioi, **human, 'tokens': reference_tokens,
                         'density_ratio': human['notes_per_s'] / prompt_rate})
            for name, model in models.items():
                g = G.generate(G.LSTMScorer(model, maqam), prompt_ids, LENGTH, vocab,
                               N.task_rng(SEED, f"{task['task_id']}:{LENGTH}"), CONDITIONS[PRESET])
                tokens = [id_to_token[i] for i in g['ids']]
                out = M.note_offsets(tokens)
                for mode, setting in MATCH_SETTINGS.items():
                    if setting is None:
                        timeline, info = H.scaled_timeline(tokens, maqam, edges, decoder, 1.0), None
                    else:
                        timeline, info = H.match(prompt_onsets, tokens, maqam, edges, decoder, *setting)
                    timing = timing_row(timeline, len(tokens))
                    rows.append({**base, 'stretch': stretch, 'model': name, 'mode': mode, 'prompt_rate': prompt_rate,
                                 'prompt_ioi': prompt_ioi, **timing, 'tokens': tokens,
                                 'factor': info.factor if info else 1.0, 'clamped': bool(info and info.clamped),
                                 'density_ratio': timing['notes_per_s'] / prompt_rate,
                                 'log_density_error': abs(np.log(timing['notes_per_s'] / human['notes_per_s'])),
                                 'log_duration_error': abs(np.log(timing['duration_s'] / human['duration_s'])),
                                 'ioi_log_error': abs(np.log(timing['ioi_p50'] / human['ioi_p50'])) if timing['ioi_p50'] and human['ioi_p50'] else None,
                                 'register_shift': (float(np.mean(out)) - float(np.mean(prompt_pitches))) if out else 0.0,
                                 'boundary_jump': abs(out[0] - prompt_pitches[-1]) if out else 0})
    out_dir = root / OUTPUT
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / 'records.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    summary = summarize(rows)
    report = {'stretches': list(STRETCHES), 'models': MODELS, 'preset': PRESET, 'seed': SEED, 'length': LENGTH,
              'match_settings': {k: v for k, v in MATCH_SETTINGS.items()}, 'tasks': len(inputs['tasks']),
              'seconds': time.perf_counter() - started, 'test_set_used': False, **summary}
    (out_dir / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out_dir / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    return report


METRICS = ('prompt_rate', 'notes_per_s', 'density_ratio', 'duration_s', 'median_note_s', 'ioi_p25', 'ioi_p50', 'ioi_p75',
           'ioi_cv', 'rest_ratio', 'break_ratio', 'factor', 'log_density_error', 'log_duration_error', 'ioi_log_error',
           'register_shift', 'boundary_jump', 'overlaps', 'nonpositive', 'clamped')


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for maqam in ('all', row['maqam']):
            groups[(row['stretch'], row['model'], row['mode'], maqam)].append(row)
    table = []
    for (stretch, model, mode, maqam), selected in sorted(groups.items(), key=lambda kv: (kv[0][3], kv[0][0], kv[0][1], kv[0][2])):
        by_perf = defaultdict(list)
        for row in selected:
            by_perf[row['performance_id']].append(row)
        entry = {'stretch': stretch, 'model': model, 'mode': mode, 'maqam': maqam, 'tasks': len(selected),
                 'performances': len(by_perf)}
        for metric in METRICS:
            values = [np.mean([r[metric] for r in rs if r.get(metric) is not None])
                      for rs in by_perf.values() if any(r.get(metric) is not None for r in rs)]
            if values:
                entry[metric] = float(np.mean(values))
        entry['median_density_ratio'] = float(np.median([r['density_ratio'] for r in selected]))
        table.append(entry)
    # Does each source follow its prompt's pace? Correlation of log rates across tasks.
    follow = {}
    for stretch in STRETCHES:
        for model in ('human', 'lstm_v1', 'lstm_v2'):
            mode = 'reference' if model == 'human' else 'original'
            selected = [r for r in rows if r['stretch'] == stretch and r['model'] == model and r['mode'] == mode]
            follow[f'{model}@{stretch}'] = float(np.corrcoef(np.log([r['prompt_rate'] for r in selected]),
                                                             np.log([r['notes_per_s'] for r in selected]))[0, 1])
    pooled = {}
    for model in ('lstm_v1', 'lstm_v2'):
        for mode in MATCH_SETTINGS:
            for stretch in STRETCHES:
                selected = [r for r in rows if r['model'] == model and r['mode'] == mode and r['stretch'] == stretch]
                by_perf = defaultdict(list)
                for r in selected:
                    by_perf[r['performance_id']].append(r['log_density_error'])
                values = np.array([np.mean(v) for v in by_perf.values()])
                rng = np.random.default_rng(42)
                draws = values[rng.integers(0, len(values), (2000, len(values)))].mean(1)
                pooled[f'{model}|{mode}|{stretch}'] = {'mean': float(values.mean()),
                                                       'ci95': np.quantile(draws, [.025, .975]).tolist()}
    return {'table': table, 'prompt_pace_following_correlation': follow, 'log_density_error': pooled}


def markdown(report):
    lines = ['# Rhythmic continuity study (validation only)', '',
             f"{report['tasks']} frozen validation tasks; preset {report['preset']}, seed {report['seed']}, "
             f"{report['length']} events. Stretch >1 slows prompt and human reference by that factor (simulation).", '',
             'Equal-performance means. density ratio = continuation notes/s / prompt notes/s. Log density error = '
             '|log(generated notes/s / human-reference notes/s)| (0 = same pace as the human continuation).', '']
    for model in ('lstm_v1', 'lstm_v2'):
        lines += [f'## {model} (all maqams)', '',
                  '| Stretch | Mode | Prompt n/s | Human n/s | Generated n/s | Density ratio (human) | Density ratio | '
                  'Log density error | IOI p50 s | IOI CV (human) | IOI CV | Rest ratio | Factor | Clamped |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for stretch in report['stretches']:
            human = next(e for e in report['table'] if e['stretch'] == stretch and e['model'] == 'human' and e['maqam'] == 'all')
            for e in report['table']:
                if e['stretch'] == stretch and e['model'] == model and e['maqam'] == 'all':
                    lines.append(f"| {stretch} | {e['mode']} | {e['prompt_rate']:.2f} | {human['notes_per_s']:.2f} | "
                                 f"{e['notes_per_s']:.2f} | {human['density_ratio']:.2f} | {e['density_ratio']:.2f} | "
                                 f"{e['log_density_error']:.3f} | {e['ioi_p50']:.3f} | {human['ioi_cv']:.3f} | "
                                 f"{e['ioi_cv']:.3f} | {100 * e['rest_ratio']:.1f}% | {e['factor']:.2f} | "
                                 f"{100 * e['clamped']:.0f}% |")
        lines.append('')
    lines += ['## Does the continuation follow the prompt pace? (correlation of log notes/s across tasks)', '']
    for key, value in report['prompt_pace_following_correlation'].items():
        lines.append(f'- {key}: r = {value:.2f}')
    lines += ['', '## By maqam (lstm_v1, stretch 1.0 and 2.0)', '',
              '| Maqam | Stretch | Mode | Prompt n/s | Generated n/s | Log density error |', '|---|---:|---|---:|---:|---:|']
    for e in report['table']:
        if e['model'] == 'lstm_v1' and e['maqam'] != 'all' and e['stretch'] in (1.0, 2.0) and e['mode'] in ('original', 'match_s1.0_x2.5'):
            lines.append(f"| {e['maqam']} | {e['stretch']} | {e['mode']} | {e['prompt_rate']:.2f} | {e['notes_per_s']:.2f} | {e['log_density_error']:.3f} |")
    lines += ['', 'Pitches and event order are identical in every mode (only seconds change). Statistics are proxies; '
              'no claim of better-sounding music is made without listening.']
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    r = run()
    for key, value in r['log_density_error'].items():
        print(key, round(value['mean'], 3), [round(x, 3) for x in value['ci95']])
