"""Validation-only comparison of the original v3 checkpoint with its two fine-tuned variants.

    python -m src.v3.finetune_evaluate                 # A original, B teacher forcing, C scheduled sampling (+ s43 pair if present)
    python -m src.v3.finetune_evaluate --quick         # 6 tasks, 1 seed: a smoke test of the whole pipeline
    python -m src.v3.finetune_evaluate --models original=models/v3/v3_stretch_moderate_s42/best.pt --out models/v3/finetune_baseline

What it measures (docs/v3_scheduled_sampling.md, section 5):
1. Teacher-forced prediction: validation bits/event and pitch bits/note (overall, per maqam, per group).
2. Exposure-bias gap: the model's predicted share of characteristic pitch classes when it is fed the HUMAN
   continuation (teacher forcing) vs the share it actually produces when fed ITS OWN output, by position.
3. Free-running generation on all 106 frozen validation tasks, 64 events, analysed at 16, 32 and 64 events;
   prompts at 1x for T = 0.7, 1.0, 1.3 and at 2x slower for T = 1.0; seeds 42-44; +/-12 register guard; tempo lock
   (the website's v3 settings). Every model gets the same random stream per task/condition/seed.
4. Paired differences with 95% bootstrap intervals over validation PERFORMANCES (the independent unit).
5. The checks fixed in PRE_REGISTERED below, written before any fine-tuned model existed.

No test data is read; nothing here selects a model. Statistics are proxies; the blind listening test decides.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch

from src.v3 import drift as DR
from src.v3 import representation as V
from src.v3 import train as TR
from src.v3.model import generate, load

DATA = Path('data/processed/taqasim_v3')
OUTPUT = Path('models/v3/finetune_comparison')
DEFAULT_MODELS = {
    'original': 'models/v3/v3_stretch_moderate_s42/best.pt',
    'teacher_forcing': 'models/v3/v3_finetune_teacher_forcing/final.pt',
    'scheduled_sampling': 'models/v3/v3_finetune_scheduled_sampling/final.pt',
    'teacher_forcing_s43': 'models/v3/v3_finetune_teacher_forcing_s43/final.pt',
    'scheduled_sampling_s43': 'models/v3/v3_finetune_scheduled_sampling_s43/final.pt',
}
LENGTHS = (16, 32, 64)
TEMPERATURES = (0.7, 1.0, 1.3)
SEEDS = (42, 43, 44)
CONDITIONS = [(1.0, t) for t in TEMPERATURES] + [(2.0, 1.0)]
REGISTER_MARGIN = 12
METRICS = ('characteristic_share', 'characteristic_share_late', 'pc_tvd_training', 'pc_tvd_training_late', 'pc_tvd_prompt',
           'repeated_pitch_4gram', 'longest_pitch_loop', 'distinct_pitch_ratio', 'step_fraction', 'immediate_repeat_fraction',
           'large_leap_fraction', 'wide_leap_fraction', 'boundary_jump', 'outside_prompt_register', 'abs_register_drift',
           'abs_register_drift_late', 'rest_ratio', 'break_ratio', 'notes_per_s', 'log_density_error', 'ioi_cv',
           'overlaps', 'nonpositive')

# ------------------------------------------------------------------ pre-registered decision rules (2026-11-26)
# Written before any fine-tuned checkpoint existed. "treatment" = scheduled_sampling, "control" = teacher_forcing.
PRE_REGISTERED = {
    'primary': {
        'metric': 'characteristic_share_late', 'maqam': 'Bayati', 'length': 64, 'stretch': 1.0, 'temperature': 1.0,
        'rule': 'treatment - control > 0 with the 95% performance-bootstrap interval above 0, and the same sign for the '
                'seed-43 pair when it exists',
        'why': 'Bayati Hijaz/Saba colours (+1, +4, +6, +11) in events 33-64 are where free-running drift was documented.'},
    'non_regression': {
        'pitch_bits_tolerance': 0.02,            # treatment teacher-forced pitch bits <= control + 0.02 (all and Bayati)
        'closer_to_human_factor': 1.5,           # no listed metric more than 1.5x further from human than the control ...
        'absolute_slack': {'repeated_pitch_4gram': 0.01, 'longest_pitch_loop': 0.25, 'large_leap_fraction': 0.01,
                           'outside_prompt_register': 0.01, 'abs_register_drift_late': 0.25, 'pc_tvd_training': 0.01},
                                                 # ... and more than this absolute amount further
        'condition': {'length': 64, 'stretch': 1.0, 'temperature': 1.0},
        'pace_error_2x_limit': 0.278,            # LSTM v1 + website pace matching (docs/v3_experiment.md)
        'pace_corr_2x_drop': 0.05,               # treatment pace correlation at 2x >= control - 0.05 (32 events)
    },
    'decision': 'If the primary check and every non-regression check pass, scheduled sampling goes to the blind '
                'listening test against A (original) and B (control). Otherwise it is reported as not supported. '
                'Neither outcome changes the website or its default model.',
}


# ------------------------------------------------------------------ helpers

def prefix_tokens(tokens, n_events):
    """The tokens of the first n_events complete events."""
    out, count = [], 0
    for t in tokens:
        if count >= n_events:
            break
        out.append(t)
        if t.startswith(('D:', 'R:', 'B:')):
            count += 1
    return out


def prompt_rate(timeline):
    notes = timeline.notes
    span = notes[-1]['offset'] - notes[0]['onset'] if notes else 0.0
    return len(notes) / span if span > 0 else None


def timing_of_tokens(tokens, stats, maqam, n_events):
    from src import playback as R
    from src.rhythm_study import timing_row
    notes, silences, total = V.decode(tokens, stats, maqam)
    return timing_row(R.Timeline(tuple(notes), total, tuple(silences)), n_events)


def performance_mean(rows, metric):
    by_perf = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            by_perf[r['performance_id']].append(float(r[metric]))
    return {pid: float(np.mean(v)) for pid, v in by_perf.items()}


def equal_performance_mean(rows, metric):
    values = list(performance_mean(rows, metric).values())
    return float(np.mean(values)) if values else None


def paired_difference(rows_a, rows_b, metric, resamples=2000, seed=0):
    """mean(a - b) over performances, with a 95% percentile bootstrap over performances."""
    a, b = performance_mean(rows_a, metric), performance_mean(rows_b, metric)
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    diffs = np.array([a[p] - b[p] for p in shared])
    rng = np.random.default_rng(seed)
    boot = diffs[rng.integers(0, len(diffs), (resamples, len(diffs)))].mean(axis=1)
    return {'mean': float(diffs.mean()), 'low': float(np.quantile(boot, 0.025)), 'high': float(np.quantile(boot, 0.975)),
            'performances': len(shared)}


# ------------------------------------------------------------------ 1-2. teacher-forced measures

@torch.inference_mode()
def exposure_gap(model, package, tasks, characteristic, length=32):
    """Teacher-forced predicted characteristic-class mass on the HUMAN continuation, by 8-event bin."""
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    kinds = V.token_kinds(vocab)
    pitch_tokens = sorted((i, t) for t, i in vocab.items() if t.startswith('P:') and t != 'P:UNK')
    pitch_ids = np.array([i for i, _ in pitch_tokens])
    pitch_class = np.array([int(t[2:]) % 12 for _, t in pitch_tokens])
    by_id = {p['performance_id']: p for p in package['validation']}
    out = defaultdict(lambda: defaultdict(list))
    for task in tasks:
        p = by_id[task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        end = min(task['cut'] + length, len(a['kind']))
        ids, tempo = V.encode(a, vocab, stats, 1.0, task['prompt_start'], end, bos=task['prompt_start'] == 0)
        logits, _ = model(torch.tensor(ids[None, :-1]), torch.tensor(tempo[None, :-1]), torch.tensor([V.MAQAM_TO_ID[maqam]]))
        probs = torch.softmax(logits[0].double(), -1).numpy()
        mask = np.isin(pitch_class, list(characteristic[maqam]))
        event = -1   # index (from prompt_start) of the event whose first token is the current target
        prompt_events = task['cut'] - task['prompt_start']
        for position in range(len(ids) - 1):
            target = ids[position + 1]
            if kinds[target] == 1:
                event += 1
                if event >= prompt_events:
                    q = probs[position, pitch_ids]
                    out[maqam][(event - prompt_events) // DR.POSITION_BIN].append(float(q[mask].sum() / q.sum()))
            elif kinds[target] in (3, 4):
                event += 1
    return {maqam: {f'{b * DR.POSITION_BIN + 1}_{(b + 1) * DR.POSITION_BIN}': float(np.mean(v)) for b, v in sorted(bins.items())}
            for maqam, bins in out.items()}


# ------------------------------------------------------------------ 3. generation

def human_rows(package, tasks, characteristic, profiles):
    from src.v3.evaluate import human_timeline
    from src.rhythm_study import timing_row
    by_id = {p['performance_id']: p for p in package['validation']}
    rows = []
    for task in tasks:
        p = by_id[task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        prompt_events = DR.arrays_to_events(a, task['prompt_start'], task['cut'])
        for stretch in sorted({s for s, _ in CONDITIONS}):
            rate = prompt_rate(human_timeline(a, task['prompt_start'], task['cut'], stretch))
            for length in LENGTHS:
                end = task['cut'] + length
                if end > len(a['kind']):
                    continue   # the human continuation is shorter than this length: no reference row
                cont = DR.arrays_to_events(a, task['cut'], end)
                timing = timing_row(human_timeline(a, task['cut'], end, stretch), length)
                rows.append({'system': 'human', 'task_id': task['task_id'], 'performance_id': p['performance_id'],
                             'maqam': maqam, 'group': p['dataset_group'], 'stretch': stretch, 'temperature': None,
                             'seed': None, 'length': length, 'prompt_rate': rate, 'log_density_error': 0.0,
                             **{k: timing[k] for k in ('notes_per_s', 'ioi_cv', 'overlaps', 'nonpositive')},
                             **DR.continuation_measures(prompt_events, cont, characteristic[maqam], profiles[maqam])})
    return rows


def generation_rows(name, model, package, tasks, characteristic, profiles, seeds, human_rate):
    from src.v3.evaluate import human_timeline
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    by_id = {p['performance_id']: p for p in package['validation']}
    rows, records = [], []
    for task in sorted(tasks, key=lambda t: t['task_id']):
        p = by_id[task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        prompt_events = DR.arrays_to_events(a, task['prompt_start'], task['cut'])
        offsets = DR.pitches(prompt_events)
        register = (min(offsets) - REGISTER_MARGIN, max(offsets) + REGISTER_MARGIN)
        for stretch, temperature in CONDITIONS:
            ids, tempo = V.encode(a, vocab, stats, stretch, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
            rate = prompt_rate(human_timeline(a, task['prompt_start'], task['cut'], stretch))
            for seed in seeds:
                rng = np.random.default_rng([seed, zlib.crc32(task['task_id'].encode()), int(stretch * 10),
                                             int(round(temperature * 100))])
                g = generate(model, ids, tempo, maqam, vocab, max(LENGTHS), rng, temperature=temperature,
                             tempo_mode='lock', stats=stats, register=register)
                records.append({'system': name, 'task_id': task['task_id'], 'stretch': stretch, 'temperature': temperature,
                                'seed': seed, 'tokens': g['tokens']})
                for length in LENGTHS:
                    tokens = prefix_tokens(g['tokens'], length)
                    timing = timing_of_tokens(tokens, stats, maqam, length)
                    human = human_rate.get((task['task_id'], stretch, length))
                    rows.append({'system': name, 'task_id': task['task_id'], 'performance_id': p['performance_id'],
                                 'maqam': maqam, 'group': p['dataset_group'], 'stretch': stretch,
                                 'temperature': temperature, 'seed': seed, 'length': length, 'prompt_rate': rate,
                                 'log_density_error': abs(math.log(timing['notes_per_s'] / human))
                                 if human and timing['notes_per_s'] else None,
                                 **{k: timing[k] for k in ('notes_per_s', 'ioi_cv', 'overlaps', 'nonpositive')},
                                 **DR.continuation_measures(prompt_events, DR.events(tokens), characteristic[maqam],
                                                            profiles[maqam])})
    return rows, records


def position_profile(rows, maqam, stretch, temperature, length=64):
    """Mean characteristic share per 8-event bin (equal-performance means)."""
    selected = [r for r in rows if r['maqam'] == maqam and r['stretch'] == stretch and r['length'] == length
                and (r['temperature'] == temperature or r['system'] == 'human')]
    keys = [f'characteristic_share_{s + 1}_{s + DR.POSITION_BIN}' for s in range(0, length, DR.POSITION_BIN)]
    out = {}
    for system in sorted({r['system'] for r in selected}):
        rs = [r for r in selected if r['system'] == system]
        out[system] = {k.split('_', 2)[2]: equal_performance_mean(rs, k) for k in keys}
        out[system]['prompt'] = equal_performance_mean(rs, 'prompt_characteristic_share')
    return out


def summarize(rows):
    table = []
    keys = sorted({(r['system'], r['stretch'], r['temperature'] or 0.0, r['length']) for r in rows})
    for system, stretch, temperature, length in keys:
        for maqam in ('all', 'Bayati', 'Rast'):
            selected = [r for r in rows if r['system'] == system and r['stretch'] == stretch and
                        (r['temperature'] or 0.0) == temperature and r['length'] == length and maqam in ('all', r['maqam'])]
            if not selected:
                continue
            entry = {'system': system, 'stretch': stretch, 'temperature': temperature or None, 'length': length,
                     'maqam': maqam, 'samples': len(selected)}
            entry.update({m: equal_performance_mean(selected, m) for m in METRICS})
            pairs = [(r['prompt_rate'], r['notes_per_s']) for r in selected if r['prompt_rate'] and r['notes_per_s']]
            entry['pace_corr'] = float(np.corrcoef(np.log([a for a, _ in pairs]), np.log([b for _, b in pairs]))[0, 1]) \
                if len(pairs) > 2 else None
            table.append(entry)
    return table


def lookup(table, system, maqam, stretch, temperature, length):
    for e in table:
        if (e['system'], e['maqam'], e['stretch'], e['length']) == (system, maqam, stretch, length) and \
                (system == 'human' or e['temperature'] == temperature):
            return e
    return None


def select(rows, system, maqam, stretch, temperature, length):
    return [r for r in rows if r['system'] == system and r['stretch'] == stretch and r['length'] == length
            and maqam in ('all', r['maqam']) and (system == 'human' or r['temperature'] == temperature)]


# ------------------------------------------------------------------ 5. checks

def checks(rows, table, teacher, treatment='scheduled_sampling', control='teacher_forcing'):
    systems = {r['system'] for r in rows}
    if not {treatment, control} <= systems:
        return None
    rule, nr = PRE_REGISTERED['primary'], PRE_REGISTERED['non_regression']
    out = {'primary': {}, 'non_regression': {}}
    args = (rule['maqam'], rule['stretch'], rule['temperature'], rule['length'])
    diff = paired_difference(select(rows, treatment, *args), select(rows, control, *args), rule['metric'])
    replicate = None
    if {f'{treatment}_s43', f'{control}_s43'} <= systems:
        replicate = paired_difference(select(rows, f'{treatment}_s43', *args), select(rows, f'{control}_s43', *args),
                                      rule['metric'])
    out['primary'] = {'difference': diff, 'replicate_s43': replicate,
                      'pass': bool(diff and diff['low'] > 0 and (replicate is None or replicate['mean'] > 0))}
    for scope in ('all', 'maqam/Bayati'):
        ok = teacher[treatment][scope]['pitch_bits_per_note'] <= teacher[control][scope]['pitch_bits_per_note'] + nr['pitch_bits_tolerance']
        out['non_regression'][f'pitch bits/note ({scope}) <= control + {nr["pitch_bits_tolerance"]}'] = ok
    c = nr['condition']
    for metric, slack in nr['absolute_slack'].items():
        for maqam in ('Bayati', 'Rast'):
            human = lookup(table, 'human', maqam, c['stretch'], None, c['length'])
            t, k = (lookup(table, s, maqam, c['stretch'], c['temperature'], c['length']) for s in (treatment, control))
            if not (human and t and k) or None in (human[metric], t[metric], k[metric]):
                continue
            dt, dk = abs(t[metric] - human[metric]), abs(k[metric] - human[metric])
            out['non_regression'][f'{metric} ({maqam}) not >{nr["closer_to_human_factor"]}x further from human than control'] = \
                not (dt > nr['closer_to_human_factor'] * dk and dt - dk > slack)
    t2, k2 = (lookup(table, s, 'all', 2.0, 1.0, 32) for s in (treatment, control))
    if t2 and k2:
        out['non_regression'][f'pace error at 2x <= {nr["pace_error_2x_limit"]}'] = t2['log_density_error'] <= nr['pace_error_2x_limit']
        out['non_regression'][f'pace correlation at 2x >= control - {nr["pace_corr_2x_drop"]}'] = \
            t2['pace_corr'] >= k2['pace_corr'] - nr['pace_corr_2x_drop']
    integrity = [r for r in rows if r['system'] == treatment]
    out['non_regression']['timing integrity (0 overlaps, 0 non-positive notes)'] = \
        all(not r['overlaps'] and not r['nonpositive'] for r in integrity)
    out['all_non_regression_pass'] = all(out['non_regression'].values())
    out['verdict'] = ('proceed to blind listening' if out['primary']['pass'] and out['all_non_regression_pass']
                      else 'scheduled sampling not supported by the pre-registered checks')
    return out


# ------------------------------------------------------------------ report

def pct(v):
    return '' if v is None else f'{100 * v:.1f}%'


def num(v, digits=3):
    return '' if v is None else f'{v:.{digits}f}'


def markdown(report):
    L = ['# Fine-tuning comparison: original vs teacher forcing vs scheduled sampling', '',
         'Validation only (106 frozen tasks); no test data. Generation: tempo lock, +/-12 register guard, seeds '
         f"{', '.join(map(str, report['seeds']))}, identical random streams for every model. Equal-performance means. "
         'These are proxies; the blind listening test decides musical quality.', '',
         '## 1. Teacher-forced prediction (lower is better; NOT a measure of generation quality)', '',
         '| Model | bits/event | pitch bits/note | Bayati pitch | Rast pitch | Johnny pitch | duration bits/note |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name, s in report['teacher_forced'].items():
        L.append(f"| {name} | {s['all']['bits_per_event']:.4f} | {s['all']['pitch_bits_per_note']:.4f} | "
                 f"{s['maqam/Bayati']['pitch_bits_per_note']:.4f} | {s['maqam/Rast']['pitch_bits_per_note']:.4f} | "
                 f"{s.get('group/Johnny', {}).get('pitch_bits_per_note', float('nan')):.4f} | "
                 f"{s['all']['duration_bits_per_note']:.4f} |")
    L += ['', '## 2. Exposure-bias gap, Bayati characteristic classes (+1, +4, +6, +11)', '',
          'Teacher-forced = probability mass the model gives these classes when fed the HUMAN continuation. '
          'Free-running = share it actually plays when fed its own output (T = 1.0, 1x, 64 events). Human = what was played.', '']
    bins = list(next(iter(report['positions']['Bayati@1.0'].values())).keys())
    bins = [b for b in bins if b != 'prompt']
    L += ['| Series | prompt | ' + ' | '.join(bins) + ' |', '|---|---:|' + '---:|' * len(bins)]
    for system, prof in report['positions']['Bayati@1.0'].items():
        L.append(f'| {system} (free-running) | {pct(prof["prompt"])} | ' + ' | '.join(pct(prof[b]) for b in bins) + ' |')
    for system, prof in report['exposure_gap'].items():
        if 'Bayati' in prof:
            L.append(f'| {system} (teacher-forced) | | ' + ' | '.join(pct(prof['Bayati'].get(b)) for b in bins) + ' |')
    cols = (('characteristic_share', 'colour', pct), ('characteristic_share_late', 'colour, 2nd half', pct),
            ('pc_tvd_training', 'PC dist. vs training', num), ('pc_tvd_prompt', 'PC dist. vs prompt', num),
            ('repeated_pitch_4gram', '4-gram rep.', pct), ('longest_pitch_loop', 'longest loop', num),
            ('step_fraction', 'steps', pct), ('large_leap_fraction', 'leaps >= 12', pct),
            ('wide_leap_fraction', 'leaps >= 7', pct), ('boundary_jump', 'first interval', num),
            ('outside_prompt_register', 'outside register', pct), ('abs_register_drift_late', 'register drift, 2nd half', num),
            ('notes_per_s', 'notes/s', num), ('log_density_error', 'pace error', num), ('pace_corr', 'pace corr.', num))
    for stretch, temperature in report['conditions']:
        for length in report['lengths']:
            L += ['', f'## 3. Generation: prompts at {stretch}x, T = {temperature}, {length} events', '',
                  '| System | Maqam | ' + ' | '.join(c[1] for c in cols) + ' |', '|---|---|' + '---:|' * len(cols)]
            for maqam in ('Bayati', 'Rast'):
                for e in report['table']:
                    if e['maqam'] == maqam and e['stretch'] == stretch and e['length'] == length and \
                            (e['system'] == 'human' or e['temperature'] == temperature):
                        L.append(f"| {e['system']} | {maqam} | " + ' | '.join(f(e[k]) for k, _, f in cols) + ' |')
    L += ['', '## 4. Paired differences (95% bootstrap over validation performances; 1x, T = 1.0, 64 events)', '',
          '| Comparison | Maqam | Metric | mean | 95% interval | performances |', '|---|---|---|---:|---:|---:|']
    for d in report['differences']:
        if d['value']:
            v = d['value']
            L.append(f"| {d['comparison']} | {d['maqam']} | {d['metric']} | {v['mean']:+.4f} | [{v['low']:+.4f}, {v['high']:+.4f}] | "
                     f"{v['performances']} |")
    L += ['', '## 5. Pre-registered checks', '']
    if report['checks'] is None:
        L.append('Not applicable: the treatment and control checkpoints were not both evaluated.')
    else:
        c = report['checks']
        p = c['primary']
        L.append(f"**Primary** ({PRE_REGISTERED['primary']['rule']}): "
                 f"{'PASS' if p['pass'] else 'FAIL'}; difference {p['difference']['mean']:+.4f} "
                 f"[{p['difference']['low']:+.4f}, {p['difference']['high']:+.4f}]"
                 + (f"; seed-43 pair {p['replicate_s43']['mean']:+.4f}" if p['replicate_s43'] else '; no seed-43 pair evaluated'))
        L.append('')
        for k, v in c['non_regression'].items():
            L.append(f"- {k}: {'PASS' if v else 'FAIL'}")
        L += ['', f"**Verdict:** {c['verdict']}. {PRE_REGISTERED['decision']}"]
    return '\n'.join(L) + '\n'


def plot_positions(report, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Validated categorical slots 1-3 (dataviz reference palette); human = neutral reference ink; seed-43 replicates
    # share their pair's hue with a dashed line. Markers differ per system so identity is never colour alone;
    # COMPARISON.md section 2 holds the same numbers as a table.
    style = {'human': ('#3a3a3a', '-', 's'), 'original': ('#257de0', '-', 'o'), 'teacher_forcing': ('#f47230', '-', '^'),
             'scheduled_sampling': ('#00b894', '-', 'D'), 'teacher_forcing_s43': ('#f47230', '--', '^'),
             'scheduled_sampling_s43': ('#00b894', '--', 'D')}
    fig, axes = plt.subplots(1, len(TEMPERATURES), figsize=(4.2 * len(TEMPERATURES), 3.4), sharey=True)
    for ax, temperature in zip(np.atleast_1d(axes), TEMPERATURES):
        prof = report['positions'].get(f'Bayati@{temperature}')
        if not prof:
            continue
        for system, values in prof.items():
            colour, dash, marker = style.get(system, ('#6a4ce2', ':', 'x'))
            bins = [b for b in values if b != 'prompt']
            xs = [int(b.split('_')[0]) + DR.POSITION_BIN / 2 - 1 for b in bins]
            ax.plot(xs, [100 * (values[b] or 0) for b in bins], color=colour, ls=dash, lw=2, marker=marker, ms=5,
                    label=system)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(axis='y', alpha=0.2)
        ax.set(title=f'Bayati, T = {temperature}', xlabel='continuation event')
    np.atleast_1d(axes)[0].set_ylabel('characteristic classes (% of notes)')
    np.atleast_1d(axes)[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / 'bayati_colour_by_position.png', dpi=150)
    plt.close(fig)


def run(models=None, out_dir=OUTPUT, quick=False):
    package = TR.load_package(DATA)
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    seeds = SEEDS
    if quick:
        by_maqam = [sorted([t for t in tasks if t['maqam'] == m], key=lambda t: t['task_id'])[:3] for m in ('Bayati', 'Rast')]
        tasks, seeds = by_maqam[0] + by_maqam[1], SEEDS[:1]
    models = models or {k: v for k, v in DEFAULT_MODELS.items() if Path(v).is_file()}
    if not models:
        raise RuntimeError('no checkpoints found')
    torch.set_num_threads(1)
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    characteristic = {m: set(int(c) for c in cs) for m, cs in TR.rare_classes(package['train'], 0.025).items()}
    profiles = DR.training_profiles(package['train'])
    rows = human_rows(package, tasks, characteristic, profiles)
    human_rate = {(r['task_id'], r['stretch'], r['length']): r['notes_per_s'] for r in rows}
    teacher, gap, records, meta = {}, {}, [], {}
    for name, path in models.items():
        model, metadata = load(path, expected_vocabulary_sha256=package['vocabulary_sha256'])
        if metadata.get('test_set_used') is not False:
            raise RuntimeError(f'{name}: checkpoint does not declare test_set_used = false')
        meta[name] = {'path': str(path), 'epoch': metadata.get('epoch'), 'finetune_mode': metadata.get('finetune_mode'),
                      'base_checkpoint_sha256': metadata.get('base_checkpoint_sha256')}
        teacher[name] = TR.evaluate(model, package['validation'], vocab, stats, torch.device('cpu'))
        gap[name] = exposure_gap(model, package, tasks, characteristic)
        r, rec = generation_rows(name, model, package, tasks, characteristic, profiles, seeds, human_rate)
        rows += r
        records += rec
        print(f'{name}: {len(rec)} continuations', flush=True)
    table = summarize(rows)
    positions = {f'{m}@{t}': position_profile(rows, m, 1.0, t) for m in ('Bayati', 'Rast') for t in TEMPERATURES}
    comparisons = [('scheduled_sampling', 'teacher_forcing'), ('scheduled_sampling', 'original'),
                   ('teacher_forcing', 'original'), ('scheduled_sampling_s43', 'teacher_forcing_s43')]
    differences = []
    for a, b in comparisons:
        if a in models and b in models:
            for maqam in ('Bayati', 'Rast'):
                for metric in ('characteristic_share_late', 'characteristic_share', 'pc_tvd_training_late', 'repeated_pitch_4gram',
                               'longest_pitch_loop', 'outside_prompt_register', 'abs_register_drift_late', 'large_leap_fraction',
                               'pc_tvd_prompt', 'log_density_error'):
                    differences.append({'comparison': f'{a} - {b}', 'maqam': maqam, 'metric': metric,
                                        'value': paired_difference(select(rows, a, maqam, 1.0, 1.0, 64),
                                                                   select(rows, b, maqam, 1.0, 1.0, 64), metric)})
    report = {'models': meta, 'seeds': list(seeds), 'tasks': len(tasks), 'conditions': CONDITIONS, 'lengths': list(LENGTHS),
              'teacher_forced': teacher, 'exposure_gap': gap, 'positions': positions, 'table': table,
              'differences': differences, 'pre_registered': PRE_REGISTERED, 'checks': checks(rows, table, teacher),
              'characteristic_classes': {m: sorted(c) for m, c in characteristic.items()}, 'quick': quick,
              'test_set_used': False}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'comparison.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    (out / 'COMPARISON.md').write_text(markdown(report), encoding='utf-8')
    with (out / 'records.jsonl').open('w', encoding='utf-8') as handle:
        for r in records:
            handle.write(json.dumps(r) + '\n')
    plot_positions(report, out)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='*', help='name=path pairs (default: every DEFAULT_MODELS checkpoint that exists)')
    parser.add_argument('--out', default=str(OUTPUT))
    parser.add_argument('--quick', action='store_true', help='6 tasks, 1 seed: pipeline smoke test')
    args = parser.parse_args()
    chosen = dict(m.split('=', 1) for m in args.models) if args.models else None
    run(chosen, args.out, args.quick)
    print((Path(args.out) / 'COMPARISON.md').read_text(encoding='utf-8'))
