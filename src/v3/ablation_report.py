"""v3 ablation comparison from saved validation evaluation records (no generation, no test data).

    python -m src.v3.ablation_report

Reads models/v3/<run>/evaluation/generation_records.jsonl written by src.v3.evaluate with
identical prompts, seeds (42, 43) and settings (T=1, +/-12 register guard). Human and
LSTM v1/v2 rows come from the same files (v1/v2: saved seed-42 records). Adds
ending, interval and pitch-class-distribution measures and performance-level bootstrap
intervals, and writes models/v3/ablation_comparison/{ablation.json, ABLATION.md}.
"""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

RUNS = ('v3_main', 'v3_no_tempo', 'v3_no_stretch')
OUTPUT = Path('models/v3/ablation_comparison')
LARGE = 5  # semitones: a 'leap' here is a fourth or more


def offsets(tokens):
    return [int(t.split(':')[1]) for t in tokens if t.startswith('N:') and not t.startswith('N:UNK')]


def extra(row):
    p = offsets(row['tokens'])
    steps = [abs(b - a) for a, b in zip(p, p[1:])]
    final = p[-1] % 12 if p else None
    return {'ends_on_tonic': float(final == 0), 'ends_on_fourth': float(final == 5), 'ends_on_fifth': float(final == 7),
            'unison_share': float(np.mean([s == 0 for s in steps])) if steps else 0.0,
            'step_share': float(np.mean([1 <= s <= 2 for s in steps])) if steps else 0.0,
            'third_share': float(np.mean([3 <= s <= 4 for s in steps])) if steps else 0.0,
            'leap_share': float(np.mean([s >= LARGE for s in steps])) if steps else 0.0}


METRICS = ('ends_on_tonic', 'ends_on_fourth', 'ends_on_fifth', 'rare_pitch_class_fraction', 'step_share', 'third_share',
           'leap_share', 'unison_share', 'mean_abs_interval', 'distinct_pitches', 'repeated_pitch_4gram',
           'longest_pitch_loop', 'outside_prompt_register', 'abs_register_drift', 'boundary_jump', 'notes_per_s',
           'log_density_error', 'rest_ratio', 'ioi_cv')


def load_rows():
    rows = []
    for i, run in enumerate(RUNS):
        for line in (Path('models/v3') / run / 'evaluation' / 'generation_records.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['model'].startswith('v3_'):
                r['system'] = f"{run}_{r['model'][3:]}"
            elif i == 0 and r['model'] in ('human', 'lstm_v1_original', 'lstm_v2_original'):
                r['system'] = r['model'].replace('_original', '')
            else:
                continue  # human/v1/v2 rows are identical in every run's file; keep one copy
            r.update(extra(r))
            rows.append(r)
    return rows


def per_performance(rows, metric):
    by = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            by[r['performance_id']].append(float(r[metric]))
    return {pid: float(np.mean(v)) for pid, v in by.items()}


def pitch_class_tvd(rows, human_rows):
    a = Counter(o % 12 for r in rows for o in offsets(r['tokens']))
    b = Counter(o % 12 for r in human_rows for o in offsets(r['tokens']))
    sa, sb = sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a[k] / sa - b[k] / sb) for k in range(12)) if sa and sb else None


def summarize(rows):
    systems = sorted({r['system'] for r in rows}, key=lambda s: (s != 'human', s))
    table, intervals = [], []
    for stretch in (1.0, 2.0):
        for maqam in ('Bayati', 'Rast', 'all'):
            scope = [r for r in rows if r['stretch'] == stretch and (maqam == 'all' or r['maqam'] == maqam)]
            human = [r for r in scope if r['system'] == 'human']
            for system in systems:
                selected = [r for r in scope if r['system'] == system]
                entry = {'stretch': stretch, 'maqam': maqam, 'system': system, 'samples': len(selected),
                         'pitch_class_tvd_vs_human': pitch_class_tvd(selected, human)}
                for m in METRICS:
                    values = per_performance(selected, m)
                    entry[m] = float(np.mean(list(values.values()))) if values else None
                table.append(entry)
            # Bootstrap (performances resampled) of ablation minus v3_main, both with tempo lock.
            base = {m: per_performance([r for r in scope if r['system'] == 'v3_main_lock'], m) for m in METRICS}
            for system in ('v3_no_tempo_lock', 'v3_no_stretch_lock', 'lstm_v1', 'lstm_v2'):
                for m in ('ends_on_tonic', 'rare_pitch_class_fraction', 'log_density_error', 'repeated_pitch_4gram'):
                    other = per_performance([r for r in scope if r['system'] == system], m)
                    pids = sorted(set(other) & set(base[m]))
                    d = np.array([other[p] - base[m][p] for p in pids])
                    rng = np.random.default_rng(42)
                    draws = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
                    intervals.append({'stretch': stretch, 'maqam': maqam, 'system': system, 'metric': m,
                                      'minus_v3_main': float(d.mean()), 'ci95': np.quantile(draws, [.025, .975]).tolist(),
                                      'performances': len(pids)})
    return table, intervals


def pace_following():
    out = {}
    for run in RUNS:
        r = json.loads((Path('models/v3') / run / 'evaluation' / 'comparison.json').read_text(encoding='utf-8'))
        for key, value in r['pace_following'].items():
            name = f"{run}_{key[3:]}" if key.startswith('v3_') else key.replace('_original', '')
            if key.startswith('v3_') or run == 'v3_main':
                out[name] = value
        out[f'{run}|pitch_bits'] = r['pitch_bits_per_note']['lstm_v3']
        if run == 'v3_main':
            out['lstm_v1|pitch_bits'] = r['pitch_bits_per_note']['lstm_v1']
            out['lstm_v2|pitch_bits'] = r['pitch_bits_per_note']['lstm_v2']
    return out


def markdown(table, intervals, pace):
    show = ('human', 'lstm_v1', 'lstm_v2', 'v3_main_lock', 'v3_no_tempo_lock', 'v3_no_stretch_lock')
    pct = lambda v: '' if v is None else f'{100 * v:.1f}%'
    num = lambda v: '' if v is None else f'{v:.2f}'
    lines = ['# v3 ablations: validation statistics (generated from saved records)', '',
             'Same 106 frozen validation tasks, prompts, seeds (v3: 42 and 43; v1/v2: saved seed 42), T=1 and +/-12 '
             'register guard. Equal-performance means. Tempo lock unless noted. Proxies only: no listening yet.', '']
    for stretch in (1.0, 2.0):
        for maqam in ('Bayati', 'Rast'):
            lines += [f'## {maqam}, prompts at {stretch:g}x', '',
                      '| System | Ends on tonic | 4th | 5th | Less-common pitch classes | Steps | Thirds | Leaps (≥4th) | '
                      'Pitch-class TVD | Pitch 4-gram rep. | Longest loop | Outside register | Boundary jump | notes/s | Pace error |',
                      '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for e in table:
                if e['stretch'] == stretch and e['maqam'] == maqam and e['system'] in show:
                    lines.append(f"| {e['system']} | {pct(e['ends_on_tonic'])} | {pct(e['ends_on_fourth'])} | "
                                 f"{pct(e['ends_on_fifth'])} | {pct(e['rare_pitch_class_fraction'])} | {pct(e['step_share'])} | "
                                 f"{pct(e['third_share'])} | {pct(e['leap_share'])} | {num(e['pitch_class_tvd_vs_human'])} | "
                                 f"{pct(e['repeated_pitch_4gram'])} | {num(e['longest_pitch_loop'])} | "
                                 f"{pct(e['outside_prompt_register'])} | {num(e['boundary_jump'])} | {num(e['notes_per_s'])} | "
                                 f"{num(e['log_density_error'])} |")
            lines.append('')
    lines += ['## Differences from v3_main (performance bootstrap, 95% interval)', '',
              '| Scope | System | Metric | Minus v3_main | 95% interval |', '|---|---|---|---:|---|']
    for i in intervals:
        if i['maqam'] in ('Bayati', 'Rast') and i['system'].startswith('v3_'):
            lo, hi = i['ci95']
            lines.append(f"| {i['maqam']} {i['stretch']:g}x | {i['system']} | {i['metric']} | {i['minus_v3_main']:+.3f} | "
                         f"[{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '## Pace following and pitch predictability', '']
    for key, value in pace.items():
        if '|pitch_bits' in key:
            lines.append(f"- {key.split('|')[0]} pitch bits/note: all {value['all']:.3f}, Bayati {value['maqam/Bayati']:.3f}, "
                         f"Rast {value['maqam/Rast']:.3f}")
        else:
            lines.append(f'- r({key}) = {value:.2f}')
    return '\n'.join(lines) + '\n'


def run():
    rows = load_rows()
    table, intervals = summarize(rows)
    pace = pace_following()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'ablation.json').write_text(json.dumps({'table': table, 'intervals': intervals, 'pace': pace,
                                                      'test_set_used': False}, indent=1) + '\n', encoding='utf-8')
    (OUTPUT / 'ABLATION.md').write_text(markdown(table, intervals, pace), encoding='utf-8')
    return table, intervals, pace


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    run()
    print((OUTPUT / 'ABLATION.md').read_text(encoding='utf-8'))
