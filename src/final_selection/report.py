"""Markdown/JSON tables and figures for a final-selection run directory.

    python -m src.final_selection.report models/final_selection_v1/screen_checkpoints --reference v3_stretch_moderate_s42
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.final_selection import study as ST


def pct(v):
    return '–' if v is None else f'{100 * v:.1f}%'


def num(v, d=2):
    return '–' if v is None else f'{v:.{d}f}'


def ci(entry, key):
    e = entry.get(key)
    if not e:
        return '–'
    return f"{e['diff']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"


def tables(rows, systems, reference, length=64, stretch=1.0):
    summary = ST.summarize(rows, systems, length, stretch, reference)
    lines = []
    for maqam in ('all', 'Bayati', 'Rast'):
        t = summary[maqam]
        lines += [f'### {maqam}, {length} events, prompts at {stretch:g}x', '',
                  '| System | pitch dist. (95% CI) | Δ pitch vs ref | rhythm dist. | Δ rhythm vs ref | 4-gram rep | loop | outside reg. | drift | leaps≥12 | Bayati colour | copy | notes/s | median note s | ≥1 s notes | detached | distinct IOI/10 | pace err | s/cont |',
                  '|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for s in ['human'] + systems:
            e = t[s]
            if s == 'human':
                lines.append('| human | 0 | | 0 | | ' + ' | '.join([pct(e['repeated_pitch_4gram']), num(e['longest_pitch_loop']),
                             pct(e['outside_prompt_register']), num(e['abs_register_drift']), pct(e['large_leap_fraction']),
                             pct(e['bayati_colour_share']), num(e['longest_training_copy'], 1), num(e['notes_per_s']),
                             num(e['median_note_s']), pct(e['long_note_share']), pct(e['detached_share']),
                             num(e['distinct_ioi_per10'], 1), '0', '']) + ' |')
                continue
            lines.append(f"| {s} | {e['pitch_distance']:.3f} [{e['pitch_distance_ci'][0]:.3f}, {e['pitch_distance_ci'][1]:.3f}] | "
                         f"{ci(e, 'pitch_vs_ref')} | {e['rhythm_distance']:.3f} | {ci(e, 'rhythm_vs_ref')} | "
                         + ' | '.join([pct(e['repeated_pitch_4gram']), num(e['longest_pitch_loop']), pct(e['outside_prompt_register']),
                                       num(e['abs_register_drift']), pct(e['large_leap_fraction']), pct(e['bayati_colour_share']),
                                       num(e['longest_training_copy'], 1), num(e['notes_per_s']), num(e['median_note_s']),
                                       pct(e['long_note_share']), pct(e['detached_share']), num(e['distinct_ioi_per10'], 1),
                                       num(e['log_pace_error']), num(e['seconds'], 2)]) + ' |')
        lines.append('')
    return summary, lines


def guard_lines(summary, systems, reference):
    lines = ['### Guard rails vs reference (all tasks; paired performance bootstrap)', '',
             '| System | ' + ' | '.join(ST.GUARD) + ' | within limits |', '|---|' + '---|' * (len(ST.GUARD) + 1)]
    for s in systems:
        if s == reference:
            continue
        e = summary['all'][s]
        g = e.get('guard_vs_ref', {})
        cells = [f"{g[k]['diff']:+.3f} [{g[k]['ci'][0]:+.3f}, {g[k]['ci'][1]:+.3f}]" if k in g else '–' for k in ST.GUARD]
        lines.append(f'| {s} | ' + ' | '.join(cells) + f" | {'yes' if ST.guard_ok(e) else 'NO'} |")
    return lines + ['']


def run(run_dir, reference, systems=None, stretches=(1.0,), lengths=(64, 32)):
    run_dir = Path(run_dir)
    rows = ST.load_rows(run_dir)
    specs = json.loads((run_dir / 'specs.json').read_text(encoding='utf-8'))
    systems = systems or [s['name'] for s in specs['specs']]
    out, lines = {}, [f'# Final selection: {run_dir.name} (validation only)', '',
                      f"Tasks {len(specs['tasks'])}, seeds {specs['seeds']}, reference = **{reference}**. "
                      'Distances: standardized distance to the human continuations (pitch: 14 symbolic statistics of '
                      'docs/FINAL_EVALUATION.md; rhythm: 6 playback timing statistics). Lower is closer to human. '
                      'Δ = system − reference with a paired 95% bootstrap CI over validation performances. '
                      'Proxies only; listening decides musical quality.', '']
    for stretch in stretches:
        for length in lengths:
            if not any(r['stretch'] == stretch and r['length'] == length for r in rows):
                continue
            summary, t = tables(rows, systems, reference, length, stretch)
            out[f'{length}@{stretch:g}x'] = summary
            lines += t
            if length == 64 and stretch == 1.0:
                lines += guard_lines(summary, systems, reference)
    if any('matched_log_pace_error' in r for r in rows):
        lines += ['### Post-hoc pace matching (studio default) vs the model\'s own timing', '',
                  '| System | prompts | pace error, own timing | pace error, pace-matched | mean factor |', '|---|---|---:|---:|---:|']
        for stretch in stretches:
            for s in systems:
                sel = [r for r in rows if r['model'] == s and r['length'] == 32 and r['stretch'] == stretch]
                if sel:
                    own = np.mean(list(ST.per_perf(sel, 'log_pace_error').values()))
                    matched = np.mean(list(ST.per_perf(sel, 'matched_log_pace_error').values()))
                    factor = np.mean([r['match_factor'] for r in sel])
                    lines.append(f'| {s} | {stretch:g}x | {own:.3f} | {matched:.3f} | {factor:.2f} |')
        lines.append('')
    (run_dir / 'summary.json').write_text(json.dumps(out, indent=1, default=float) + '\n', encoding='utf-8')
    (run_dir / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir')
    parser.add_argument('--reference', required=True)
    parser.add_argument('--systems', nargs='*')
    parser.add_argument('--stretches', nargs='*', type=float, default=[1.0])
    args = parser.parse_args()
    run(args.run_dir, args.reference, args.systems, tuple(args.stretches))
    print((Path(args.run_dir) / 'REPORT.md').read_text(encoding='utf-8'))
