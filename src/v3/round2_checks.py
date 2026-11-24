"""Apply the pre-registered round-2 objective checks (docs/archive/PHASE4_PROGRESS.md, section 3) to the evaluated runs.

Validation only. Reads models/v3/comparison_round2/compare.json and each run's evaluation/comparison.json;
writes models/v3/comparison_round2/ROUND2_CHECKS.md and round2_checks.json.

    python -m src.v3.round2_checks
"""

import json
from pathlib import Path

V3 = Path('models/v3')
OUT = V3 / 'comparison_round2'
BASE, SEED2 = 'v3_main', 'v3_main_s43'
FAMILIES = {'v3_modulation': ['v3_modulation_s42', 'v3_modulation_s43'],
            'v3_stretch_moderate': ['v3_stretch_moderate_s42', 'v3_stretch_moderate_s43']}
PACE_LIMIT = 0.278  # LSTM v1 + website pace matching, prompts at 2x (docs/v3_experiment.md)


def stats(run, compare):
    per_run = json.loads((V3 / run / 'evaluation' / 'comparison.json').read_text(encoding='utf-8'))
    row = next(r for r in compare['statistics'] if r['system'] == run and r['maqam'] == 'Bayati' and r['stretch'] == 1.0)
    pace = next(r for r in per_run['table'] if r['model'] == 'v3_lock' and r['stretch'] == 2.0 and r['maqam'] == 'all')
    report = json.loads((V3 / run / 'report.json').read_text(encoding='utf-8'))
    return {'bits_per_event': report['best_bits_per_event'],
            'pitch_bits': per_run['pitch_bits_per_note']['lstm_v3']['all'],
            'pitch_bits_bayati': per_run['pitch_bits_per_note']['lstm_v3']['maqam/Bayati'],
            'late_modulation_bayati': row['rare_share_late'],
            'modulation_bayati': row['rare_share'],
            'pace_error_2x': pace['log_density_error'],
            'pace_corr_2x': compare['pace_following'][f'{run}@2x']}


def run():
    compare = json.loads((OUT / 'compare.json').read_text(encoding='utf-8'))
    runs = [BASE, SEED2] + [r for rs in FAMILIES.values() for r in rs]
    s = {r: stats(r, compare) for r in runs}
    gap = {k: abs(s[BASE][k] - s[SEED2][k]) for k in s[BASE]}
    b = s[BASE]
    checks = {}
    for run_name in FAMILIES['v3_modulation']:
        x = s[run_name]
        checks[run_name] = {
            'late Bayati modulation share > v3_main + gap': x['late_modulation_bayati'] > b['late_modulation_bayati'] + gap['late_modulation_bayati'],
            'pitch bits <= v3_main + 0.02': x['pitch_bits'] <= b['pitch_bits'] + 0.02,
            f'pace error at 2x <= {PACE_LIMIT}': x['pace_error_2x'] <= PACE_LIMIT}
    for run_name in FAMILIES['v3_stretch_moderate']:
        x = s[run_name]
        checks[run_name] = {
            f'pace error at 2x <= {PACE_LIMIT}': x['pace_error_2x'] <= PACE_LIMIT,
            'pace correlation at 2x >= v3_main - 0.05': x['pace_corr_2x'] >= b['pace_corr_2x'] - 0.05,
            'pitch bits <= v3_main + 0.02': x['pitch_bits'] <= b['pitch_bits'] + 0.02,
            'late Bayati modulation share >= v3_main - gap': x['late_modulation_bayati'] >= b['late_modulation_bayati'] - gap['late_modulation_bayati']}
    family = {f: all(all(checks[r].values()) for r in rs) for f, rs in FAMILIES.items()}
    listening = {f: min(rs, key=lambda r: s[r]['bits_per_event']) for f, rs in FAMILIES.items()}
    result = {'stats': s, 'noise_gap': gap, 'checks': checks, 'family_passes': family,
              'listening_selection': listening, 'test_set_used': False}
    (OUT / 'round2_checks.json').write_text(json.dumps(result, indent=1), encoding='utf-8')

    pct = lambda v: f'{100 * v:.1f}%'
    lines = ['# Round 2: pre-registered objective checks (validation only)', '',
             'Rules written before any round-2 result existed (docs/archive/PHASE4_PROGRESS.md, section 3). These are proxies for '
             'screening; only the blind listening test measures musical quality.', '',
             '| Run | bits/event | pitch bits/note | pitch bits, Bayati | Bayati modulation share | late (events 25-32) | pace error 2x | pace corr. 2x |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        x = s[r]
        lines.append(f"| {r} | {x['bits_per_event']:.4f} | {x['pitch_bits']:.4f} | {x['pitch_bits_bayati']:.4f} | "
                     f"{pct(x['modulation_bayati'])} | {pct(x['late_modulation_bayati'])} | {x['pace_error_2x']:.3f} | {x['pace_corr_2x']:.2f} |")
    lines += ['', f"Noise floor (|v3_main - v3_main_s43|): pitch bits {gap['pitch_bits']:.4f}, late Bayati modulation "
              f"{pct(gap['late_modulation_bayati'])}, pace error 2x {gap['pace_error_2x']:.3f}, pace corr. 2x {gap['pace_corr_2x']:.2f}.", '']
    for r, c in checks.items():
        lines.append(f'**{r}**: ' + '; '.join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in c.items()))
        lines.append('')
    lines += [f"**Family result** (both seeds must pass): " + ', '.join(f"{f} {'PASS' if p else 'FAIL'}" for f, p in family.items()), '',
              '**Listening selection** (lower validation bits/event per family): ' + ', '.join(listening.values()), '']
    (OUT / 'ROUND2_CHECKS.md').write_text('\n'.join(lines), encoding='utf-8')
    return result


if __name__ == '__main__':
    print((OUT / 'ROUND2_CHECKS.md').read_text(encoding='utf-8') if run() else '')
