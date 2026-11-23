"""One readable comparison of v1, v2 and any number of v3 runs (validation only).

    python -m src.v3.baselines                       # once (cached): seed-controlled v1/v2 continuations
    python -m src.v3.evaluate --checkpoint models/v3/<run>/best.pt   # per v3 run
    python -m src.v3.compare --runs v3_main v3_no_tempo v3_no_stretch

The report keeps three kinds of evidence apart:
  1. PREDICTION   - likelihood of the real validation music (no sampling): pitch bits per note,
                    and teacher-forced pitch-class calibration if src.v3.bayati_diagnostics was run;
  2. MUSICAL STATISTICS - properties of generated continuations (proxies, not quality):
                    identical 106 prompts, seeds 42 and 43, T=1, +/-12 register guard, 32 events;
  3. HUMAN LISTENING - blind ratings, when listening_analysis results exist (otherwise "pending").
No test data is read. Nothing here selects a model.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

BASELINES = Path('models/v3/baselines/records.jsonl')
DIAGNOSTICS = Path('models/v3/diagnostics/bayati_diagnostics.json')
LISTENING = Path('models/v3/v3_main/evaluation/listening_package/analysis/listening_results.json')
RARE = {'Bayati': (1, 4, 6, 11), 'Rast': (1, 3, 6, 8)}  # training classes under 2.5% (see train.rare_classes)


def note_pcs(tokens, start=0, end=None):
    return [int(t.split(':')[1]) % 12 for t in tokens[start:end] if t.startswith('N:') and 'UNK' not in t]


def token_measures(row):
    tokens, maqam = row['tokens'], row['maqam']
    pcs = note_pcs(tokens)
    finals = [int(t.split(':')[1]) % 12 for i, t in enumerate(tokens[:-1])
              if t.startswith('N:') and 'UNK' not in t and tokens[i + 1] == '<BREAK>']
    late = note_pcs(tokens, 24, 32)
    return {'window_final_tonic': float(pcs[-1] == 0) if pcs else None,
            'phrase_final_tonic': float(np.mean([f == 0 for f in finals])) if finals else None,
            'phrase_finals': len(finals),
            'rare_share': float(np.mean([p in RARE[maqam] for p in pcs])) if pcs else None,
            'rare_share_late': float(np.mean([p in RARE[maqam] for p in late])) if late else None,
            'fifth_share': float(np.mean([p == 7 for p in pcs])) if pcs else None}


def load_rows(runs):
    rows = []
    for line in BASELINES.read_text(encoding='utf-8').splitlines():
        r = json.loads(line)
        r['system'] = r['model']
        rows.append(r)
    for i, run in enumerate(runs):
        for line in (Path('models/v3') / run / 'evaluation' / 'generation_records.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if 'tokens' not in r:
                raise RuntimeError(f'{run}: re-run src.v3.evaluate (records without tokens)')
            if r['model'] == 'v3_lock':
                r['system'] = run
            elif r['model'] == 'human' and i == 0:
                r['system'] = 'human'
            else:
                continue
            rows.append(r)
    for r in rows:
        r.update(token_measures(r))
    return rows


STAT_COLUMNS = (('notes_per_s', 'notes/s', False), ('log_density_error', 'pace error', False),
                ('window_final_tonic', 'last note = tonic', True), ('phrase_final_tonic', 'phrase ends on tonic', True),
                ('rare_share', 'less-common classes', True), ('rare_share_late', 'less-common, events 25-32', True),
                ('fifth_share', '5th share', True), ('repeated_pitch_4gram', 'pitch 4-gram rep.', True),
                ('outside_prompt_register', 'outside register', True), ('rest_ratio', 'rests', True))


def statistics(rows, systems):
    table = []
    for stretch in (1.0, 2.0):
        for maqam in ('Bayati', 'Rast'):
            for system in systems:
                selected = [r for r in rows if r['system'] == system and r['stretch'] == stretch and r['maqam'] == maqam]
                if not selected:
                    continue
                by_perf = defaultdict(list)
                for r in selected:
                    by_perf[r['performance_id']].append(r)
                entry = {'stretch': stretch, 'maqam': maqam, 'system': system, 'samples': len(selected),
                         'phrase_endings': sum(r['phrase_finals'] for r in selected)}
                for key, _, _ in STAT_COLUMNS:
                    values = [np.mean([r[key] for r in rs if r.get(key) is not None]) for rs in by_perf.values()
                              if any(r.get(key) is not None for r in rs)]
                    entry[key] = float(np.mean(values)) if values else None
                table.append(entry)
    pace = {}
    for system in systems:
        for stretch in (1.0, 2.0):
            selected = [r for r in rows if r['system'] == system and r['stretch'] == stretch]
            if len(selected) > 2:
                pace[f'{system}@{stretch:g}x'] = float(np.corrcoef(np.log([r['prompt_rate'] for r in selected]),
                                                                    np.log([max(r['notes_per_s'], 1e-6) for r in selected]))[0, 1])
    return table, pace


def prediction(runs):
    out = {}
    first = json.loads((Path('models/v3') / runs[0] / 'evaluation' / 'comparison.json').read_text(encoding='utf-8'))
    for name in ('lstm_v1', 'lstm_v2'):
        out[name] = first['pitch_bits_per_note'][name]
    for run in runs:
        out[run] = json.loads((Path('models/v3') / run / 'evaluation' / 'comparison.json').read_text(encoding='utf-8'))['pitch_bits_per_note']['lstm_v3']
    calibration = json.loads(DIAGNOSTICS.read_text(encoding='utf-8'))['teacher_forced'] if DIAGNOSTICS.is_file() else None
    return out, calibration


def markdown(runs, bits, calibration, table, pace, listening):
    f = lambda v, p: '—' if v is None else (f'{100 * v:.1f}%' if p else f'{v:.2f}')
    L = ['# Model comparison (validation only)', '',
         f"v3 runs: {', '.join(runs)}. v1/v2: website preset, seeds 42/43 (models/v3/baselines). v3: tempo lock, seeds 42/43. "
         'Identical 106 frozen validation prompts, T=1, +/-12 register guard, 32 events. No test data.', '',
         '## 1. Prediction (likelihood of real validation music; no sampling)', '',
         '| Model | Pitch bits/note (all) | Bayati | Rast |', '|---|---:|---:|---:|']
    for name, v in bits.items():
        L.append(f"| {name} | {v['all']:.3f} | {v['maqam/Bayati']:.3f} | {v['maqam/Rast']:.3f} |")
    if calibration:
        L += ['', 'Teacher-forced calibration, Bayati (predicted / actual share of notes):', '',
              '| Model | tonic | 5th | less-common classes | less-common, Johnny |', '|---|---|---|---|---|']
        for name, scopes in calibration.items():
            a, j = scopes['Bayati/all_notes'], scopes['Bayati/Johnny']
            L.append(f"| {name} | {f(a['tonic_predicted'], 1)} / {f(a['tonic_actual'], 1)} | {f(a['5th_predicted'], 1)} / "
                     f"{f(a['5th_actual'], 1)} | {f(a['rare_predicted'], 1)} / {f(a['rare_actual'], 1)} | "
                     f"{f(j['rare_predicted'], 1)} / {f(j['rare_actual'], 1)} |")
    L += ['', '## 2. Musical statistics of generated continuations (proxies, not quality)', '',
          '"last note = tonic" is the final note of a 32-event window, which almost never coincides with a human phrase '
          'end; "phrase ends on tonic" uses only notes followed by a phrase break (few per system: see n).', '']
    for stretch in (1.0, 2.0):
        for maqam in ('Bayati', 'Rast'):
            L += [f'### {maqam}, prompts at {stretch:g}x', '',
                  '| System | n phrase ends | ' + ' | '.join(label for _, label, _ in STAT_COLUMNS) + ' |',
                  '|---|---:|' + '---:|' * len(STAT_COLUMNS)]
            for e in table:
                if e['stretch'] == stretch and e['maqam'] == maqam:
                    L.append(f"| {e['system']} | {e['phrase_endings']} | " +
                             ' | '.join(f(e[k], p) for k, _, p in STAT_COLUMNS) + ' |')
            L.append('')
    L += ['Pace following (correlation of log prompt and continuation notes/s; human = 0.52):', '']
    L += [f'- {k}: {v:.2f}' for k, v in pace.items()]
    L += ['', '## 3. Human listening (blind ratings)', '']
    if listening:
        criteria = listening.get('criteria', ['continuity_with_prompt', 'maqam_coherence', 'melodic_phrase_quality',
                                              'rhythmic_naturalness', 'overall'])
        L += [f"{listening['ratings']} ratings from {listening['raters']} rater(s); primary outcome: "
              f"{listening.get('primary', 'overall')}.", '',
              '| Scope | System | Ratings | ' + ' | '.join(criteria) + ' |', '|---|---|---:|' + '---:|' * len(criteria)]
        for scope, systems in listening['summary'].items():
            for system, v in systems.items():
                L.append(f"| {scope} | {system} | {v['ratings']} | " + ' | '.join(f'{v[c]:.2f}' for c in criteria) + ' |')
        d = listening['decision']
        L += ['', f"Pre-registered decision ({listening['candidate']} vs {listening['baseline']}): "
              f"{'SELECTABLE' if d['selectable'] else 'NOT selectable'} - " + '; '.join(d['reasons'])]
    else:
        L.append('Pending: no rating sheets analysed yet (python -m src.v3.listening_analysis ...).')
    L += ['', 'Only section 3 measures musical quality. Sections 1-2 are evidence about behaviour, not about beauty.']
    return '\n'.join(L) + '\n'


def run(runs, out_dir='models/v3/comparison', listening_path=LISTENING):
    if not BASELINES.is_file():
        raise RuntimeError('Run python -m src.v3.baselines first')
    rows = load_rows(runs)
    systems = ['human', 'lstm_v1_original', 'lstm_v1_paced', 'lstm_v2_original', 'lstm_v2_paced', *runs]
    table, pace = statistics(rows, systems)
    bits, calibration = prediction(runs)
    listening_path = Path(listening_path)
    listening = json.loads(listening_path.read_text(encoding='utf-8')) if listening_path.is_file() else None
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {'runs': runs, 'prediction': bits, 'calibration': calibration, 'statistics': table, 'pace_following': pace,
              'listening': listening, 'test_set_used': False}
    (out / 'compare.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    (out / 'COMPARE.md').write_text(markdown(runs, bits, calibration, table, pace, listening), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', default=['v3_main'])
    parser.add_argument('--out', default='models/v3/comparison')
    parser.add_argument('--listening', default=str(LISTENING),
                        help='listening_results.json (round 2: models/v3/listening_round2/package/analysis/listening_results.json)')
    args = parser.parse_args()
    run(args.runs, args.out, args.listening)
    print(f'Wrote {args.out}/COMPARE.md')
