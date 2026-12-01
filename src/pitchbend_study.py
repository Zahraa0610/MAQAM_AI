"""Pitch bends in the Taqasim MIDI and the experimental expression layer (train + validation only).

1. Survey: which files carry pitch bends, the declared bend range (RPN 0), amplitudes, onset values on
   half-flat degrees (are bends static microtones or ornaments?), ornament types by maqam / dataset group /
   instrument / duration class, carry-over between notes.
2. Profile: src.expression.fit_profile on TRAINING performances only -> models/pitchbend_v1/expression_profile.json.
3. Validation: the layer is applied to the real notes of the bend-bearing VALIDATION performances and its
   ornament statistics are compared with the bends actually played there, against two simple
   alternatives fixed in advance: no ornaments, and vibrato on every note of 0.15 s or longer.
4. Four rendering conditions on LSTM v1 validation continuations (12-TET / static tuning / expression /
   both): bend statistics and the MIDI round trip.
The frozen test performances are never opened.

    python -m src.pitchbend_study
"""

from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import zipfile

import mido
import numpy as np

from src import expression as X
from src import taqasim_preprocessing as P

OUT = Path('models/pitchbend_v1')
ZIP = Path('data/raw/taqasim/taqasim_midi.zip')
HALF_FLAT = {'Rast': {4, 11}, 'Bayati': {1}}     # degrees the static tuning lowers (offsets from the tonic reference)


def load_performances():
    perfs = [json.loads(line) for line in (P.OUTPUT_DIR / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    return [p for p in perfs if p['split'] in ('train', 'validation')]


def survey(perfs, archive):
    files, notes_rows = [], []
    for p in perfs:
        midi = mido.MidiFile(file=io.BytesIO(archive.read(p['archive_path'])))
        notes, semis = X.notes_with_bends(midi)
        raw = [m for t in midi.tracks for m in t if m.type == 'pitchwheel']
        has = any(abs(c) >= X.MIN_ORNAMENT_CENTS for n in notes for _, c in n['trajectory'])
        files.append({'performance_id': p['performance_id'], 'split': p['split'], 'maqam': p['maqam'],
                      'group': p['dataset_group'], 'instrument': p['instrument'], 'bend_range_semitones': semis,
                      'rpn_declared': any(m.type == 'control_change' and m.control == 101 for t in midi.tracks for m in t),
                      'pitchwheel_messages': len(raw), 'notes': len(notes), 'has_bends': has})
        if not has:
            continue
        for n, ctx in zip(notes, X.note_contexts(notes)):
            kind = X.classify(n['trajectory'], n['offset'] - n['onset'])
            onset_cents = n['trajectory'][0][1]
            notes_rows.append({'performance_id': p['performance_id'], 'split': p['split'], 'maqam': p['maqam'],
                               'group': p['dataset_group'], 'instrument': p['instrument'],
                               'degree': (n['pitch'] - p['tonic_reference_midi']) % 12, 'duration': n['offset'] - n['onset'],
                               'duration_class': ctx['duration_class'], 'phrase_final': ctx['phrase_final'],
                               'onset_cents': onset_cents, 'carried': abs(onset_cents) >= X.MIN_ORNAMENT_CENTS,
                               'peak_cents': max(abs(c) for _, c in n['trajectory']), **kind})
    return files, notes_rows


def rates(rows, key):
    out = {}
    for value in sorted({r[key] for r in rows}, key=str):
        sel = [r for r in rows if r[key] == value]
        c = Counter(r['type'] for r in sel)
        out[str(value)] = {'notes': len(sel), **{t: c[t] / len(sel) for t in ('vibrato', 'glide', 'static', 'none')}}
    return out


def ornament_stats(rows):
    vib = [r for r in rows if r['type'] == 'vibrato']
    by_class = {}
    for dc in ('short', 'mid', 'long'):
        sel = [r for r in rows if r['duration_class'] == dc]
        by_class[dc] = {'notes': len(sel), 'vibrato_rate': float(np.mean([r['type'] == 'vibrato' for r in sel])) if sel else None,
                        'glide_rate': float(np.mean([r['type'] == 'glide' for r in sel])) if sel else None}
    return {'notes': len(rows), 'vibrato_share': float(np.mean([r['type'] == 'vibrato' for r in rows])) if rows else None,
            'glide_share': float(np.mean([r['type'] == 'glide' for r in rows])) if rows else None,
            'vibrato_rate_hz_median': float(np.median([r['rate'] for r in vib])) if vib else None,
            'vibrato_depth_median': float(np.median([r['depth'] for r in vib])) if vib else None,
            'by_duration_class': by_class}


def rendered_rows(real_rows_by_perf, notes_by_perf, ornaments_by_perf):
    out = []
    for pid, notes in notes_by_perf.items():
        for n, o, real in zip(notes, ornaments_by_perf[pid], real_rows_by_perf[pid]):
            duration = n['offset'] - n['onset']
            traj = [(0.0, 0.0)] + list(o['bend']) if o['bend'] else [(0.0, 0.0)]
            out.append({**{k: real[k] for k in ('duration_class', 'phrase_final')}, **X.classify(traj, duration)})
    return out


def validation_check(perfs, archive, profile):
    val = [p for p in perfs if p['split'] == 'validation']
    real, notes_by, real_by = [], {}, {}
    for p in val:
        notes, _ = X.notes_with_bends(mido.MidiFile(file=io.BytesIO(archive.read(p['archive_path']))))
        if not any(abs(c) >= X.MIN_ORNAMENT_CENTS for n in notes for _, c in n['trajectory']):
            continue
        rows = []
        for n, ctx in zip(notes, X.note_contexts(notes)):
            rows.append({'duration_class': ctx['duration_class'], 'phrase_final': ctx['phrase_final'],
                         **X.classify(n['trajectory'], n['offset'] - n['onset'])})
        notes_by[p['performance_id']], real_by[p['performance_id']] = notes, rows
        real += rows
    layer = {pid: X.plan(notes, profile, seed=X.seed_for(notes)) for pid, notes in notes_by.items()}
    everywhere = {}
    for pid, notes in notes_by.items():
        forced = {**profile, 'rates': {k: {**v, 'vibrato': 1.0 if not k.startswith('short') else 0.0, 'glide': 0.0}
                                       for k, v in profile['rates'].items()}}
        everywhere[pid] = X.plan(notes, forced, seed=0)
    none = {pid: [{'type': 'none', 'bend': []} for _ in notes] for pid, notes in notes_by.items()}
    result = {'validation_performances_with_bends': sorted(notes_by), 'actual': ornament_stats(real)}
    for name, orn in (('expression_layer', layer), ('vibrato_on_every_note_over_0.15s', everywhere), ('no_ornaments', none)):
        stats = ornament_stats(rendered_rows(real_by, notes_by, orn))
        err = [abs((stats['by_duration_class'][dc]['vibrato_rate'] or 0) - (result['actual']['by_duration_class'][dc]['vibrato_rate'] or 0))
               for dc in ('short', 'mid', 'long')]
        stats['mean_abs_vibrato_rate_error_by_class'] = float(np.mean(err))
        result[name] = stats
    return result


def four_conditions(profile, records_path=Path('models/motion_ngram_v1/generation/records.jsonl')):
    """LSTM v1 validation continuations (32 events, seed 42) rendered four ways."""
    from src import playback as R
    from src.duration_decoder import DurationDecoder
    from src.microtonal import maqam_tuning as MT
    from src.microtonal import render as MX
    from src import taqasim as T
    vocabulary = json.loads((P.OUTPUT_DIR / 'vocabulary.json').read_text(encoding='utf-8'))
    sha = T.sha256((P.OUTPUT_DIR / 'vocabulary.json').read_bytes())
    decoder = DurationDecoder.load(Path('models/playback_duration_v1/decoder_profile.json'), sha)
    rows = [json.loads(line) for line in records_path.open(encoding='utf-8')]
    rows = [r for r in rows if r['model'] == 'lstm_v1' and r['length'] == 32 and r['seed'] == 42]
    summary = defaultdict(list)
    round_trip = {'files': 0, 'max_error_cents': 0.0, 'keys_identical': True, 'onset_static_ok': True}
    for r in rows:
        timeline = R.token_timeline(r['tokens'], r['maqam'], vocabulary['duration_edges_s'], duration_decoder=decoder)
        notes = list(timeline.notes)
        if not notes:
            continue
        tonic = vocabulary['tonic_reference_midi'][r['maqam']]
        static = [n['cents'] for n in MT.annotate(notes, r['maqam'], tonic, MT.PROVISIONAL_DIARMAQAR)]
        orn = X.plan(notes, profile, seed=X.seed_for(notes), static_cents=static)
        for name, cents, bends in (('12-TET', [0] * len(notes), False), ('static tuning', static, False),
                                   ('expression', [0] * len(notes), True), ('tuning + expression', static, True)):
            total = [abs(c) for c in cents]
            if bends:
                total = [max([abs(c)] + [abs(c + b) for _, b in o['bend']]) for c, o in zip(cents, orn)]
            summary[name].append({'retuned': float(np.mean([c != 0 for c in cents])),
                                  'ornamented': float(np.mean([bool(o['bend']) for o in orn])) if bends else 0.0,
                                  'max_abs_cents': float(max(total)), 'mean_abs_static': float(np.mean([abs(c) for c in cents]))})
        attached = X.attach(notes, orn, static)
        data = MX.microtonal_midi_bytes(attached, program=24)
        check = MX.verify_trajectories(data, attached)
        round_trip['files'] += 1
        round_trip['max_error_cents'] = max(round_trip['max_error_cents'], check['max_error_cents'])
        round_trip['keys_identical'] &= check['keys_identical']
        round_trip['onset_static_ok'] &= check['onset_static_ok']
    return {name: {k: float(np.mean([v[k] for v in vals])) for k in vals[0]} for name, vals in summary.items()}, round_trip


def figure(notes_rows, profile, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    vib = [r for r in notes_rows if r['type'] == 'vibrato' and r['split'] == 'train']
    axes[0].hist([r['rate'] for r in vib], bins=20, color='#264653')
    axes[0].axvline(profile['vibrato']['rate_hz'], color='k', ls='--')
    axes[0].set(title=f'vibrato rate (train, n={len(vib)})', xlabel='Hz')
    axes[1].hist([r['depth'] for r in vib], bins=20, color='#2a9d8f')
    axes[1].axvline(profile['vibrato']['depth_cents'], color='k', ls='--')
    axes[1].set(title='vibrato half peak-to-peak depth', xlabel='cents')
    for degree_set, label in ((True, 'half-flat degrees'), (False, 'other degrees')):
        sel = [r['onset_cents'] for r in notes_rows if (r['degree'] in HALF_FLAT[r['maqam']]) == degree_set]
        axes[2].hist(sel, bins=40, alpha=.6, label=f'{label} (n={len(sel)})', range=(-100, 100))
    axes[2].set(title='bend at note onset (bend-bearing files)', xlabel='cents', yscale='log')
    axes[2].legend(fontsize=8)
    fig.suptitle('Pitch bends in the Taqasim MIDI are ornaments, not static microtones')
    fig.tight_layout()
    fig.savefig(out / 'fig_pitchbend_survey.png', dpi=150)
    plt.close(fig)


def demo_trajectory_figure(profile, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    notes = [{'onset': 0.0, 'offset': 0.8, 'pitch': 64}, {'onset': 0.8, 'offset': 1.0, 'pitch': 62},
             {'onset': 1.0, 'offset': 1.5, 'pitch': 60}]
    forced = {**profile, 'rates': {k: {**v, 'vibrato': 1.0} for k, v in profile['rates'].items()}}
    orn = X.plan(notes, forced, seed=1, static_cents=[-46, 0, 0])
    fig, ax = plt.subplots(figsize=(8, 3))
    for n, o, s in zip(notes, orn, (-46, 0, 0)):
        t = [n['onset']] + [n['onset'] + b[0] for b in o['bend']] + [n['offset']]
        c = [n['pitch'] * 100 + s] + [n['pitch'] * 100 + s + b[1] for b in o['bend']] + [n['pitch'] * 100 + s + (o['bend'][-1][1] if o['bend'] else 0)]
        ax.plot(t, c, color='#e76f51')
        ax.hlines(n['pitch'] * 100, n['onset'], n['offset'], color='#999', ls=':')
    ax.set(xlabel='seconds', ylabel='cents (MIDI x 100)', title='Rendered pitch: static tuning (E −46¢) + data-derived vibrato on long notes')
    fig.tight_layout()
    fig.savefig(out / 'fig_rendered_trajectory.png', dpi=150)
    plt.close(fig)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    perfs = load_performances()
    archive = zipfile.ZipFile(ZIP)
    files, notes_rows = survey(perfs, archive)
    profile = X.fit_profile([p for p in perfs if p['split'] == 'train'], ZIP)
    path = OUT / 'expression_profile.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != profile:
        raise RuntimeError('expression_profile.json exists with different content; refusing to overwrite')
    path.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
    train_rows = [r for r in notes_rows if r['split'] == 'train']
    half_flat = [r for r in notes_rows if r['degree'] in HALF_FLAT[r['maqam']]]
    report = {
        'files': {'total': len(files), 'with_bends': sum(f['has_bends'] for f in files),
                  'by_group': {g: {'files': sum(f['group'] == g for f in files), 'with_bends': sum(f['has_bends'] for f in files if f['group'] == g),
                                   'bend_range_semitones': dict(Counter(f['bend_range_semitones'] for f in files if f['group'] == g)),
                                   'rpn_declared': sum(f['rpn_declared'] for f in files if f['group'] == g)}
                               for g in sorted({f['group'] for f in files})},
                  'with_bends_by_instrument': dict(Counter(f['instrument'] for f in files if f['has_bends'])),
                  'with_bends_by_maqam': dict(Counter(f['maqam'] for f in files if f['has_bends'])),
                  'with_bends_by_split': dict(Counter(f['split'] for f in files if f['has_bends']))},
        'notes_in_bend_bearing_files': len(notes_rows),
        'ornament_types_train': dict(Counter(r['type'] for r in train_rows)),
        'rates_train_by': {k: rates(train_rows, k) for k in ('instrument', 'maqam', 'duration_class', 'phrase_final')},
        'half_flat_onset': {'notes': len(half_flat), 'share_onset_within_5_cents': float(np.mean([abs(r['onset_cents']) < 5 for r in half_flat])),
                            'median_onset_cents': float(np.median([r['onset_cents'] for r in half_flat]))},
        'carry_over_into_next_note_share': float(np.mean([r['carried'] for r in notes_rows])),
        'profile': profile,
        'validation_check': validation_check(perfs, archive, profile),
        'test_set_used': False,
    }
    report['four_conditions'], report['midi_round_trip'] = four_conditions(profile)
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    figure(notes_rows, profile, OUT)
    demo_trajectory_figure(profile, OUT)
    (OUT / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    return report


def markdown(r):
    f, v, prof = r['files'], r['validation_check'], r['profile']
    lines = ['# Pitch-bend study and expression layer (train + validation only)', '',
             f"- Files with any pitch bend: **{f['with_bends']} of {f['total']}**; by group: " +
             '; '.join(f"{g}: {d['with_bends']}/{d['files']} (declared bend range {d['bend_range_semitones']})" for g, d in f['by_group'].items()),
             f"- Bend-bearing files by instrument: {f['with_bends_by_instrument']}; by maqam: {f['with_bends_by_maqam']}; by split: {f['with_bends_by_split']}",
             f"- Half-flat degrees (Rast E/B, Bayati E) at note onset: {r['half_flat_onset']['share_onset_within_5_cents']:.1%} within ±5 cents "
             f"(median {r['half_flat_onset']['median_onset_cents']:.1f}) -> the bends do **not** encode static microtones.",
             f"- Ornament types (training notes in bend-bearing files): {r['ornament_types_train']}",
             f"- Bend still active at the next note's onset (carry-over): {r['carry_over_into_next_note_share']:.2%} of notes", '',
             '## Training rates by duration class', '', '| class | notes | vibrato | glide |', '|---|---|---|---|']
    for k, d in r['rates_train_by']['duration_class'].items():
        lines.append(f"| {k} | {d['notes']} | {d['vibrato']:.1%} | {d['glide']:.1%} |")
    lines += ['', f"Vibrato (n={prof['vibrato']['count']}): median {prof['vibrato']['rate_hz']:.2f} Hz, half peak-to-peak "
              f"{prof['vibrato']['depth_cents']:.0f} cents, starts at {prof['vibrato']['delay_fraction']:.0%} of the note; source centre "
              f"{prof['vibrato']['source_centre_cents']:+.0f} cents (not reproduced: zero-mean in the layer).",
              f"Glides (n={prof['glide']['count']}): upward {prof['glide']['upward_share']:.0%}, toward the next note "
              f"{prof['glide']['toward_next_note_share']:.0%} -> no consistent direction, so the layer **omits glides**.", '',
              '## Validation check (held-out bend-bearing performances)', '',
              f"Performances: {v['validation_performances_with_bends']}", '',
              '| rendering | vibrato share | short / mid / long vibrato rate | mean abs rate error by class | median Hz | median depth |', '|---|---|---|---|---|---|']
    for name in ('actual', 'expression_layer', 'vibrato_on_every_note_over_0.15s', 'no_ornaments'):
        s = v[name]
        by = ' / '.join(f"{(s['by_duration_class'][dc]['vibrato_rate'] or 0):.1%}" for dc in ('short', 'mid', 'long'))
        lines.append(f"| {name} | {s['vibrato_share']:.1%} | {by} | {s.get('mean_abs_vibrato_rate_error_by_class', 0):.3f} | "
                     f"{s['vibrato_rate_hz_median'] or 0:.2f} | {s['vibrato_depth_median'] or 0:.0f} |")
    lines += ['', '## Four rendering conditions (LSTM v1, 106 validation continuations, 32 events)', '',
              '| condition | notes retuned | notes ornamented | max |cents| per file | mean |static| cents |', '|---|---|---|---|---|']
    for name, s in r['four_conditions'].items():
        lines.append(f"| {name} | {s['retuned']:.1%} | {s['ornamented']:.1%} | {s['max_abs_cents']:.0f} | {s['mean_abs_static']:.1f} |")
    rt = r['midi_round_trip']
    lines += ['', f"MIDI round trip (tuning + expression, {rt['files']} files): keys identical {rt['keys_identical']}, every note starts at its "
              f"static value {rt['onset_static_ok']}, max decoded error {rt['max_error_cents']:.3f} cents.", '']
    return '\n'.join(lines)


if __name__ == '__main__':
    result = run()
    print(json.dumps({k: result[k] for k in ('files', 'half_flat_onset', 'ornament_types_train', 'midi_round_trip')}, indent=1))
