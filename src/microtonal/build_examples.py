"""Build the microtonal prototype examples (non-destructive; writes only models/microtonal_prototype/
and prototypes/microtonal/demo_data.js).

    python -m src.microtonal.build_examples

Inputs are read-only: two existing v3 generations from the round-2 listening package (frozen
VALIDATION tasks; no test data), plus handcrafted context demos that are labelled as such.
"""

import csv
import json
from pathlib import Path

from src import playback as R
from src import taqasim as T
from src.microtonal import maqam_tuning as MT
from src.microtonal import render as X

OUT = Path('models/microtonal_prototype')
EXAMPLES = OUT / 'examples'
BROWSER_DATA = Path('prototypes/microtonal/demo_data.js')
LISTENING = Path('models/v3/listening_round2/package')
TONIC_MIDI = {'Rast': 60, 'Bayati': 62}


def generated_example(task, system='v3_stretch_moderate_s42'):
    key = json.loads((LISTENING / 'PRIVATE_answer_key.json').read_text(encoding='utf-8'))
    if key.get('test_set_used'):
        raise RuntimeError('Listening package reports test-set use')
    stim = [s for s in key['stimuli'] if s['task'] == task and s['system'] == system][0]
    path = LISTENING / 'stimuli' / f'task{task:02d}' / f"{stim['label']}.mid"
    midi = T.read_midi(path.read_bytes())
    notes = [{k: n[k] for k in ('onset', 'offset', 'pitch', 'velocity')} for n in T.extract_notes(midi)]
    marker, now = None, 0.0
    for msg in midi:
        now += msg.time
        if msg.type == 'marker' and msg.text == 'continuation':
            marker = now
    tag = '' if system == 'v3_stretch_moderate_s42' else f"_{system}"
    return {'id': f"generated_{stim['maqam'].lower()}_task{task:02d}{tag}", 'maqam': stim['maqam'], 'notes': notes,
            'marker_s': marker, 'kind': 'generated',
            'provenance': f"{path.as_posix()} ({system}, frozen validation task {stim['task_id']}); "
                          'prompt (human) followed by model continuation at the marker'}


def fresh_v3_bayati(checkpoint='models/v3/v3_stretch_moderate_s42/best.pt', seed=42, length=32):
    """INFERENCE ONLY with an existing checkpoint (no training, weights untouched).

    Selection rule (fixed before listening): the frozen VALIDATION Bayati task whose 64-event prompt
    contains the most E (segah, +2 pitch class) notes; ties -> first task. Decoding = studio
    'balanced' preset (temperature 1.0, register margin 12)."""
    import numpy as np
    from src.v3.serve import V3Generator
    tasks = json.loads(Path('configs/taqasim_v1/continuation_tasks.json').read_text(encoding='utf-8'))['tasks']
    perfs = {}
    for line in Path('data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines():
        p = json.loads(line)
        if p['split'] == 'validation' and p['maqam'] == 'Bayati':
            perfs[p['performance_id']] = p
    best = None
    for t in tasks:
        if t['split'] != 'validation' or t['maqam'] != 'Bayati':
            continue
        ev = perfs[t['performance_id']]['events']
        start = max(0, t['cut'] - 64)
        count = sum(1 for k, po in zip(ev['kind'][start:t['cut']], ev['pitch_offset'][start:t['cut']])
                    if k == 'note' and po % 12 == 2)
        if best is None or count > best[0]:
            best = (count, t)
    count, task = best
    ev = perfs[task['performance_id']]['events']
    keys = ('kind', 'pitch_offset', 'duration_s', 'onset_s', 'offset_s', 'duration_basis')
    events = [{k: ev[k][i] for k in keys} for i in range(max(0, task['cut'] - 64), task['cut'])]
    generator = V3Generator('.', checkpoint)
    _, continuation, _ = generator.continue_events(events, 'Bayati', length, np.random.default_rng([seed, 0]),
                                                   temperature=1.0, top_p=1.0, register_margin=12)
    t0 = events[0]['onset_s']
    prompt_notes = [{'onset': e['onset_s'] - t0, 'offset': e['offset_s'] - t0, 'pitch': 62 + e['pitch_offset'],
                     'velocity': 80} for e in events if e['kind'] == 'note']
    prompt_end = max(n['offset'] for n in prompt_notes)
    joined = R.join_timelines(R.Timeline(tuple(prompt_notes), prompt_end), continuation)
    return {'id': 'generated_bayati_fresh_v3', 'maqam': 'Bayati', 'kind': 'generated',
            'notes': [{k: n[k] for k in ('onset', 'offset', 'pitch', 'velocity')} for n in joined.notes],
            'marker_s': prompt_end,
            'provenance': (f'Fresh inference with {checkpoint} (seed {seed}, T=1.0, register margin 12) on frozen '
                           f"validation task {task['task_id']} ({count} E notes in the prompt; selection rule in "
                           'build_examples.fresh_v3_bayati). Prompt = human performance events, then continuation.')}


def phrase(pitches, start=0.0, ioi=0.32, gate=0.28, velocity=90):
    return [{'onset': round(start + i * ioi, 4), 'offset': round(start + i * ioi + gate, 4), 'pitch': p,
             'velocity': velocity} for i, p in enumerate(pitches)]


def context_demos():
    """Handcrafted (NOT model output). Phrases start 4 s apart (> 1 s silence) so they do not interact."""
    rast = (phrase([60, 62, 64, 65, 67, 69, 71, 72])                      # ascending: E and B lowered
            + phrase([72, 70, 69, 67, 65, 64, 62, 60], start=4.0)        # descending: B-flat unchanged, E lowered
            + phrase([62, 64, 66, 67, 66, 64, 62], start=8.0)            # F-sharp nearby: E guarded (kept)
            + phrase([60, 62, 63, 65, 67, 65, 63, 62, 60], start=12.0))  # E-flat (Nahawand colour): unchanged
    bayati = (phrase([62, 64, 65, 67, 69, 70, 72, 74])                   # ascending: E lowered
              + phrase([74, 72, 70, 69, 67, 65, 64, 62], start=4.0)      # descending: E lowered, B-flat unchanged
              + phrase([62, 63, 66, 67, 66, 63, 62], start=8.0)          # Hijaz on D (E-flat, F-sharp): unchanged
              + phrase([67, 65, 64, 66, 64, 62], start=12.0))            # E next to F-sharp: guarded (kept)
    note = 'Handcrafted phrases (not model output) showing which notes change and which stay at 12-TET.'
    return [{'id': 'context_demo_rast', 'maqam': 'Rast', 'notes': rast, 'marker_s': None, 'kind': 'handcrafted',
             'provenance': note},
            {'id': 'context_demo_bayati', 'maqam': 'Bayati', 'notes': bayati, 'marker_s': None,
             'kind': 'handcrafted', 'provenance': note}]


def validation_guard_rates(window=4):
    """How often the guard would fire on frozen VALIDATION performances (never the test split)."""
    rows = [json.loads(line) for line in Path('data/processed/taqasim_v1/performances.jsonl')
            .read_text(encoding='utf-8').splitlines()]
    result = {}
    for maqam in ('Rast', 'Bayati'):
        totals = {'notes': 0, 'candidates': 0, 'guarded': 0}
        for p in rows:
            if p['split'] != 'validation' or p['maqam'] != maqam:
                continue
            ev = p['events']
            notes = [{'onset': on, 'offset': off, 'pitch': TONIC_MIDI[maqam] + po, 'velocity': 80}
                     for k, on, off, po in zip(ev['kind'], ev['onset_s'], ev['offset_s'], ev['pitch_offset'])
                     if k == 'note']
            s = MT.summary(MT.annotate(notes, maqam, TONIC_MIDI[maqam],
                                       MT.ContextProfile('w', MT.PROVISIONAL_DIARMAQAR.cents, '', window=window)))
            for k in totals:
                totals[k] += s[k]
        totals['guarded_share_of_candidates'] = round(totals['guarded'] / totals['candidates'], 4)
        totals['retuned_share_of_notes'] = round((totals['candidates'] - totals['guarded']) / totals['notes'], 4)
        result[maqam] = totals
    return result


def build_one(example, bank):
    maqam, tonic = example['maqam'], TONIC_MIDI[example['maqam']]
    annotated = MT.annotate(example['notes'], maqam, tonic)
    stem = EXAMPLES / example['id']
    stem.mkdir(parents=True, exist_ok=True)
    (stem / 'annotation.json').write_text(json.dumps({**{k: example[k] for k in ('id', 'maqam', 'kind', 'provenance',
                                                                               'marker_s')},
                                                      'tonic_midi': tonic, 'profile': MT.PROVISIONAL_DIARMAQAR.name,
                                                      'profile_source': MT.PROVISIONAL_DIARMAQAR.source,
                                                      'summary': MT.summary(annotated), 'notes': annotated},
                                                     indent=1), encoding='utf-8')
    with (stem / 'notes.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['onset_s', 'pitch', 'degree', 'cents', 'confidence', 'reason'])
        for n in annotated:
            w.writerow([f"{n['onset']:.3f}", n['pitch'], n['degree'], n['cents'], n['confidence'], n['reason']])
    X.write_microtonal_midi(annotated, stem / '12tet.mid', marker_s=example['marker_s'], use_cents=False)
    X.write_microtonal_midi(annotated, stem / 'maqam_pitchbend.mid', marker_s=example['marker_s'])
    report = {'midi_12tet': X.verify_midi(stem / '12tet.mid', [{**n, 'cents': 0.0} for n in annotated]),
              'midi_maqam': X.verify_midi(stem / 'maqam_pitchbend.mid', annotated)}
    for instrument, render in (('guitar', lambda use: X.render_guitar(annotated, use, bank)),
                               ('oudlike', lambda use: X.render_oudlike(annotated, use))):
        a, b = render(False), render(True)
        loud = X.write_pair(stem / f'{instrument}_12tet.wav', stem / f'{instrument}_maqam.wav', a, b)
        X.write_ab(stem / f'{instrument}_AB_12tet_then_maqam.wav', a, b)
        check = X.audible_check(annotated, a, b)
        report[f'audio_{instrument}'] = {**loud, **{k: v for k, v in check.items() if k != 'rows'}}
        (stem / f'{instrument}_pitch_measurements.json').write_text(json.dumps(check, indent=1), encoding='utf-8')
    report['summary'] = MT.summary(annotated)
    (stem / 'verification.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return annotated, report


def main():
    bank = R.SampleBank(X.GUITAR_SFZ, release_s=0.03)
    # Rast v3 (round-2 task 3); Bayati LSTM v1 = production default (task 2, most E notes among the 4 Bayati
    # tasks); fresh v3 Bayati (prompt rich in E); Bayati task 1 = a generation where nothing should change.
    examples = [generated_example(3), generated_example(2, 'lstm_v1'), fresh_v3_bayati(), generated_example(1)]
    examples += context_demos()
    browser, reports = [], {}
    for example in examples:
        annotated, report = build_one(example, bank)
        reports[example['id']] = report
        browser.append({'id': example['id'], 'maqam': example['maqam'], 'kind': example['kind'],
                        'provenance': example['provenance'], 'marker_s': example['marker_s'],
                        'notes': [{k: n[k] for k in ('onset', 'offset', 'pitch', 'velocity', 'degree',
                                                     'pitch_class_offset', 'candidate', 'guarded', 'reason')}
                                  for n in annotated]})
        print(example['id'], json.dumps({k: (v if k == 'summary' else {kk: vv for kk, vv in v.items()
                                                                       if kk in ('ok', 'max_cents_error', 'bent_notes',
                                                                                 'max_abs_error_cents', 'measured_notes',
                                                                                 'active_rms_dbfs')})
                                         for k, v in report.items()}))
    reports['validation_guard_rates_window4'] = validation_guard_rates()
    print('guard rates', reports['validation_guard_rates_window4'])
    (OUT / 'verification_summary.json').write_text(json.dumps(reports, indent=1), encoding='utf-8')
    BROWSER_DATA.parent.mkdir(parents=True, exist_ok=True)
    payload = {'profile': {'name': MT.PROVISIONAL_DIARMAQAR.name, 'source': MT.PROVISIONAL_DIARMAQAR.source,
                           'cents': MT.PROVISIONAL_DIARMAQAR.cents, 'window': MT.PROVISIONAL_DIARMAQAR.window},
               'examples': browser}
    BROWSER_DATA.write_text('// Generated by python -m src.microtonal.build_examples. Do not edit.\n'
                            f'window.MICROTONAL_DATA = {json.dumps(payload)};\n', encoding='utf-8')


if __name__ == '__main__':
    main()
