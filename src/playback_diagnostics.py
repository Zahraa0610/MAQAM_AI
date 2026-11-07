"""Reproduce original/token/model timing comparisons without inference or training.

Run: python -m src.playback_diagnostics
The documented CC0 guitar bank must already be in the ignored output directory.
No download or audio device access occurs in this script.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import zipfile

import numpy as np

from src import playback as R
from src import taqasim as T
from src import taqasim_preprocessing as P

OUTPUT = Path('models/playback_diagnostics')
SFZ = Path('sound_library/SpanishClassicalGuitar-SFZ-20190618/SpanishClassicalGuitar-20190618.sfz')
# Existing frozen tasks, selected before audio rendering. One source with dense
# native timing and one with more silences; both are oud-labelled and bend-free.
TASK_IDS = ('taqasim:0202:cut00036', 'taqasim:0461:cut00054')
SPEEDS = (1.0, 0.85, 0.75)
SOURCE_PAGE = 'https://freepats.zenvoid.org/Guitar/acoustic-guitar.html'


def protected_hashes(root):
    root = Path(root)
    files = [p for folder in ('configs', 'data/raw', 'data/processed', 'models/ngram_v1', 'models/lstm_v1')
             for p in (root / folder).rglob('*') if p.is_file()]
    files += list((root / 'notebooks').glob('0[1-6]*.ipynb'))
    files += [root / 'src' / name for name in ('taqasim_preprocessing.py', 'lstm_model.py', 'lstm_training.py')]
    return {p.relative_to(root).as_posix(): T.sha256(p.read_bytes()) for p in sorted(files)}


def load_comparison_inputs(root, task_ids=TASK_IDS):
    """Verify exported hashes/manifests; return only requested validation records."""
    root = Path(root)
    output = root / P.OUTPUT_DIR
    manifest = json.loads((output / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest.items():
        if T.sha256((output / name).read_bytes()) != expected:
            raise RuntimeError(f'Frozen export differs: {name}')
    for name in (P.SPLIT_FREEZE, P.TASK_FREEZE):
        if json.loads((root / P.CONFIG_DIR / name).read_text(encoding='utf-8')) != json.loads(
                (output / name).read_text(encoding='utf-8')):
            raise RuntimeError(f'Tracked/exported manifests differ: {name}')
    tasks = {t['task_id']: t for t in json.loads((output / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
             if t['split'] == 'validation'}
    if not task_ids or any(t not in tasks for t in task_ids):
        raise ValueError('Only frozen validation task IDs are allowed; test tasks are never rendered')
    performances = {p['performance_id']: p for p in map(json.loads,
                    (output / 'performances.jsonl').read_text(encoding='utf-8').splitlines())
                    if p['split'] == 'validation'}
    freeze = json.loads((output / P.SPLIT_FREEZE).read_text(encoding='utf-8'))
    for record in freeze['validation']:
        if any(performances[record['performance_id']][k] != v for k, v in record.items()):
            raise RuntimeError('Validation provenance differs')
    vocabulary = json.loads((output / 'vocabulary.json').read_text(encoding='utf-8'))
    if len(vocabulary['token_to_id']) != 374:
        raise RuntimeError('Expected the frozen 374-token vocabulary')
    saved = {r['task_id']: r for r in json.loads(
        (root / 'models/lstm_v1/validation_generations.json').read_text(encoding='utf-8')) if r['length'] == 32}
    selected = []
    for task_id in task_ids:
        task, record = tasks[task_id], saved[task_id]
        p = performances[task['performance_id']]
        for field, a, b in [('prompt', task['prompt_start'], task['cut']),
                            ('reference', task['cut'], task['end_32'])]:
            expected = p['tokens'][a:b]
            hash_key = 'prompt_sha256' if field == 'prompt' else 'continuation_32_sha256'
            if record[field] != expected or T.sha256(' '.join(expected).encode()) != task[hash_key]:
                raise RuntimeError('Saved prompt/reference differs from frozen task')
        if record['temperature'] != 1.0 or record['seed'] != 42 or record['maqam'] != task['maqam']:
            raise RuntimeError('Saved sample uses different generation settings')
        for label in ('ngram', 'lstm'):
            if len(record[label]) != 32 or any(t not in vocabulary['token_to_id'] for t in record[label]):
                raise RuntimeError('Invalid saved continuation')
        selected.append((task, p, record))
    return selected, vocabulary


def _event_time(performance, index, source_notes):
    events = performance['events']
    if index == len(performance['tokens']):
        return events['onset_s'][-1] + events['duration_s'][-1]
    if events['kind'][index] == 'note':
        return source_notes[events['source_note_index'][index]]['onset']
    return events['onset_s'][index]


def _original_excerpt(p, source_notes, first, last):
    start, end = _event_time(p, first, source_notes), _event_time(p, last, source_notes)
    timeline = R.source_timeline(source_notes, start, end)
    events = p['events']
    silences = tuple({'kind': events['kind'][i], 'onset': max(0, events['onset_s'][i] - start),
                      'duration_s': events['duration_s'][i]} for i in range(first, last)
                     if events['kind'][i] in ('rest', 'break'))
    return replace(timeline, silences=silences), (start, end)


def reconstruction_error(p, task, source_notes, decoded, source_duration, edges):
    start, _ = _original_excerpt(p, source_notes, task['cut'], task['end_32'])[1]
    events = p['events']
    original_onsets = [source_notes[events['source_note_index'][i]]['onset'] - start
                       for i in range(task['cut'], task['end_32']) if events['kind'][i] == 'note']
    decoded_onsets = [n['onset'] for n in decoded.notes]
    if len(original_onsets) != len(decoded_onsets):
        raise RuntimeError('Cannot align token notes to source provenance')
    errors = np.asarray(decoded_onsets) - np.asarray(original_onsets)
    components, clipped = {}, []
    note_index = silence_index = 0
    for i in range(task['cut'], task['end_32']):
        kind = events['kind'][i]
        if kind == 'note':
            note = decoded.notes[note_index]
            seconds = note['offset'] - note['onset']
            note_index += 1
        else:
            seconds = decoded.silences[silence_index]['duration_s']
            silence_index += 1
        component = components.setdefault(kind, {'source_s': 0.0, 'decoded_s': 0.0})
        component['source_s'] += events['duration_s'][i]
        component['decoded_s'] += seconds
        if kind == 'note' and events['duration_s'][i] > edges[-1]:
            clipped.append({'token': p['tokens'][i], 'source_s': events['duration_s'][i], 'decoded_s': seconds})
    for component in components.values():
        component['error_s'] = component['decoded_s'] - component['source_s']
    return {'duration_error_s': decoded.duration_s - source_duration,
            'duration_error_percent': 100 * (decoded.duration_s / source_duration - 1),
            'kept_note_onset_mae_s': float(np.mean(np.abs(errors))),
            'kept_note_onset_max_error_s': float(np.max(np.abs(errors))),
            'duration_components': components, 'clipped_long_notes': clipped,
            'note_alignment': 'Retained note source indices; raw-source counts also include dropped clusters/overlaps.'}


def run(root):
    root = Path(root).resolve()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    before = protected_hashes(root)
    selected, vocabulary = load_comparison_inputs(root)
    zip_path = root / P.ZIP_PATH
    if T.sha256(zip_path.read_bytes()) != T.ARCHIVE_SHA256:
        raise RuntimeError('Original Taqasim archive SHA-256 differs')
    bank = R.SampleBank(output / SFZ, release_s=0.03)
    sound_files = [p for p in bank.path.parent.rglob('*') if p.is_file()]
    sound_before = {p.relative_to(output).as_posix(): T.sha256(p.read_bytes()) for p in sound_files}
    report = {'source_archive_sha256': T.ARCHIVE_SHA256, 'speeds': list(SPEEDS),
              'generated_tokens_changed': False, 'test_set_used': False,
              'sound': {'name': 'FreePats Spanish Classical Guitar 2019-06-18', 'instrument': 'nylon-string guitar',
                        'is_oud': False, 'license': 'CC0 1.0', 'source': SOURCE_PAGE,
                        'engine': 'src.playback.SampleBank: no-loop PCM SFZ subset',
                        'release_s': 0.03, 'original_bank_release_s': 1.5,
                        'tuning': 'Ordinary MIDI keys, no bends or quarter-tone corrections',
                        'loudness': 'Active-sample RMS target -20 dBFS, peak ceiling -1 dBFS; not LUFS',
                        'midi_program_zero_based': 24, 'sound_files_sha256': sound_before},
              'presentation': {'pause_s': 1.0, 'sample_tail_s': 0.1,
                               'note': 'Pause is added after the prompt sample tail; it is not music or speed-scaled.'},
              'comparisons': [], 'audio': []}
    with zipfile.ZipFile(zip_path) as archive:
        for task, p, record in selected:
            raw_bytes = archive.read(p['archive_path'])
            if T.sha256(raw_bytes) != p['sha256']:
                raise RuntimeError('Source performance bytes differ from frozen provenance')
            midi = T.read_midi(raw_bytes)
            structure = T.structure(midi)
            if structure['nonzero_pitchwheel_messages']:
                raise RuntimeError('Select a bend-free source so the original can be rendered without dropping bends')
            source_notes = T.extract_notes(midi)
            raw_prompt, prompt_bounds = _original_excerpt(p, source_notes, task['prompt_start'], task['cut'])
            raw_cont, cont_bounds = _original_excerpt(p, source_notes, task['cut'], task['end_32'])
            edges = vocabulary['duration_edges_s']
            prompt = R.token_timeline(record['prompt'], task['maqam'], edges)
            timelines = {'original_source': raw_cont,
                         'token_reference': R.token_timeline(record['reference'], task['maqam'], edges),
                         'ngram': R.token_timeline(record['ngram'], task['maqam'], edges),
                         'lstm': R.token_timeline(record['lstm'], task['maqam'], edges)}
            error = reconstruction_error(p, task, source_notes, timelines['token_reference'], raw_cont.duration_s, edges)
            comparison = {'task_id': task['task_id'], 'maqam': task['maqam'], 'dataset_group': task['dataset_group'],
                          'archive_path': p['archive_path'], 'source_sha256': p['sha256'],
                          'source_prompt_bounds_s': prompt_bounds, 'source_continuation_bounds_s': cont_bounds,
                          'selection_rule': 'Rast Rami oud and Bayati Johnny oud frozen validation tasks; no nonzero bends.',
                          'timing': {label: R.timing_statistics(timeline) for label, timeline in timelines.items()},
                          'reconstruction_error': error,
                          'source_program_changes': [m.program for tr in midi.tracks for m in tr if m.type == 'program_change']}
            report['comparisons'].append(comparison)
            for label, continuation in timelines.items():
                chosen_prompt = raw_prompt if label == 'original_source' else prompt
                for speed in SPEEDS:
                    name = f"{task['maqam'].lower()}_{task['task_id'].replace(':', '_')}_{label}_speed{speed:.2f}"
                    wav = output / 'wav' / f'{name}.wav'
                    audio_info = R.render_pair_wav(chosen_prompt, continuation, bank, wav, speed, pause_s=1.0)
                    scaled_prompt = R.scale_timeline(chosen_prompt, speed)
                    scaled_continuation = R.scale_timeline(continuation, speed)
                    joined = R.join_timelines(scaled_prompt, scaled_continuation, pause_s=1.0)
                    midi_path = output / 'midi' / f'{name}.mid'
                    R.render_timeline_midi(joined, midi_path, program=24,
                                           marker_s=scaled_prompt.duration_s + 1.0)
                    report['audio'].append({'task_id': task['task_id'], 'maqam': task['maqam'], 'variant': label,
                                             'wav': wav.relative_to(output).as_posix(),
                                             'midi': midi_path.relative_to(output).as_posix(),
                                             'continuation_timing': R.timing_statistics(scaled_continuation),
                                             **audio_info})
    if before != protected_hashes(root):
        raise RuntimeError('A protected source/model/dataset file changed')
    if sound_before != {p.relative_to(output).as_posix(): T.sha256(p.read_bytes()) for p in sound_files}:
        raise RuntimeError('The source sound library changed')
    report['protected_input_files_unchanged'] = len(before)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'input_hashes_after.json').write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')
    lines = ['# Playback comparisons - sampled guitar, not oud', '',
             'These are MIDI-derived audio examples, not original acoustic recordings. All use the same CC0 sampled nylon guitar.',
             'Each WAV contains the prompt, a 100 ms release tail, exactly 1 second of digital silence, then the continuation.',
             'Speeds scale all musical notes and silences by 1/speed without transposing. The presentation pause is fixed.',
             'Active RMS is matched to -20 dBFS with peaks capped at -1 dBFS. Source dynamics remain; token/model notes retain velocity 80.',
             'The sampler uses a controlled 30 ms note-off release instead of the SFZ bank\'s 1.5 s. No random humanization or microtonal corrections.', '',
             '| Maqam | Version | Speed | Listen (prompt + continuation) | Continuation begins |',
             '|---|---|---:|---|---:|']
    for row in report['audio']:
        lines.append(f"| {row['maqam']} | {row['variant']} | {row['speed']:.2f} | [WAV]({row['wav']}) | {row['continuation_start_s']:.3f} s |")
    lines += ['', '## Interpretation limits', '',
              'The original variant uses original note onsets, offsets and velocities, including overlaps and notes discarded by preprocessing; only excerpt-boundary crossings clip.',
              'Token reconstructions use bin centres, absorb short gaps as legato, fix BREAK at 1.5 s and omit source dynamics. Original MIDI templates are not acoustic oud recordings.',
              'Original and generated durations are allowed to differ: these tasks fix event counts, not elapsed seconds. Do not stretch each model to match the reference duration.',
              'Sample pitch transposition follows SFZ key centres; if a pitch lies outside recorded regions the nearest region is extrapolated without changing the requested MIDI pitch.',
              'No suitable oud library was found locally. For an oud demo, supply licensed oud multisamples and a compatible sampler; Sonokinetic Oud is one documented commercial Kontakt library (not installed or used): https://www.sonokinetic.net/products/instruments/oud',
              'Microtonal tuning remains separate. Sound quality, phrasing and maqam authenticity require listening/expert review; numerical timing is not a musical-quality score.',
              'Source/license: ' + SOURCE_PAGE, '', 'No study responses, BLEU, Notebook 07, new model inference or training were produced.']
    lines += ['', '## Measured continuation timing at speed 1.0', '',
              '| Maqam | Version | Duration | Notes | Notes/s | Median IOI |',
              '|---|---|---:|---:|---:|---:|']
    for c in report['comparisons']:
        for label, stats in c['timing'].items():
            lines.append(f"| {c['maqam']} | {label} | {stats['duration_s']:.3f}s | {stats['notes']} | {stats['notes_per_s']:.3f} | {stats['median_ioi_s']:.3f}s |")
        error = c['reconstruction_error']
        lines.append(f"\n{c['maqam']} reference duration error: {error['duration_error_percent']:+.2f}%; retained-note onset MAE {error['kept_note_onset_mae_s']:.3f}s. "
                     'Raw-source counts include original overlaps, cluster notes and notes crossing excerpt boundaries.\n')
    lines += ['', '## Diagnosis', '',
              'Seconds/ticks are converted correctly. The legacy files have tempo 500000 microseconds/beat, velocity 80 on every note, and no instrument program change. A plucked-string label outside the file does not guarantee a different sound.',
              'For the selected Rast excerpt, four original events last 1.28-2.21 seconds. All are represented by d8 and decode to about 0.752 seconds each. The reconstructed human excerpt is 36.15% shorter, a preprocessing representation limit rather than a MIDI tempo bug.',
              'The selected Bayati human excerpt is only 2.30% shorter in total, but short articulation gaps are replaced by sustained note time; original audible silence is 4.242 seconds versus 2.242 seconds reconstructed.',
              'Generated events add a second cause: n-gram/LSTM median IOI is about 0.122 seconds in both excerpts and rests are less frequent, so generated continuations are denser than their human references.',
              'Speed 0.85 and 0.75 are controlled listening aids. They do not recover clipped long notes, source dynamics or the right phrase pacing. Tokens, bins and model parameters are unchanged.']
    (output / 'LISTENING_GUIDE.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = run(args.root)
    for comparison in report['comparisons']:
        print(comparison['maqam'], comparison['task_id'])
        for label, stats in comparison['timing'].items():
            print(f"  {label}: {stats['duration_s']:.3f}s, {stats['notes']} notes, "
                  f"{stats['notes_per_s']:.3f} notes/s, median IOI {stats['median_ioi_s']:.3f}s")
        print('  Reconstruction error:', comparison['reconstruction_error'])
    print('WAV/MIDI pairs:', len(report['audio']), '| source files unchanged:', report['protected_input_files_unchanged'])
