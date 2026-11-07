"""Train-only duration calibration, validation checks, and opt-in listening files.

Run python -m src.duration_playback_diagnostics. No training of generative
models, new generation, preprocessing export, BLEU, or test evaluation occurs.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import zipfile

from src import playback as R
from src import playback_diagnostics as D
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.duration_decoder import fit_decoder, training_cross_validation, validation_metrics, DurationDecoder

OUTPUT = Path('models/playback_duration_v1')


def protected_hashes(root):
    root = Path(root)
    snapshot = D.protected_hashes(root)
    for p in (root / D.OUTPUT).rglob('*'):
        if p.is_file():
            snapshot[p.relative_to(root).as_posix()] = T.sha256(p.read_bytes())
    for name in ('src/playback_diagnostics.py', 'src/ngram.py'):
        snapshot[name] = T.sha256((root / name).read_bytes())
    return snapshot


def load_inputs(root):
    root = Path(root)
    # Existing verifier checks every export hash and both frozen manifests.
    selected, vocabulary = D.load_comparison_inputs(root)
    data = root / P.OUTPUT_DIR
    performances = [json.loads(line) for line in (data / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    baseline_metadata = json.loads((root / 'models/ngram_v1/metadata.json').read_text(encoding='utf-8'))
    authorized = {pid for ids in baseline_metadata['training_performances'].values() for pid in ids}
    training = [p for p in performances if p['split'] == 'train']
    validation = [p for p in performances if p['split'] == 'validation']
    if len(authorized) != 139 or {p['performance_id'] for p in training} != authorized or len(validation) != 20:
        raise RuntimeError('Frozen training/validation membership differs from model provenance')
    tasks = [t for t in json.loads((data / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
             if t['split'] == 'validation']
    if len(tasks) != 106:
        raise RuntimeError('Expected all 106 frozen validation tasks')
    by_id = {p['performance_id']: p for p in validation}
    for task in tasks:
        p = by_id[task['performance_id']]
        for length in (16, 32):
            tokens = p['tokens'][task['cut']:task[f'end_{length}']]
            if T.sha256(' '.join(tokens).encode()) != task[f'continuation_{length}_sha256']:
                raise RuntimeError('Frozen validation continuation differs')
    return selected, vocabulary, training, validation, tasks, authorized


def _window(report, method, maqam='all', length=32):
    return next(r for r in report['windows'] if r['decoder'] == method and r['maqam'] == maqam and r['length'] == length)


def run(root):
    root = Path(root).resolve()
    output = root / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    before = protected_hashes(root)
    (output / 'protected_inputs_before.json').write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')
    selected, vocabulary, training, validation, tasks, authorized = load_inputs(root)
    edges = vocabulary['duration_edges_s']
    vocab_sha = T.sha256((root / P.OUTPUT_DIR / 'vocabulary.json').read_bytes())
    cv = training_cross_validation(training, authorized, edges)
    profiles = {method: fit_decoder(training, authorized, edges, method, vocab_sha) for method in ('mean', 'median')}
    decoder = profiles[cv['selected_method']]
    decoder.save(output / 'decoder_profile.json')
    decoder = DurationDecoder.load(output / 'decoder_profile.json', vocab_sha)
    measured = validation_metrics(validation, tasks, edges, decoder)
    # The gate controls whether listening files are produced, not fitted values
    # or method selection. Parameters and method have already been frozen above.
    improved = all(_window(measured, 'proposed', maqam, length)['mae_s'] <
                   _window(measured, 'legacy', maqam, length)['mae_s']
                   for maqam in ('all', 'Rast', 'Bayati') for length in (16, 32))
    report = {'method_selection': cv, 'candidate_profiles': {m: asdict(d) for m, d in profiles.items()},
              'selected_method': decoder.method, 'training_performances': len(training),
              'validation_performances': len(validation), 'validation_tasks': len(tasks),
              'vocabulary_sha256': vocab_sha, 'validation': measured,
              'audio_gate_passed': improved, 'test_set_evaluated': False,
              'models_retrained': False, 'generated_tokens_changed': False, 'audio': [], 'benchmarks': [],
              'notes': ['Only training source durations fit the profile; training-only cross-validation selects mean vs median.',
                        'The mean candidate was explored on validation before the training-only selection check; the median was not selected using those validation results.',
                        'Window targets are frozen original pre-quantization event durations; exact raw MIDI remains the listening benchmark.',
                        'Timing scores on real-token reconstructions do not establish correctness or melodic quality for generated music.',
                        'Legacy defaults and all previous playback samples remain unchanged.']}
    if improved:
        bank = R.SampleBank(root / D.OUTPUT / D.SFZ, release_s=0.03)
        zip_path = root / P.ZIP_PATH
        if T.sha256(zip_path.read_bytes()) != T.ARCHIVE_SHA256:
            raise RuntimeError('Pinned source archive SHA-256 differs')
        with zipfile.ZipFile(zip_path) as archive:
            for task, p, record in selected:
                raw = archive.read(p['archive_path'])
                if T.sha256(raw) != p['sha256']:
                    raise RuntimeError('Source bytes differ from frozen provenance')
                midi = T.read_midi(raw)
                if T.structure(midi)['nonzero_pitchwheel_messages']:
                    raise RuntimeError('Bend-free benchmark required')
                notes = T.extract_notes(midi)
                prompt, _ = D._original_excerpt(p, notes, task['prompt_start'], task['cut'])
                source_continuation, _ = D._original_excerpt(p, notes, task['cut'], task['end_32'])
                old_name = f"{task['maqam'].lower()}_{task['task_id'].replace(':', '_')}_original_source_speed1.00"
                benchmark_name = task['maqam'].lower() + '_exact_human_benchmark'
                for suffix, folder in (('.wav', 'wav'), ('.mid', 'midi')):
                    original = root / D.OUTPUT / folder / (old_name + suffix)
                    copied = output / folder / (benchmark_name + suffix)
                    copied.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(original, copied)
                    if copied.read_bytes() != original.read_bytes():
                        raise RuntimeError('Human benchmark copy differs')
                ref_old = R.token_timeline(record['reference'], task['maqam'], edges)
                ref_new = R.token_timeline(record['reference'], task['maqam'], edges, duration_decoder=decoder)
                report['benchmarks'].append({'maqam': task['maqam'], 'task_id': task['task_id'],
                    'human_exact_s': source_continuation.duration_s,
                    'legacy_reconstruction_s': ref_old.duration_s, 'calibrated_reconstruction_s': ref_new.duration_s,
                    'wav': 'wav/' + benchmark_name + '.wav',
                    'source_wav': str((D.OUTPUT / 'wav' / (old_name + '.wav')).as_posix()),
                    'wav_sha256': T.sha256((output / 'wav' / (benchmark_name + '.wav')).read_bytes()),
                    'source_benchmark_is_unchanged': True})
                for model in ('ngram', 'lstm'):
                    for method in ('legacy', 'calibrated'):
                        continuation = R.token_timeline(record[model], task['maqam'], edges,
                                                        duration_decoder=decoder if method == 'calibrated' else None)
                        name = f"{task['maqam'].lower()}_{model}_{method}_decoder"
                        wav = output / 'wav' / (name + '.wav')
                        audio = R.render_pair_wav(prompt, continuation, bank, wav, speed=1.0, pause_s=1.0)
                        joined = R.join_timelines(prompt, continuation, pause_s=1.0)
                        R.render_timeline_midi(joined, output / 'midi' / (name + '.mid'), program=24,
                                               marker_s=prompt.duration_s + 1.0)
                        report['audio'].append({'maqam': task['maqam'], 'model': model, 'decoder': method,
                                                'task_id': task['task_id'], 'wav': wav.relative_to(output).as_posix(),
                                                'timing': R.timing_statistics(continuation), **audio})
    if before != protected_hashes(root):
        raise RuntimeError('A protected input or previous sample changed')
    report['protected_files_unchanged'] = len(before)
    (output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (output / 'protected_inputs_after.json').write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')
    guide = ['# Training-only duration calibration: controlled listening', '',
             'All audio is speed 1.0, CC0 sampled nylon-string guitar, ordinary MIDI tuning, active RMS -20 dBFS.',
             'No authentic oud library or microtonal tuning is supplied. Original samples are untouched.',
             'Every model comparison uses the same EXACT source-timed prompt. Only continuation decoding differs.',
             'Generation still used the original frozen token prompts; no model tokens were regenerated or changed.',
             'The prompt is followed by a 100 ms sampler tail and a fixed 1 s presentation pause.',
             'The exact human MIDI-timing benchmark is copied byte-for-byte from the previous WAV; it is not quantized.', '',
             f"Selected rule: {decoder.method}, fitted on 139 training performances only.",
             'Five-fold training-only choice used equal-performance 32-event window duration MAE. No validation/test seconds fit values.', '',
             '| Training-only CV | Duration MAE (s), equal performance |', '|---|---:|']
    for method, score in cv['scores_seconds'].items():
        guide.append(f'| {method} | {score:.6f} |')
    guide += ['', '## Validation reconstruction error (known human tokens)', '',
              '| Maqam | Horizon | Old window MAE | Calibrated window MAE |', '|---|---:|---:|---:|']
    for maqam in ('all', 'Rast', 'Bayati'):
        for length in (16, 32):
            old, new = _window(measured, 'legacy', maqam, length), _window(measured, 'proposed', maqam, length)
            guide.append(f"| {maqam} | {length} | {old['mae_s']:.6f}s | {new['mae_s']:.6f}s |")
    if improved:
        guide += ['', '## Listening: exact human benchmarks and unchanged model tokens', '',
                  '| Maqam | Model/benchmark | Decoder | Listen | Continuation duration |', '|---|---|---|---|---:|']
        for benchmark in report['benchmarks']:
            guide.append(f"| {benchmark['maqam']} | Exact human source | Original timing | [WAV]({benchmark['wav']}) | {benchmark['human_exact_s']:.3f}s |")
        for audio in report['audio']:
            guide.append(f"| {audio['maqam']} | {audio['model']} | {audio['decoder']} | [WAV]({audio['wav']}) | {audio['timing']['duration_s']:.3f}s |")
        guide += ['', '## Highlighted reconstructed references (diagnostic only)', '',
                  'These numbers do NOT replace the exact human audio benchmark.', '',
                  '| Maqam | Exact source | Old reconstruction | Calibrated reconstruction |', '|---|---:|---:|---:|']
        for b in report['benchmarks']:
            guide.append(f"| {b['maqam']} | {b['human_exact_s']:.6f}s | {b['legacy_reconstruction_s']:.6f}s | {b['calibrated_reconstruction_s']:.6f}s |")
    guide += ['', '## Limits', '',
              'Medians improve average validation reconstruction error; individual examples can worsen. The highlighted Bayati reference does worsen.',
              'The top bin merges genuinely different long durations; a single scalar cannot recover them. Short articulation gaps already absorbed into note events remain lost.',
              'A fitted median BREAK is a typical pause, not the source phrase pause. Rest medians may shorten some silences relative to geometric centres; not all old silences were underestimates.',
              'Training event frequencies are dominated by Rami. Maqam-conditioned values cannot infer tempo, articulation, local pulse or individual performer style.',
              'The bootstrap resamples the 20 validation performances, keeping their tasks together. It does not include uncertainty in training calibration or establish generalization to other datasets.',
              'Longer generated audio is not necessarily more accurate music: generated events have no unique correct duration. Melody, repetition, dynamics and missing microtones are unresolved.',
              'This is an opt-in playback experiment. Legacy defaults, frozen tasks/vocabulary/bins, previous samples and trained weights are unchanged. No BLEU, GUI, training or test evaluation was run.']
    (output / 'LISTENING_GUIDE.md').write_text('\n'.join(guide) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    report = run(args.root)
    print('Training-only selection:', report['selected_method'], report['method_selection']['scores_seconds'])
    for row in report['validation']['windows']:
        print(row['maqam'], row['length'], row['decoder'], 'duration MAE', round(row['mae_s'], 6),
              'onset MAE', round(row['note_onset_mae_s'], 6))
    print('Audio gate:', report['audio_gate_passed'], '| new model comparisons:', len(report['audio']))
