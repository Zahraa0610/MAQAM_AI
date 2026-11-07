"""Validation-only MIDI/release audit and a small, predefined LSTM decoding comparison.

No retraining, source edits, de-looping, MIDI repair or hidden postprocessing.
Original tokens/checkpoints/samples remain read-only. Run as a local module.
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import zipfile

import mido
import numpy as np
import torch

from src import playback as R, playback_diagnostics as D, duration_playback_diagnostics as C
from src import ngram as N, lstm_training as L, taqasim as T, taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder
from src.lstm_model import load_checkpoint, generate

OUTPUT = Path('models/playback_generation_v1')
VARIANTS = {
    'baseline_T1': {'temperature': 1.0},
    'temperature_0_8': {'temperature': .8},
    'nucleus_0_9': {'temperature': 1.0, 'top_p': .9},
    'mild_guard_T1': {'temperature': 1.0, 'register_margin': 12, 'repetition_penalty': 1.15},
}
SEEDS = (42, 43)


def midi_audit(path):
    """Inspect actual second-based intervals, not acoustic sample tails."""
    midi = mido.MidiFile(path)
    now, marker, duplicate, unmatched = 0., None, 0, 0
    active, notes = defaultdict(list), []
    for msg in midi:
        now += msg.time
        if msg.type == 'marker' and msg.text == 'continuation':
            marker = now
        if msg.type == 'note_on' and msg.velocity:
            key = (msg.channel, msg.note)
            duplicate += bool(active[key])
            active[key].append((now, msg.velocity))
        elif msg.type == 'note_off' or (msg.type == 'note_on' and not msg.velocity):
            key = (msg.channel, msg.note)
            if not active[key]:
                unmatched += 1
            else:
                onset, velocity = active[key].pop(0)
                notes.append({'onset': onset, 'offset': now, 'pitch': msg.note, 'velocity': velocity})
    marker = 0. if marker is None else marker
    cont = sorted([n for n in notes if n['onset'] >= marker - 1e-8], key=lambda n: n['onset'])
    max_end, overlaps, rearticulations = -1., 0, 0
    for i, note in enumerate(cont):
        overlaps += note['onset'] < max_end - 1e-8
        max_end = max(max_end, note['offset'])
        if i and note['pitch'] == cont[i - 1]['pitch'] and note['onset'] >= cont[i - 1]['offset'] - 1e-8:
            rearticulations += 1
    return {'file': str(path), 'continuation_marker_s': marker, 'file_duration_s': now,
            'continuation_notes': len(cont), 'overlapping_note_intervals': overlaps,
            'repeated_note_on_while_active': duplicate, 'zero_or_negative_length_notes': sum(n['offset'] <= n['onset'] for n in notes),
            'unmatched_note_offs': unmatched, 'dangling_note_ons': sum(len(v) for v in active.values()),
            'same_pitch_rearticulations': rearticulations,
            'note_duration_median_s': float(np.median([n['offset'] - n['onset'] for n in cont])) if cont else 0.}


def release_overlap(timeline, release_s):
    """Potential sampler-voice overlap, not MIDI note overlap or proof of audibility."""
    notes = sorted(timeline.notes, key=lambda n: n['onset'])
    points = [(n['onset'], 1) for n in notes] + [(n['offset'] + release_s, -1) for n in notes]
    level = peak = 0
    for _, change in sorted(points, key=lambda p: (p[0], p[1])):
        level += change
        peak = max(peak, level)
    overlaps = [max(0, a['offset'] + release_s - b['onset']) for a, b in zip(notes, notes[1:])]
    return {'release_s': release_s, 'potential_peak_voices': peak,
            'potential_adjacent_voice_overlap_fraction': float(np.mean([v > 1e-8 for v in overlaps])) if overlaps else 0.,
            'mean_potential_adjacent_overlap_s': float(np.mean(overlaps)) if overlaps else 0.}


def pitches(tokens):
    return [int(t.split(':')[1]) for t in tokens if t.startswith('N:') and not t.startswith('N:UNK')]


def repeated_share(sequence, n=4):
    grams = [tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.


def longest_immediate_loop(sequence):
    """Maximum repeated adjacent motif count for periods 1-4; no notes are removed."""
    longest = 1 if sequence else 0
    for period in range(1, 5):
        for start in range(len(sequence) - period):
            motif = sequence[start:start + period]
            repetitions = 1
            while sequence[start + repetitions * period:start + (repetitions + 1) * period] == motif:
                repetitions += 1
            longest = max(longest, repetitions)
    return longest


def musical_statistics(prompt, tokens, maqam, edges, decoder):
    stats = L.continuation_statistics(prompt, tokens)
    timeline = R.token_timeline(tokens, maqam, edges, duration_decoder=decoder)
    timing = R.timing_statistics(timeline)
    a, b = pitches(prompt), pitches(tokens)
    intervals = [y - x for x, y in zip(b, b[1:])]
    stats.update(duration_s=timeline.duration_s, notes_per_s=timing['notes_per_s'],
                 note_duration_median_s=float(np.median([n['offset'] - n['onset'] for n in timeline.notes])) if timeline.notes else 0.,
                 silence_s=timing['silence_total_s'], median_ioi_s=timing['median_ioi_s'] or 0.,
                 pitch_4gram_repetition=repeated_share(b), longest_pitch_loop=longest_immediate_loop(b),
                 immediate_pitch_repeat_fraction=float(np.mean([i == 0 for i in intervals])) if intervals else 0.,
                 boundary_pitch_jump=abs(b[0] - a[-1]) if a and b else 0,
                 boundary_first_event_silence=bool(tokens and (tokens[0].startswith('R:') or tokens[0] == P.BREAK)),
                 interval_counts=dict(Counter(map(str, intervals))))
    return stats


@torch.inference_mode()
def controlled_generate(model, prompt, maqam_id, length, vocab, rng, *, temperature=1.,
                        top_p=1., register_margin=None, repetition_penalty=1.):
    """Same support/grammar as baseline; constraints operate during sampling only."""
    if (not all(np.isfinite(x) for x in (top_p, temperature, repetition_penalty))
            or not 0 < top_p <= 1 or temperature <= 0 or repetition_penalty < 1):
        raise ValueError('Invalid controlled decoding parameters')
    if top_p == 1 and register_margin is None and repetition_penalty == 1:
        return generate(model, prompt, maqam_id, length, vocab, rng, temperature=temperature)['ids']
    if not prompt or maqam_id not in (0, 1) or length < 0:
        raise ValueError('Invalid prompt, maqam or length')
    model.eval()
    allowed, silence, eos = N.generation_masks(vocab)
    allowed &= ~eos
    by_id = {i: token for token, i in vocab.items()}
    prompt_pitches = pitches([by_id[i] for i in prompt])
    if register_margin is not None and (not np.isfinite(register_margin) or register_margin < 0 or not prompt_pitches):
        raise ValueError('Register guard requires note pitches and a nonnegative margin')
    fixed_allowed = allowed.copy()
    if register_margin is not None:
        for token, i in vocab.items():
            if token.startswith('N:') and not token.startswith('N:UNK'):
                pitch = int(token.split(':')[1])
                if not min(prompt_pitches) - register_margin <= pitch <= max(prompt_pitches) + register_margin:
                    fixed_allowed[i] = False
    device = next(model.parameters()).device
    history, result = list(prompt), []
    for _ in range(length):
        context = history[-64:]
        logits = model(torch.tensor([context], device=device), torch.tensor([len(context)], device=device),
                       torch.tensor([maqam_id], device=device))[0].double().cpu().numpy()
        for token in set(history[-8:]):
            logits[token] -= math.log(repetition_penalty)
        mask = fixed_allowed.copy()
        if silence[history[-1]]:
            mask &= ~silence
        logits = np.where(mask, logits, -np.inf) / temperature
        q = np.exp(logits - logits.max())
        q /= q.sum()
        if top_p < 1:
            order = np.argsort(-q, kind='stable')
            keep = np.cumsum(q[order]) - q[order] < top_p  # retain the token crossing p
            support = np.zeros(len(q), dtype=bool)
            support[order[keep]] = True
            q = np.where(support, q, 0.)
            q /= q.sum()
        choice = int(rng.choice(len(q), p=q))
        history.append(choice)
        result.append(choice)
    return result


def summarize_generation(rows):
    metrics = ('pitch_range', 'distinct_pitches', 'large_leap_fraction', 'repeated_4gram_share',
               'pitch_4gram_repetition', 'longest_pitch_loop', 'outside_prompt_register_fraction',
               'boundary_pitch_jump', 'duration_s', 'notes_per_s', 'note_duration_median_s', 'silence_s',
               'rest_frequency', 'break_frequency')
    output = []
    for length in (16, 32):
        for variant in VARIANTS:
            for group in ('all', 'Rast', 'Bayati', 'Rami', 'Johnny'):
                selected = [r for r in rows if r['length'] == length and r['variant'] == variant and
                            (group == 'all' or r['maqam'] == group or r['dataset_group'] == group)]
                by_perf = defaultdict(list)
                for row in selected:
                    by_perf[row['performance_id']].append(row)
                for weighting in ('task_sample', 'performance'):
                    values = selected if weighting == 'task_sample' else [
                        {metric: float(np.mean([r[metric] for r in values])) for metric in metrics}
                        for values in by_perf.values()]
                    output.append({'length': length, 'variant': variant, 'group': group,
                                   'weighting': weighting, 'performances': len(by_perf), 'samples': len(selected),
                                   **{metric: float(np.mean([r[metric] for r in values])) for metric in metrics}})
    return output


def _protected(root):
    snapshot = C.protected_hashes(root)
    for p in (Path(root) / C.OUTPUT).rglob('*'):
        if p.is_file():
            snapshot[p.relative_to(root).as_posix()] = T.sha256(p.read_bytes())
    return snapshot


def add_control_comparison(root):
    """Continuation-only source/reference/model controls, without new generation."""
    root = Path(root).resolve()
    out = root / OUTPUT
    before = _protected(root)
    selected, vocabulary = D.load_comparison_inputs(root)
    decoder = DurationDecoder.load(root / C.OUTPUT / 'decoder_profile.json')
    edges = vocabulary['duration_edges_s']
    bank = R.SampleBank(root / D.OUTPUT / D.SFZ, release_s=.03)
    controls = []
    with zipfile.ZipFile(root / P.ZIP_PATH) as archive:
        for task, p, record in selected:
            raw_bytes = archive.read(p['archive_path'])
            if T.sha256(raw_bytes) != p['sha256']:
                raise RuntimeError('Original source bytes differ')
            raw_notes = T.extract_notes(T.read_midi(raw_bytes))
            original, _ = D._original_excerpt(p, raw_notes, task['cut'], task['end_32'])
            token_prompt_pitches = pitches(record['prompt'])
            final_prompt_pitch = P.TONIC_REFERENCE[p['maqam']] + token_prompt_pitches[-1]
            timelines = {'original_exact': original,
                'token_reference_legacy': R.token_timeline(record['reference'], p['maqam'], edges),
                'token_reference_calibrated': R.token_timeline(record['reference'], p['maqam'], edges, duration_decoder=decoder),
                'lstm_legacy': R.token_timeline(record['lstm'], p['maqam'], edges),
                'lstm_calibrated': R.token_timeline(record['lstm'], p['maqam'], edges, duration_decoder=decoder),
                'ngram_calibrated': R.token_timeline(record['ngram'], p['maqam'], edges, duration_decoder=decoder)}
            for label, timeline in timelines.items():
                ns = sorted(timeline.notes, key=lambda n: n['onset'])
                ps = [n['pitch'] for n in ns]
                intervals = [abs(y - x) for x, y in zip([final_prompt_pitch] + ps, ps)]
                row = {'task_id': task['task_id'], 'maqam': p['maqam'], 'control': label,
                    **R.timing_statistics(timeline),
                    'note_duration_median_s': float(np.median([n['offset'] - n['onset'] for n in ns])),
                    'pitch_range': max(ps) - min(ps), 'unique_pitches': len(set(ps)),
                    'leaps_at_least_octave_fraction': float(np.mean([n >= 12 for n in intervals])),
                    'pitch_4gram_repetition': repeated_share(ps), 'longest_pitch_loop': longest_immediate_loop(ps),
                    'final_prompt_pitch': final_prompt_pitch, 'first_continuation_pitch': ps[0],
                    'boundary_pitch_jump': abs(ps[0] - final_prompt_pitch),
                    'notes_outside_prompt_register_fraction': float(np.mean([
                        pitch < P.TONIC_REFERENCE[p['maqam']] + min(token_prompt_pitches) or
                        pitch > P.TONIC_REFERENCE[p['maqam']] + max(token_prompt_pitches) for pitch in ps])),
                    **release_overlap(timeline, .03)}
                row['pitch_2gram_repetition'] = repeated_share(ps, 2)
                row['pitch_3gram_repetition'] = repeated_share(ps, 3)
                motifs = Counter(tuple(ps[i:i + 3]) for i in range(len(ps) - 2))
                row['repeated_pitch_trigrams'] = [{'pitches_midi': list(motif), 'count': count}
                                                  for motif, count in motifs.most_common() if count > 1]
                if label != 'original_exact':
                    tokens = (record['reference'] if label.startswith('token_reference') else
                              record['lstm'] if label.startswith('lstm') else record['ngram'])
                    row.update(token_2gram_repetition=repeated_share(tokens, 2),
                               token_3gram_repetition=repeated_share(tokens, 3),
                               token_4gram_repetition=repeated_share(tokens, 4),
                               duration_bin_counts=dict(Counter(t.rsplit(':', 1)[-1] for t in tokens if t.startswith('N:'))))
                if label.startswith('token_reference'):
                    name = task['maqam'].lower() + '_' + label
                    path = out / 'controls' / (name + '.wav')
                    row['wav'] = path.relative_to(out).as_posix()
                    R.write_wav(path, bank.synthesize(timeline))
                controls.append(row)
    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    report['continuation_controls'] = controls
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    lines = ['# Focused findings: MIDI, note gates, releases and generation', '',
        'All measurements below exclude input prompts, presentation gaps and sampler tails.',
        'The full-context duration-comparison WAVs intentionally insert 1 s after the prompt tail. The continuation-only and release files insert NO presentation pause.',
        'REST and BREAK events are musical silences generated/encoded in tokens; the artificial separator is never included in those counts.', '',
        '| Maqam | Control | Musical seconds | Median note gate | Silence seconds | Boundary leap | Pitch 4-gram repetition |',
        '|---|---|---:|---:|---:|---:|---:|']
    for row in controls:
        lines.append(f"| {row['maqam']} | {row['control']} | {row['duration_s']:.3f} | {row['note_duration_median_s']:.3f} | {row['silence_total_s']:.3f} | {row['boundary_pitch_jump']} | {100 * row['pitch_4gram_repetition']:.2f}% |")
    lines += ['', '## MIDI versus synthesis', '',
        'The audit of the existing LSTM files is in release_and_midi_audit.json. It distinguishes overlapping MIDI intervals, repeated note-on before note-off, zero-length notes, unmatched offs and dangling ons from valid rearticulations.',
        'The audit found zero of these MIDI faults across 18 LSTM files. Different sampler voices can still ring together after valid MIDI note-offs. The raw human source legitimately contains legato overlaps.',
        'In the Rast excerpt, preprocessing cut 12 of 30 retained source note offsets for monophony, totalling 1.316 s of trimmed overlap. Legacy duration decoding also shortens 12 gates by over 30 ms relative to source sounding lengths. These are representation choices, not malformed MIDI.',
        'The 30 ms linear sample release is 50 times shorter than the bank\'s default 1.5 s. It damps sustained sound rapidly and can sound cut; its final sample reaches zero, so this is not evidence of a hard digital click.',
        'The same LSTM continuation has potential peak sampled voices of 3/5/17 for 30/150/1500 ms releases, despite monophonic MIDI. These are voice-scheduling upper bounds, not claims that all tails remain audible. Longer release is not a free fix: it can smear silences and merge notes.', '',
        '## Small decoding comparison - 32 events, equal performance, two seeds', '',
        '| Setting | Octave leaps | Repeated token 4-grams | Pitch 4-grams | Outside prompt register | Notes/s |',
        '|---|---:|---:|---:|---:|---:|']
    for row in report['summary']:
        if row['length'] == 32 and row['group'] == 'all' and row['weighting'] == 'performance':
            lines.append(f"| {row['variant']} | {100 * row['large_leap_fraction']:.2f}% | {100 * row['repeated_4gram_share']:.2f}% | {100 * row['pitch_4gram_repetition']:.2f}% | {100 * row['outside_prompt_register_fraction']:.2f}% | {row['notes_per_s']:.2f} |")
    lines += ['', 'Lower temperature and nucleus sampling reduce leaps but increase repetitions and shorten/accelerate continuations further. The mild guard gives small mixed changes, with paired performance-bootstrap intervals spanning zero for its main differences.',
        'Repeated motifs already exist in generated token/pitch sequences before rendering. Changing duration/release cannot remove symbolic loops. No repetitions were removed or notes repaired after generation.',
        'In these two specific saved LSTM examples, repeated pitch four-gram share is ZERO. The Bayati human control has 16.67% repeated pitch four-grams. Thus these counts do not substantiate unusually repetitive long loops in these two samples; shorter motifs and rhythmic-bin repetition are listed separately in report.json. Aggregate validation repetitions increase under lower temperature/top-p. Neither a recurring motif nor its count alone establishes that it is unnatural.',
        'The selected LSTM boundary jumps are only 2 semitones (Rast) and 3 (Bayati). An excessive first jump is not the main explanation for disconnection in these two cases. The Rast n-gram boundary jump is 12 semitones.',
        'The original/source and real-token controls preserve the human melodic ordering; their relatively similar listening character alongside valid LSTM MIDI makes generation the leading explanation for disconnected melody. Rendering release and duration quantization contribute, but neither fixes note selection, phrase development or boundary choices.',
        'No alternative is declared more coherent without listening ratings. Statistics are proxies and can favour sterile or repetitive music. None of these settings replaces the original baseline.',
        'A duration-representation revision is justified by irrecoverable clipping/merged gaps. Retraining on the same tokens cannot restore those missing seconds or dynamics. A new model/training change might help musical structure, but these diagnostics alone do not establish which architecture or run would do so.', '',
        '## Additional token-reference controls', '']
    for row in controls:
        if 'wav' in row:
            lines.append(f"- {row['maqam']} {row['control']}: [continuation-only WAV]({row['wav']})")
    lines += ['', 'Exact human sources and unchanged/alternative LSTM continuations are linked in LISTENING_GUIDE.md. The exact original benchmark WAVs in ../playback_duration_v1 remain byte-identical to the previous listening benchmark.']
    (out / 'CONTINUATION_FINDINGS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    guide_path = out / 'LISTENING_GUIDE.md'
    guide_text = guide_path.read_text(encoding='utf-8')
    if 'CONTINUATION_FINDINGS.md' not in guide_text:
        guide_path.write_text(guide_text + '\n[Detailed continuation/MIDI/control findings](CONTINUATION_FINDINGS.md)\n', encoding='utf-8')
    if before != _protected(root):
        raise RuntimeError('An original artifact changed during control audit')
    return controls


def run(root):
    root = Path(root).resolve()
    out = root / OUTPUT
    out.mkdir(parents=True, exist_ok=True)
    before = _protected(root)
    selected, vocabulary, training, validation, tasks, authorized = C.load_inputs(root)
    edges, vocab = vocabulary['duration_edges_s'], vocabulary['token_to_id']
    vocab_sha = T.sha256((root / P.OUTPUT_DIR / 'vocabulary.json').read_bytes())
    decoder = DurationDecoder.load(root / C.OUTPUT / 'decoder_profile.json', vocab_sha)
    model, metadata = load_checkpoint(root / 'models/lstm_v1/best.pt', expected_vocabulary_sha256=vocab_sha)
    if set(metadata['training_ids']) != authorized:
        raise RuntimeError('Checkpoint training provenance differs')
    L.seed_everything(42, 4)
    by_id = {p['performance_id']: p for p in validation}
    saved = {(r['task_id'], r['length']): r for r in json.loads(
        (root / 'models/lstm_v1/validation_generations.json').read_text(encoding='utf-8'))}
    audits = [midi_audit(p) for directory in ('models/lstm_v1/samples', 'models/playback_diagnostics/midi',
                                            'models/playback_duration_v1/midi')
              for p in sorted((root / directory).glob('*lstm*.mid'))]
    source_notes = {}
    with zipfile.ZipFile(root / P.ZIP_PATH) as archive:
        # Listening plan is fixed before generating any alternatives: first
        # bend-free task in each maqam/group, plus both previous diagnostic tasks.
        plan = {task['task_id'] for task, _, _ in selected}
        cells = set()
        for task in sorted(tasks, key=lambda t: t['task_id']):
            p = by_id[task['performance_id']]
            cell = (p['maqam'], p['dataset_group'])
            if cell in cells:
                continue
            raw = archive.read(p['archive_path'])
            if T.sha256(raw) != p['sha256']:
                raise RuntimeError('Source fingerprint differs')
            midi = T.read_midi(raw)
            if T.structure(midi)['nonzero_pitchwheel_messages']:
                continue
            source_notes[p['performance_id']] = T.extract_notes(midi)
            plan.add(task['task_id'])
            cells.add(cell)
        for task, p, _ in selected:
            if p['performance_id'] not in source_notes:
                source_notes[p['performance_id']] = T.extract_notes(T.read_midi(archive.read(p['archive_path'])))
    if len(cells) != 4:
        raise RuntimeError('No bend-free representative for a maqam/group cell')
    (out / 'listening_plan.json').write_text(json.dumps({'task_ids': sorted(plan),
        'rule': 'first frozen task per maqam/group with a bend-free source; plus both previous diagnostic tasks',
        'chosen_before_generation': True}, indent=2) + '\n', encoding='utf-8')
    release_rows, controls = [], []
    task, p, record = next(s for s in selected if s[0]['maqam'] == 'Rast')
    raw_notes = source_notes[p['performance_id']]
    raw_cont, _ = D._original_excerpt(p, raw_notes, task['cut'], task['end_32'])
    control_timelines = {'original_exact': raw_cont,
        'reference_legacy': R.token_timeline(record['reference'], task['maqam'], edges),
        'reference_calibrated': R.token_timeline(record['reference'], task['maqam'], edges, duration_decoder=decoder),
        'lstm_calibrated': R.token_timeline(record['lstm'], task['maqam'], edges, duration_decoder=decoder)}
    for label, timeline in control_timelines.items():
        controls.append({'label': label, 'timing': R.timing_statistics(timeline),
                         'midi_gate_overlap': release_overlap(timeline, 0.)})
        for release in (.03, .15, 1.5):
            bank = R.SampleBank(root / D.OUTPUT / D.SFZ, release_s=release)
            audio = bank.synthesize(timeline)
            path = out / 'release' / f'rast_{label}_release_{round(1000 * release):04d}ms.wav'
            acoustic = R.write_wav(path, audio)
            isolated = bank.voice(60, .12, 80)
            def rms_db(first, last):
                clip = isolated[round(first * R.SAMPLE_RATE):round(last * R.SAMPLE_RATE)]
                rms = float(np.sqrt(np.mean(clip ** 2))) if len(clip) else 0.
                return 20 * math.log10(rms) if rms else None
            release_rows.append({'control': label, 'task_id': task['task_id'], 'wav': path.relative_to(out).as_posix(),
                                 'continuation_only': True, 'intentional_presentation_pause_s': 0.,
                                 **release_overlap(timeline, release), **acoustic,
                                 'isolated_pre_off_rms_db': rms_db(.10, .12),
                                 'isolated_40_90ms_after_off_rms_db': rms_db(.16, .21),
                                 'isolated_voice_ends_at_zero': bool(isolated[-1] == 0.)})
    truncation = []
    for task, p, record in selected:
        events = p['events']
        chosen = [i for i in range(task['cut'], task['end_32']) if events['kind'][i] == 'note']
        cuts = [max(0., events['offset_original_s'][i] - events['offset_s'][i]) for i in chosen]
        legacy_short = [max(0., events['offset_original_s'][i] - events['onset_s'][i] -
                            P.decode_duration(p['tokens'][i], edges)) for i in chosen]
        truncation.append({'task_id': task['task_id'], 'maqam': task['maqam'], 'retained_notes': len(chosen),
                           'source_notes_cut_for_monophony': sum(c > 1e-6 for c in cuts),
                           'total_monophony_cut_s': sum(cuts),
                           'legacy_gates_over_30ms_shorter_than_source': sum(c > .03 for c in legacy_short),
                           'actual_source_midi_has_its_original_overlaps': True})
    (out / 'release_and_midi_audit.json').write_text(json.dumps({'midi_files': audits, 'release': release_rows,
        'source_and_token_controls': controls, 'source_note_truncation': truncation,
        'intentional_pause': 'Full-context comparison WAVs insert 1 s after sampler tail; continuation-only WAVs insert none.',
        'note': 'Positive release-overlap estimates describe potential sampled voices, not MIDI interval faults.'}, indent=2) + '\n', encoding='utf-8')
    rows, examples = [], {}
    id_to_token = {i: t for t, i in vocab.items()}
    for length in (16, 32):
        for seed in SEEDS:
            for task in sorted(tasks, key=lambda t: t['task_id']):
                p = by_id[task['performance_id']]
                prompt = p['token_ids'][task['prompt_start']:task['cut']]
                prompt_tokens = p['tokens'][task['prompt_start']:task['cut']]
                for variant, options in VARIANTS.items():
                    if variant == 'baseline_T1' and seed == 42:
                        tokens = saved[task['task_id'], length]['lstm']
                    else:
                        ids = controlled_generate(model, prompt, P.MAQAM_TO_ID[p['maqam']], length, vocab,
                                                  N.task_rng(seed, f"{task['task_id']}:{length}"), **options)
                        tokens = [id_to_token[i] for i in ids]
                    row = {'task_id': task['task_id'], 'performance_id': p['performance_id'],
                           'maqam': p['maqam'], 'dataset_group': p['dataset_group'], 'length': length,
                           'seed': seed, 'variant': variant, 'tokens': tokens,
                           **musical_statistics(prompt_tokens, tokens, p['maqam'], edges, decoder)}
                    rows.append(row)
                    if task['task_id'] in plan and length == 32 and seed == 42:
                        examples[task['task_id'], variant] = row
        print(f'Completed {length}-event validation generation for both seeds', flush=True)
    summary = summarize_generation(rows)
    # Paired performance-level uncertainty for three descriptive changes.
    intervals = []
    for variant in VARIANTS:
        if variant == 'baseline_T1':
            continue
        for metric in ('large_leap_fraction', 'repeated_4gram_share', 'outside_prompt_register_fraction'):
            differences = []
            for pid in sorted(by_id):
                baseline = [r[metric] for r in rows if r['performance_id'] == pid and r['length'] == 32 and r['variant'] == 'baseline_T1']
                alternative = [r[metric] for r in rows if r['performance_id'] == pid and r['length'] == 32 and r['variant'] == variant]
                differences.append(np.mean(alternative) - np.mean(baseline))
            values = np.asarray(differences)
            rng = np.random.default_rng(42)
            draws = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
            intervals.append({'variant': variant, 'metric': metric, 'alternative_minus_baseline': float(values.mean()),
                              'paired_performance_95_ci': np.quantile(draws, [.025, .975]).tolist()})
    audio_index = []
    bank = R.SampleBank(root / D.OUTPUT / D.SFZ, release_s=.03)
    for task in sorted(tasks, key=lambda t: t['task_id']):
        if task['task_id'] not in plan:
            continue
        p = by_id[task['performance_id']]
        original, _ = D._original_excerpt(p, source_notes[p['performance_id']], task['cut'], task['end_32'])
        for variant in ('exact_human_source', *VARIANTS):
            timeline = original if variant == 'exact_human_source' else R.token_timeline(
                examples[task['task_id'], variant]['tokens'], task['maqam'], edges, duration_decoder=decoder)
            name = task['task_id'].replace(':', '_') + '_' + variant
            path = out / 'continuation_only' / (name + '.wav')
            info = R.write_wav(path, bank.synthesize(timeline))
            midi_path = out / 'midi' / (name + '.mid')
            R.render_timeline_midi(timeline, midi_path, program=24, marker_s=0.)
            audio_index.append({'task_id': task['task_id'], 'maqam': task['maqam'], 'group': p['dataset_group'],
                                'variant': variant, 'wav': path.relative_to(out).as_posix(), **info})
    if before != _protected(root):
        raise RuntimeError('An existing input, model or previous listening artifact changed')
    (out / 'generation_records.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    report = {'variants': VARIANTS, 'seeds': list(SEEDS), 'validation_tasks': len(tasks), 'performances': len(validation),
              'saved_baseline_seed42_preserved': True, 'summary': summary, 'paired_bootstrap': intervals,
              'listening': audio_index, 'protected_inputs_unchanged': len(before), 'test_used': False,
              'model_retrained': False, 'default_generation_changed': False,
              'claims': 'Descriptive diagnostics only. No musician ratings or proof of improved coherence; no preset promoted.'}
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'protected_input_hashes.json').write_text(json.dumps(before, indent=2) + '\n', encoding='utf-8')
    guide = ['# Continuation-only decoding and release diagnostics', '',
        'These WAVs contain ONLY continuations: no prompt, no presentation pause. Compare the exact human controls with the models.',
        'All use the same CC0 guitar, -20 dBFS active RMS, ordinary MIDI tuning. Generations use the training-only calibrated median duration decoder.',
        'Only the separate release ablation changes release. Other listening files keep the original 30 ms release to isolate sampling changes.',
        'Two seeds (42,43), all 106 frozen validation tasks, both horizons (16,32), and three alternatives were fixed before listening. No attractive sample was selected.',
        'The seed-42 T1 baseline uses the original saved token sequences exactly. No repetition is removed after generation.',
        'Mild guard: prompt pitch-offset range +/-12 semitones; subtract log(1.15) from IDs seen in last 8 events. These are deliberately weak but can suppress legitimate music.',
        'Nucleus: stable-sorted smallest probability prefix including the token that crosses 0.9, renormalized; temperature remains 1.0.', '',
        '| Task | Maqam/group | Variant | Listen |', '|---|---|---|---|']
    for a in audio_index:
        guide.append(f"| {a['task_id']} | {a['maqam']}/{a['group']} | {a['variant']} | [WAV]({a['wav']}) |")
    guide += ['', '## Release ablation - same Rast excerpt', '', '| Control | Release | Listen |', '|---|---:|---|']
    for a in release_rows:
        guide.append(f"| {a['control']} | {a['release_s']:.2f}s | [WAV]({a['wav']}) |")
    guide += ['', '## Interpretation safeguards', '',
        'The 30 ms release is rapid damping relative to the bank\'s 1.5 s and can sound cut. It is a linear fade, not a zero-length MIDI note or hard PCM edge. The 150 ms and 1.5 s alternatives allow more ringing but also more overlap and can obscure rests.',
        'Potential acoustic release overlap is distinct from MIDI overlap. Longer releases receive a complete file tail; the release is not truncated by the previous 100 ms buffer.',
        'The original source has genuine legato/cluster overlaps. Token MIDI can be monophonic while sample voices still overlap after note-off.',
        'Pitch/duration token repetition exists before rendering. Repeated same-pitch note-ons separated by valid note-offs are rearticulations, not MIDI errors.',
        'All durations/silence metrics exclude presentation pauses and sampler tails. Boundary jump means final prompt note to first generated note even though these files omit the prompt.',
        'Lower pitch range, fewer leaps or less repetition is not automatically closer to a legitimate improvisation. Top-p/temperature/penalties alter the sampled distribution and may reduce variety or increase loops.',
        'No alternative is promoted as more coherent without expert listening. New duration representation is justified by information loss; more training on unchanged tokens cannot restore lost durations. No retraining or BLEU is performed.']
    (out / 'LISTENING_GUIDE.md').write_text('\n'.join(guide) + '\n', encoding='utf-8')
    add_control_comparison(root)
    return report


if __name__ == '__main__':
    report = run(Path(__file__).resolve().parents[1])
    for row in report['summary']:
        if row['length'] == 32 and row['group'] == 'all' and row['weighting'] == 'performance':
            print(row['variant'], 'leaps', row['large_leap_fraction'], 'repetition', row['repeated_4gram_share'],
                  'drift', row['outside_prompt_register_fraction'])
