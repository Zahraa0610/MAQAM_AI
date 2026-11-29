"""Blind A/B/C listening examples: original v3 vs teacher-forcing fine-tune vs scheduled-sampling fine-tune.

    python -m src.v3.finetune_listening                                   # 12-tone, default checkpoints
    python -m src.v3.finetune_listening --tuning both                     # also a provisional maqam-tuned set
    python -m src.v3.finetune_listening --share dist/MAQAM_AI_finetune_listening.zip   # + a blind shareable ZIP

* Validation excerpts only: the same 8 frozen tasks as rounds 1-2 (2 per maqam x dataset group), each continued
  for 32 AND 64 events (16 items). Never the test set.
* Identical conditions for the three systems: same human prompt (exact source timing), same length, T = 1.0,
  +/-12 register guard, tempo lock (the website's v3 settings), same instrument, same tuning, and the same random
  stream per item (numpy default_rng([42, excerpt, length])), so differences come from the weights.
* Instrument: the CC0 FreePats guitar when models/playback_diagnostics/sound_library is present, otherwise the
  project's synthetic plucked double-course string (src.microtonal.render.render_oudlike; NOT an oud recording).
  The instrument used is recorded in the private answer key and is the same for every file.
* Letters are shuffled per item; PRIVATE_answer_key.json must never be shared. --share writes a ZIP without the
  key or MIDI, with neutral names, fixed timestamps and metadata-free WAVs (the checks of src.v3.share_listening).
"""

import argparse
import csv
import io
import json
from pathlib import Path
import random
import zipfile

import numpy as np
import torch

from src import playback as R
from src.v3 import representation as V
from src.v3.evaluate import DATA, human_timeline
from src.v3.model import generate, load
from src.v3.train import load_package

SYSTEMS = {'original': 'models/v3/v3_stretch_moderate_s42/best.pt',
           'teacher_forcing': 'models/v3/v3_finetune_teacher_forcing/final.pt',
           'scheduled_sampling': 'models/v3/v3_finetune_scheduled_sampling/final.pt'}
OUTPUT = Path('models/v3/finetune_listening/package')
LENGTHS = (32, 64)
PAUSE_S = 1.0
CRITERIA = ('maqam_character', 'melodic_continuity', 'rhythmic_coherence', 'creativity_usefulness', 'overall_preference')
CRITERIA_HELP = {
    'maqam_character': 'Does it sound like the stated maqam, with its characteristic notes and colour?',
    'melodic_continuity': 'Does it follow on naturally from the beginning and hang together as a melody?',
    'rhythmic_coherence': 'Is the timing coherent and plausible for a taqsim?',
    'creativity_usefulness': 'Is it interesting, and would it be useful to a musician as an idea to continue?',
    'overall_preference': 'How much do you like this continuation overall?'}
GUITAR_SFZ = Path('models/playback_diagnostics/sound_library/SpanishClassicalGuitar-SFZ-20190618/SpanishClassicalGuitar-20190618.sfz')


def choose_tasks(tasks, by_id, per_cell=2):
    """Same rule as src.listening_package.choose_tasks (first tasks by id, 2 per maqam x dataset group)."""
    chosen, counts = [], {}
    for task in sorted(tasks, key=lambda t: t['task_id']):
        p = by_id[task['performance_id']]
        cell = (p['maqam'], p['dataset_group'])
        if counts.get(cell, 0) < per_cell:
            counts[cell] = counts.get(cell, 0) + 1
            chosen.append(task)
    return chosen


def absolute(timeline, maqam):
    tonic = V.TONIC_REFERENCE[maqam]
    return R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in timeline.notes), timeline.duration_s, timeline.silences)


def joined_notes(prompt, continuation):
    shift = prompt.duration_s + PAUSE_S
    notes = [dict(n) for n in prompt.notes] + [{**n, 'onset': n['onset'] + shift, 'offset': n['offset'] + shift}
                                               for n in continuation.notes]
    return sorted(notes, key=lambda n: n['onset'])


def render(notes, maqam, tuning, instrument):
    """Audio for prompt + pause + continuation. tuning '12tet' or 'maqam' (provisional offsets, context guard)."""
    from src.microtonal import maqam_tuning as T, render as MR
    if tuning == 'maqam':
        notes = T.annotate(notes, maqam, V.TONIC_REFERENCE[maqam])
    else:
        notes = [{**n, 'cents': 0.0} for n in notes]
    if instrument == 'guitar':
        return MR.render_guitar(notes, tuning == 'maqam', R.SampleBank(GUITAR_SFZ, release_s=0.15)), notes
    return MR.render_oudlike(notes, tuning == 'maqam'), notes


def build(systems=None, out_dir=OUTPUT, tunings=('12tet',), lengths=LENGTHS, max_excerpts=None):
    from src.microtonal import render as MR
    systems = systems or SYSTEMS
    out = Path(out_dir)
    if (out / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError(f'{out} already holds a listening package; choose a new --out')
    torch.set_num_threads(1)
    package = load_package(DATA)
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    models = {}
    for name, path in systems.items():
        model, meta = load(path, expected_vocabulary_sha256=package['vocabulary_sha256'])
        if meta.get('test_set_used') is not False:
            raise RuntimeError(f'{name} does not declare test_set_used = false')
        models[name] = model
    instrument = 'guitar' if GUITAR_SFZ.is_file() else 'synthetic_plucked_string'
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    by_id = {p['performance_id']: p for p in package['validation']}
    chosen = choose_tasks(tasks, by_id)[:max_excerpts]
    key, sheet, item = [], [], 0
    for length in lengths:
        for number, task in enumerate(chosen, 1):
            item += 1
            p = by_id[task['performance_id']]
            if p['split'] != 'validation':
                raise RuntimeError('listening excerpts must come from validation performances')
            a, maqam = p['arrays'], p['maqam']
            prompt = absolute(human_timeline(a, task['prompt_start'], task['cut'], 1.0), maqam)
            ids, tempo = V.encode(a, vocab, stats, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
            offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']],
                                              a['kind'][task['prompt_start']:task['cut']]) if k == 0]
            continuations = {}
            for name, model in models.items():
                g = generate(model, ids, tempo, maqam, vocab, length, np.random.default_rng([42, number, length]),
                             temperature=1.0, tempo_mode='lock', stats=stats, register=(min(offsets) - 12, max(offsets) + 12))
                notes, silences, total = V.decode(g['tokens'], stats, maqam)
                continuations[name] = (R.Timeline(tuple(notes), total, tuple(silences)), g['tokens'])
            names = sorted(continuations)
            random.Random(f'42:finetune-listening:{task["task_id"]}:{length}').shuffle(names)
            folder = out / 'stimuli' / f'item{item:02d}'
            for tuning in tunings:
                suffix = '' if tuning == '12tet' else '_maqam_tuning'
                audio, _ = render(list(prompt.notes), maqam, tuning, instrument)
                R.write_wav(folder / f'prompt{suffix}.wav', audio)
                for label, name in zip('ABC', names):
                    audio, notes = render(joined_notes(prompt, continuations[name][0]), maqam, tuning, instrument)
                    R.write_wav(folder / f'{label}{suffix}.wav', audio)
                    if tuning == 'maqam':
                        MR.write_microtonal_midi(notes, folder / f'{label}{suffix}.mid', marker_s=prompt.duration_s + PAUSE_S)
                    else:
                        R.render_timeline_midi(R.join_timelines(prompt, continuations[name][0], PAUSE_S), folder / f'{label}.mid',
                                               program=24, marker_s=prompt.duration_s + PAUSE_S)
            for label, name in zip('ABC', names):
                key.append({'item': item, 'label': label, 'system': name, 'task_id': task['task_id'], 'maqam': maqam,
                            'dataset_group': p['dataset_group'], 'events': length, 'tokens': continuations[name][1]})
                sheet.append({'rater': '', 'item': item, 'maqam': maqam, 'events': length, 'label': label,
                              **{c: '' for c in CRITERIA}, 'comments': ''})
    settings = {'temperature': 1.0, 'register_guard': 12, 'tempo_mode': 'lock', 'rng': 'default_rng([42, excerpt, length])',
                'instrument': instrument, 'tunings': list(tunings), 'pause_s': PAUSE_S, 'lengths': list(lengths)}
    (out / 'PRIVATE_answer_key.json').write_text(json.dumps(
        {'stimuli': key, 'systems': {n: str(p) for n, p in systems.items()}, 'settings': settings, 'criteria': list(CRITERIA),
         'primary': 'overall_preference', 'criteria_help': CRITERIA_HELP, 'test_set_used': False}, indent=1) + '\n',
        encoding='utf-8')
    with (out / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    (out / 'README.md').write_text(
        '# Fine-tuning listening examples (PRIVATE: contains the answer key)\n\n'
        'Original v3 vs teacher-forcing fine-tune vs scheduled-sampling fine-tune, validation excerpts only. '
        f'Instrument: {instrument}. Share only the ZIP written with --share.\n', encoding='utf-8')
    return {'items': item, 'stimuli': len(key), 'instrument': instrument, 'tunings': list(tunings)}


GUIDE = """MAQAM AI - LISTENING EXAMPLES (A / B / C)
=========================================

Each folder item_NN holds:
  prompt.wav         the beginning of a melody (an excerpt of a real performance)
  A.wav, B.wav, C.wav  the same beginning, a 1-second pause, then one continuation.
{tuned}
Items 1-{half} continue for about 32 notes/rests, items {half1}-{total} for about 64.
All three continuations in a folder were made under identical settings; the letters are
shuffled separately in every folder, so "A" means nothing from one folder to the next.
{instrument}

Please rate every continuation from 1 to 5 in rating_sheet.csv:
{criteria}
Comments are very welcome (where does it lose the maqam, wander, loop or jump?).
"""


def share(package, output):
    from src.v3 import share_listening as S
    package, output = Path(package), Path(output)
    key = json.loads((package / 'PRIVATE_answer_key.json').read_text(encoding='utf-8'))
    items = sorted({s['item'] for s in key['stimuli']})
    tuned = any(p.name.endswith('_maqam_tuning.wav') for p in (package / 'stimuli').rglob('*.wav'))
    guide = GUIDE.format(
        tuned='  *_maqam_tuning.wav  the same files with provisional maqam tuning (half-flats lowered).\n' if tuned else '',
        half=len(items) // 2, half1=len(items) // 2 + 1, total=len(items),
        instrument=('The instrument is a sampled classical guitar (not an oud).' if key['settings']['instrument'] == 'guitar'
                    else 'The instrument is a simple synthetic plucked string (not a real oud).'),
        criteria='\n'.join(f'  {c}: {h}' for c, h in key['criteria_help'].items()))
    sheet = (package / 'rating_sheet.csv').read_text(encoding='utf-8')
    for text in (guide, sheet):
        if S.FORBIDDEN.search(text) or any(name in text for name in key['systems']):
            raise RuntimeError('a shared text file names a system')
    entries = {}
    for item in items:
        for wav in sorted((package / 'stimuli' / f'item{item:02d}').glob('*.wav')):
            data = wav.read_bytes()
            if set(S.wav_chunks(data)) != {'fmt ', 'data'}:
                raise RuntimeError(f'{wav} carries metadata chunks')
            entries[f'MAQAM_AI_finetune_listening/item_{item:02d}/{wav.name}'] = data
    if len(entries) < 4 * len(items):
        raise RuntimeError('missing audio files')
    entries['MAQAM_AI_finetune_listening/rating_sheet.csv'] = ('﻿' + sheet).encode('utf-8')
    entries['MAQAM_AI_finetune_listening/README.txt'] = guide.encode('utf-8')
    output.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(entries):
            info = zipfile.ZipInfo(name, date_time=S.FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, entries[name])
    output.write_bytes(buffer.getvalue())
    return {'zip': str(output), 'files': len(entries)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default=str(OUTPUT))
    parser.add_argument('--systems', nargs='*', help='name=path pairs (default: original, teacher_forcing, scheduled_sampling)')
    parser.add_argument('--tuning', choices=('12tet', 'maqam', 'both'), default='12tet')
    parser.add_argument('--share', help='also write a blind shareable ZIP here (e.g. dist/MAQAM_AI_finetune_listening.zip)')
    args = parser.parse_args()
    tunings = ('12tet', 'maqam') if args.tuning == 'both' else (args.tuning,)
    chosen = dict(s.split('=', 1) for s in args.systems) if args.systems else None
    print(json.dumps(build(chosen, args.out, tunings), indent=1))
    if args.share:
        print(json.dumps(share(args.out, args.share), indent=1))
