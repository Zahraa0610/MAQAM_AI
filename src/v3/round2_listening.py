"""Blind listening package for round 2 (validation excerpts only): human, LSTM v1, v3_main and new v3 runs.

    python -m src.v3.round2_listening --runs v3_main v3_modulation_s42 v3_stretch_moderate_s43
    python -m src.v3.share_listening --package models/v3/listening_round2/package \
        --output dist/MAQAM_AI_listening_test_round2.zip --manifest models/v3/listening_round2/share_manifest.json

* Same 8 frozen validation excerpts as the round-1 test (src.listening_package.choose_tasks), so
  results can be read next to round 1. Never the test set.
* Same generation settings as round 1, so v1 and v3_main stimuli are reproduced exactly:
  v1 = website default (T=1, +/-12 guard, pace matching, seed stream task_rng(42, ...));
  every v3 run = T=1, +/-12 guard, tempo lock, numpy default_rng([42, excerpt]). All v3 runs
  share the same random stream per excerpt (common random numbers), so differences between
  them come from the weights, not from luck of the draw.
* Raters score the five round-2 criteria (CRITERIA below); the primary outcome is overall_preference.
* At most 5 versions per excerpt (A-E): human + v1 + up to 3 v3 runs.
Writes <out>/PRIVATE_answer_key.json (never share), rating_sheet.csv, stimuli/taskNN/*.wav|*.mid.
"""

import argparse
import csv
import json
from pathlib import Path
import random

import numpy as np
import torch

from src import playback as R
from src.v3 import representation as V
from src.v3.evaluate import DATA, LENGTH, human_timeline
from src.v3.model import generate, load
from src.v3.train import load_package

OUTPUT = Path('models/v3/listening_round2/package')
CRITERIA = ('maqam_character', 'melodic_continuity', 'rhythmic_coherence', 'creativity_usefulness', 'overall_preference')
PRIMARY = 'overall_preference'
CRITERIA_HELP = {
    'maqam_character': 'Does it sound like the stated maqam, with its characteristic notes and colour?',
    'melodic_continuity': 'Does it follow on naturally from the beginning and hang together as a melody?',
    'rhythmic_coherence': 'Is the timing coherent and plausible for a taqsim?',
    'creativity_usefulness': 'Is it interesting, and would it be useful to a musician as an idea to continue?',
    'overall_preference': 'How much do you like this continuation overall?'}


def build(runs, out_dir=OUTPUT, include_v1=True):
    from src import generation as G, ngram as N, rhythm as H, playback_diagnostics as D
    from src.duration_decoder import DurationDecoder
    from src.listening_package import choose_tasks
    from src.lstm_model import load_checkpoint
    import src.taqasim as T
    if not 1 <= len(runs) <= (3 if include_v1 else 4) or len(set(runs)) != len(runs):
        raise ValueError('choose 1-3 distinct v3 runs (4 without v1); at most 5 versions per excerpt')
    out = Path(out_dir)
    if (out / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError(f'{out} already holds a listening package; choose a new --out')
    torch.set_num_threads(1)
    package = load_package(DATA)
    vocab3, stats3 = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    models = {}
    for run in runs:
        model, meta = load(Path('models/v3') / run / 'best.pt', expected_vocabulary_sha256=package['vocabulary_sha256'])
        if meta.get('test_set_used'):
            raise RuntimeError(f'{run} reports test-set use')
        models[run] = model
    v1_vocab = json.loads(Path('data/processed/taqasim_v1/vocabulary.json').read_text(encoding='utf-8'))
    vocab_sha = T.sha256(Path('data/processed/taqasim_v1/vocabulary.json').read_bytes())
    decoder = DurationDecoder.load('models/playback_duration_v1/decoder_profile.json', vocab_sha)
    v1_perf = {json.loads(l)['performance_id']: json.loads(l) for l in
               Path('data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines()}
    lstm_v1 = load_checkpoint('models/lstm_v1/best.pt', expected_vocabulary_sha256=vocab_sha)[0] if include_v1 else None
    id_to_token = {i: t for t, i in v1_vocab['token_to_id'].items()}
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    by_id = {p['performance_id']: p for p in package['validation']}
    chosen = choose_tasks(tasks, {pid: {'maqam': p['maqam'], 'dataset_group': p['dataset_group']} for pid, p in by_id.items()})
    bank = R.SampleBank(Path(D.OUTPUT) / D.SFZ, release_s=0.15)
    key, sheet = [], []
    for number, task in enumerate(chosen, 1):
        p = by_id[task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        if p['split'] != 'validation':
            raise RuntimeError('listening excerpts must come from validation performances')
        tonic = V.TONIC_REFERENCE[maqam]
        prompt = human_timeline(a, task['prompt_start'], task['cut'], 1.0)
        prompt = R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in prompt.notes), prompt.duration_s, prompt.silences)
        human = human_timeline(a, task['cut'], task['cut'] + LENGTH, 1.0)
        systems = {'human_reference': R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in human.notes),
                                                 human.duration_s, human.silences)}
        if include_v1:
            prompt_ids = v1_perf[p['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
            g = G.generate(G.LSTMScorer(lstm_v1, maqam), prompt_ids, LENGTH, v1_vocab['token_to_id'],
                           N.task_rng(42, f"{task['task_id']}:{LENGTH}"), G.DecodingConfig(register_margin=12))
            systems['lstm_v1'], _ = H.match([n['onset'] for n in prompt.notes], [id_to_token[i] for i in g['ids']], maqam,
                                            v1_vocab['duration_edges_s'], decoder)
        ids, tempo = V.encode(a, vocab3, stats3, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
        offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']], a['kind'][task['prompt_start']:task['cut']]) if k == 0]
        for run, model in models.items():
            g3 = generate(model, ids, tempo, maqam, vocab3, LENGTH, np.random.default_rng([42, number]), tempo_mode='lock',
                          stats=stats3, register=(min(offsets) - 12, max(offsets) + 12))
            notes, silences, total = V.decode(g3['tokens'], stats3, maqam)
            systems[run] = R.Timeline(tuple(notes), total, tuple(silences))
        names = sorted(systems)
        random.Random(f'42:listening-round2:{task["task_id"]}').shuffle(names)
        folder = out / 'stimuli' / f'task{number:02d}'
        R.write_wav(folder / 'prompt_only.wav', bank.synthesize(prompt))
        for label, name in zip('ABCDE', names):
            R.render_pair_wav(prompt, systems[name], bank, folder / f'{label}.wav')
            R.render_timeline_midi(R.join_timelines(prompt, systems[name], 1.0), folder / f'{label}.mid', program=24,
                                   marker_s=prompt.duration_s + 1.0)
            key.append({'task': number, 'label': label, 'system': name, 'task_id': task['task_id'], 'maqam': maqam})
            sheet.append({'rater': '', 'task': number, 'maqam': maqam, 'label': label, **{c: '' for c in CRITERIA},
                          'comments': ''})
    description = {'human_reference': 'exact source seconds (monophonic)',
                   **({'lstm_v1': 'website default (T1, guard 12, pace matched)'} if include_v1 else {}),
                   **{run: 'T1, guard 12, tempo lock, v3 decoder, rng [42, excerpt]' for run in runs}}
    (out / 'PRIVATE_answer_key.json').write_text(json.dumps(
        {'round': 2, 'stimuli': key, 'criteria': list(CRITERIA), 'primary': PRIMARY, 'criteria_help': CRITERIA_HELP,
         'systems': description, 'test_set_used': False}, indent=1) + '\n', encoding='utf-8')
    with (out / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    (out / 'README.md').write_text(
        '# MAQAM AI listening test, round 2 (validation excerpts)\n\nPRIVATE folder: never share it. Share the ZIP made by '
        'src.v3.share_listening instead (it leaves out the answer key and MIDI files).\n', encoding='utf-8')
    return {'excerpts': len(chosen), 'stimuli': len(key), 'systems': sorted(description)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True, help='v3 run folders under models/v3 (v3_main first)')
    parser.add_argument('--out', default=str(OUTPUT))
    parser.add_argument('--no-v1', action='store_true', help='leave LSTM v1 out (not recommended: it is the website default)')
    args = parser.parse_args()
    print(json.dumps(build(args.runs, args.out, include_v1=not args.no_v1), indent=1))
