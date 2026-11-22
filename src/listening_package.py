"""Phase 2, Priority E: anonymized expert listening package from frozen VALIDATION tasks.

Fixed before rendering:
  * tasks: the first two validation tasks (by task ID) in each maqam x dataset-group cell (8 tasks);
  * systems: human reference, n-gram (T=1), LSTM v1 (T=1), and the candidate(s) passed on the
    command line (model checkpoint + decoding condition chosen from the validation study);
  * 32-event continuations, seed 42, the same per-task random stream for every model.

Every stimulus is rendered the same way: the prompt and continuation are decoded from
TOKENS with the training-only median duration decoder, so the human reference is
judged with the same timing quantization as the models (differences come from note
choice, not from rendering). Same CC0 guitar samples, 150 ms release, -20 dBFS active
RMS, 1 s pause between prompt and continuation, 12-tone tuning.

Labels A-D(E) are shuffled per task with a seeded stream; the answer key is written to
a separate PRIVATE file. The test split is not used.

    python -m src.listening_package --candidate lstm_v2 models/lstm_v2/lstm_v2_long/best.pt T0.9_p0.95
"""

import argparse
import csv
import json
from pathlib import Path
import random

from src import generation as G
from src import ngram as N
from src import playback as R
from src import playback_diagnostics as D
from src import taqasim_preprocessing as P
from src.generation_study import CONDITIONS, load_inputs
from src.lstm_model import load_checkpoint

OUTPUT = Path('models/listening_eval_v1')
LENGTH = 32
SEED = 42
RELEASE_S = 0.15
CRITERIA = ('continuity_with_prompt', 'maqam_coherence', 'melodic_phrase_quality', 'rhythmic_naturalness', 'overall')


def choose_tasks(tasks, validation, per_cell=2):
    chosen, counts = [], {}
    for task in sorted(tasks, key=lambda t: t['task_id']):
        p = validation[task['performance_id']]
        cell = (p['maqam'], p['dataset_group'])
        if counts.get(cell, 0) < per_cell:
            counts[cell] = counts.get(cell, 0) + 1
            chosen.append(task)
    return chosen


def run(root='.', candidates=(), output=OUTPUT):
    root = Path(root).resolve()
    out = root / output
    if (out / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError(f'{out} already exists; use a new version directory rather than overwriting a package')
    inputs = load_inputs(root, 'models/lstm_v1/best.pt')
    vocab = inputs['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    edges = inputs['vocabulary']['duration_edges_s']
    systems = {'ngram_T1': ('ngram', None, CONDITIONS['T1.0']), 'lstm_v1_T1': ('lstm', inputs['model'], CONDITIONS['T1.0'])}
    for name, checkpoint, condition in candidates:
        model, _ = load_checkpoint(root / checkpoint, expected_vocabulary_sha256=inputs['vocab_sha'])
        systems[f'{name}_{condition}'] = ('lstm', model, CONDITIONS[condition])
    bank = R.SampleBank(root / D.OUTPUT / D.SFZ, release_s=RELEASE_S)
    key, sheet = [], []
    for number, task in enumerate(choose_tasks(inputs['tasks'], inputs['validation']), 1):
        p = inputs['validation'][task['performance_id']]
        prompt_ids = p['token_ids'][task['prompt_start']:task['cut']]
        prompt = p['tokens'][task['prompt_start']:task['cut']]
        continuations = {'human_reference': p['tokens'][task['cut']:task['cut'] + LENGTH]}
        for name, (kind, model, config) in systems.items():
            scorer = G.NGramScorer(inputs['ngrams'][p['maqam']]) if kind == 'ngram' else G.LSTMScorer(model, p['maqam'])
            g = G.generate(scorer, prompt_ids, LENGTH, vocab, N.task_rng(SEED, f"{task['task_id']}:{LENGTH}"), config)
            continuations[name] = [id_to_token[i] for i in g['ids']]
        names = sorted(continuations)
        random.Random(f"{SEED}:listening:{task['task_id']}").shuffle(names)
        prompt_timeline = R.token_timeline(prompt, p['maqam'], edges, duration_decoder=inputs['decoder'])
        folder = out / 'stimuli' / f'task{number:02d}'
        R.write_wav(folder / 'prompt_only.wav', bank.synthesize(prompt_timeline))
        for label, name in zip('ABCDEFG', names):
            timeline = R.token_timeline(continuations[name], p['maqam'], edges, duration_decoder=inputs['decoder'])
            info = R.render_pair_wav(prompt_timeline, timeline, bank, folder / f'{label}.wav')
            R.render_timeline_midi(R.join_timelines(prompt_timeline, timeline, 1.0), folder / f'{label}.mid',
                                   program=24, marker_s=prompt_timeline.duration_s + 1.0)
            key.append({'task': number, 'label': label, 'system': name, 'task_id': task['task_id'],
                        'maqam': p['maqam'], 'dataset_group': p['dataset_group'], 'tokens': continuations[name],
                        'continuation_start_s': info['continuation_start_s']})
            sheet.append({'rater': '', 'task': number, 'maqam': p['maqam'], 'label': label,
                          **{c: '' for c in CRITERIA}, 'comments': ''})
    (out / 'PRIVATE_answer_key.json').write_text(json.dumps({
        'warning': 'Do not share with raters before ratings are collected.', 'seed': SEED, 'length': LENGTH,
        'systems': {k: {'kind': v[0], 'decoding': v[2].as_dict()} for k, v in systems.items()},
        'candidates': [list(c) for c in candidates], 'stimuli': key, 'test_set_used': False}, indent=2) + '\n',
        encoding='utf-8')
    with (out / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    tasks = sorted({(k['task'], k['maqam']) for k in key})
    (out / 'README.md').write_text('\n'.join([
        '# MAQAM AI listening evaluation (validation excerpts)', '',
        f'{len(tasks)} short excerpts. For each, first listen to `prompt_only.wav`, then to every lettered file. '
        'Each lettered file plays the same prompt, one second of silence, then a continuation.', '',
        'One continuation in each set is the actual continuation from the original performance; the others are '
        'generated. Letters are shuffled independently for every excerpt.', '',
        'Please rate each lettered file from 1 (poor) to 5 (excellent) in `rating_sheet.csv`:', '',
        '- **continuity_with_prompt**: does it sound like it follows from the prompt?',
        '- **maqam_coherence**: does it stay coherent within the stated maqam (as far as 12-tone playback allows)?',
        '- **melodic_phrase_quality**: shape, direction, phrase endings, avoidance of aimless repetition.',
        '- **rhythmic_naturalness**: does the timing feel plausible for taqsim?',
        '- **overall**: your overall judgement.', '',
        '## Important listening caveats', '',
        '- All files use a sampled nylon guitar, not an oud.',
        '- Pitches are 12-tone MIDI keys. Half-flat degrees (Rast E and B, Bayati E) sound as the nearest written '
        'key, so intonation cannot be judged. Please judge melodic choices, not tuning.',
        '- Timing in every file, including the original continuation, is reconstructed from 8 duration classes; '
        'expressive timing and dynamics are not reproduced.', '',
        '| Excerpt | Maqam | Folder |', '|---:|---|---|',
        *[f'| {n} | {m} | `stimuli/task{n:02d}/` |' for n, m in tasks], '',
        'Researchers: the answer key is in `PRIVATE_answer_key.json`. Remove it before sending the folder to raters.']) + '\n',
        encoding='utf-8')
    return {'tasks': len(tasks), 'stimuli': len(key), 'systems': list(systems) + ['human_reference']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', nargs=3, action='append', default=[], metavar=('NAME', 'CHECKPOINT', 'CONDITION'))
    parser.add_argument('--output', default=str(OUTPUT))
    args = parser.parse_args()
    print(json.dumps(run('.', [tuple(c) for c in args.candidate], Path(args.output)), indent=2))
