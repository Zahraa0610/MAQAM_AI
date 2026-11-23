"""LSTM v1/v2 baseline continuations with the SAME prompts, seeds and settings as v3 evaluation.

    python -m src.v3.baselines

Validation tasks only, prompts at 1x and 2x (2x prompts are re-encoded from slowed notes,
exactly as an upload would be), seeds 42 and 43 with the per-task streams used for v3
(numpy default_rng([seed, crc32(task_id), stretch*10])), website preset (T=1, +/-12
register guard), 32 events. Each continuation is timed twice: the model's own timing
("original") and the website's pace matching ("paced"). Output (cached; rebuilt on request):
models/v3/baselines/records.jsonl, in the same row format as src.v3.evaluate.
"""

import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch

from src import generation as G
from src import musical_metrics as M
from src import rhythm as H
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder
from src.lstm_model import load_checkpoint
from src.rhythm_study import prompt_notes
from src.v3 import evaluate as E
from src.v3.train import load_package

OUTPUT = Path('models/v3/baselines/records.jsonl')
MODELS = {'lstm_v1': 'models/lstm_v1/best.pt', 'lstm_v2': 'models/lstm_v2/lstm_v2_long/best.pt'}
SEEDS = (42, 43)
STRETCHES = (1.0, 2.0)
LENGTH = 32


def run(output=OUTPUT):
    torch.set_num_threads(1)
    package = load_package(E.DATA)
    v3_by_id = {p['performance_id']: p for p in package['validation']}
    vocab_path = Path(P.OUTPUT_DIR) / 'vocabulary.json'
    vocabulary = json.loads(vocab_path.read_text(encoding='utf-8'))
    vocab_sha = T.sha256(vocab_path.read_bytes())
    vocab, edges = vocabulary['token_to_id'], vocabulary['duration_edges_s']
    id_to_token = {i: t for t, i in vocab.items()}
    pitch_offsets = set(vocabulary['pitch_offsets'])
    decoder = DurationDecoder.load('models/playback_duration_v1/decoder_profile.json', vocab_sha)
    v1_perf = {json.loads(l)['performance_id']: json.loads(l) for l in
               (Path(P.OUTPUT_DIR) / 'performances.jsonl').read_text(encoding='utf-8').splitlines()}
    models = {name: load_checkpoint(path, expected_vocabulary_sha256=vocab_sha)[0] for name, path in MODELS.items()}
    tasks = json.loads((E.DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    train_pseudo = [{'split': 'train', 'maqam': p['maqam'], 'tokens': E.pseudo_tokens(p['arrays'], 0, len(p['arrays']['kind']))}
                    for p in package['train']]
    profiles = M.pitch_class_profiles(train_pseudo)
    rows = []
    for task in sorted(tasks, key=lambda t: t['task_id']):
        a, maqam = v3_by_id[task['performance_id']]['arrays'], task['maqam']
        source = v1_perf[task['performance_id']]
        if source['split'] != 'validation':
            raise RuntimeError('Baselines may only use validation performances')
        prompt_pseudo = E.pseudo_tokens(a, task['prompt_start'], task['cut'])
        for stretch in STRETCHES:
            kept = prompt_notes(source, task['prompt_start'], task['cut'], stretch)
            events = P.encode_events(kept, maqam)
            prompt_ids = [vocab[P.event_token(e, edges, pitch_offsets)] for e in events]
            prompt_onsets = [n['onset'] for n in kept]
            prompt_rate = len(kept) / (kept[-1]['offset'] - kept[0]['onset'])
            human = E.timing(E.human_timeline(a, task['cut'], task['cut'] + LENGTH, stretch), LENGTH)
            for seed in SEEDS:
                for name, model in models.items():
                    rng = np.random.default_rng([seed, zlib.crc32(task['task_id'].encode()), int(stretch * 10)])
                    g = G.generate(G.LSTMScorer(model, maqam), prompt_ids, LENGTH, vocab, rng,
                                   G.DecodingConfig(register_margin=12))
                    tokens = [id_to_token[i] for i in g['ids']]
                    original = H.scaled_timeline(tokens, maqam, edges, decoder, 1.0)
                    paced, _ = H.match(prompt_onsets, tokens, maqam, edges, decoder)
                    metrics = {k: v for k, v in M.continuation_metrics(prompt_pseudo, tokens, maqam, profiles).items()
                               if k != 'duration_bins'}
                    for mode, timeline in (('original', original), ('paced', paced)):
                        timing = E.timing(timeline, LENGTH)
                        rows.append({'task_id': task['task_id'], 'performance_id': task['performance_id'], 'maqam': maqam,
                                     'model': f'{name}_{mode}', 'stretch': stretch, 'seed': seed,
                                     'prompt_rate': prompt_rate, 'human_notes_per_s': human['notes_per_s'],
                                     'tokens': tokens, 'prompt_tokens': prompt_pseudo, **timing,
                                     'log_density_error': abs(math.log(timing['notes_per_s'] / human['notes_per_s']))
                                     if timing['notes_per_s'] and human['notes_per_s'] else None, **metrics})
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, default=float) + '\n')
    return len(rows)


if __name__ == '__main__':
    print('rows', run())
