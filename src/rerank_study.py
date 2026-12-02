"""Validation study: chunked generate-and-rerank vs plain sampling (EXPERIMENTAL; frozen checkpoints, no training).

    python -m src.rerank_study generate --model lstm_v1          # ~30-60 min CPU each; can run in parallel
    python -m src.rerank_study generate --model v3_stretch_moderate_s42
    python -m src.rerank_study report                            # tables + pre-registered decision
    python -m src.rerank_study listening                         # blind A/B set (private key + shareable ZIP)

Design, fixed before any result was seen (2026-11-24):
* 106 frozen VALIDATION tasks (32-event prompts), seeds 42 and 43, continuation lengths 32 and 64. Never test data.
* Models: LSTM v1 (studio default settings: T=1, +/-12 register guard) and v3_stretch_moderate_s42 (T=1, +/-12 guard,
  tempo lock). Checkpoints are only read.
* Conditions per model: plain (one ordinary sample) | chunk_random | chunk_likelihood | chunk_maqam (8-event chunks,
  8 candidates each, src.rerank rules) | best_of_8_maqam (whole-sequence rerank at the same sampling budget).
  chunk_random is the compute-matched control: same candidate streams as the other chunked rules.
* The critic is fitted on the frozen training split only (src.rerank.MaqamCritic).
* HELD-OUT metrics (never seen by the critic): characteristic-note share (pitch classes under 2% of the training
  profile) by 8-event block and in the final block, phrase-final notes (tonic share, distribution vs training
  phrase ends), repeated pitch 4-grams, longest loop, notes outside the prompt register, |register drift|, rests,
  breaks, distinct pitches. RELATED to the score (reported, not used as evidence): leap fraction, mean |interval|,
  pitch-class TVD vs training, and the critic score itself.

Pre-registered decision for chunk_maqam (per model, 64 events, seeds pooled, paired by task and seed):
  PASS if (1) Bayati final-block characteristic share is higher than BOTH plain and chunk_random, the paired
  performance-bootstrap 95% CI vs plain excludes 0, and the gain exceeds the plain seed-to-seed noise floor; and
  (2) no guard-rail regression vs plain: repeated pitch 4-grams up by at most 2 points, notes outside the prompt
  register up by at most 2 points, |register drift| up by at most 0.5 semitones, and phrase-final tonic share not
  further from human by more than 5 points.
  A PASS qualifies reranking for the blind A/B listening set; a studio option needs listener support as well.
Listening set (fixed in advance): the 8 standard listening excerpts (src.listening_package.choose_tasks), 64 events,
seed 42, plain vs chunk_maqam, for both models (16 pairs), identical prompts and rendering, order randomised per pair.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import time
import zlib

import numpy as np
import torch

from src import musical_metrics as M
from src import rerank as RR
from src import taqasim_preprocessing as P

OUT = Path('models/rerank_study_v1')
SHARE_ZIP = Path('dist/MAQAM_AI_listening_rerank_AB.zip')
V3_DATA = Path('data/processed/taqasim_v3')
MODELS = {'lstm_v1': 'models/lstm_v1/best.pt', 'v3_stretch_moderate_s42': 'models/v3/v3_stretch_moderate_s42/best.pt'}
SEEDS = (42, 43)
LENGTHS = (32, 64)
CONDITIONS = ('plain', 'chunk_random', 'chunk_likelihood', 'chunk_maqam', 'best_of_8_maqam')
BLOCK = 8
HELD_OUT = ('late_characteristic_share', 'characteristic_share', 'phrase_end_tonic_share', 'repeated_pitch_4gram',
            'longest_pitch_loop', 'outside_prompt_register', 'abs_register_drift', 'rest_frequency', 'break_frequency',
            'distinct_pitches')
RELATED = ('large_leap_fraction', 'mean_abs_interval', 'pitch_class_tvd_vs_training', 'critic_score')


def stream_id(task_id, length):
    return zlib.crc32(f'{task_id}:{length}'.encode())


def pseudo_tokens(arrays, start, end):
    from src.v3.evaluate import pseudo_tokens as v3_pseudo
    return v3_pseudo(arrays, start, end)


# ------------------------------------------------------------------ inputs (training statistics, validation prompts)

def load_inputs():
    from src import taqasim as T
    from src.v3.train import load_package
    out = Path(P.OUTPUT_DIR)
    manifest = json.loads((out / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name in ('performances.jsonl', 'vocabulary.json'):
        if T.sha256((out / name).read_bytes()) != manifest[name]:
            raise RuntimeError(f'{name} differs from the frozen export')
    v1 = [json.loads(line) for line in (out / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    train = [p for p in v1 if p['split'] == 'train']
    package = load_package(V3_DATA)
    tasks = json.loads((V3_DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    if any(t['split'] != 'validation' for t in tasks):
        raise RuntimeError('only validation tasks may be used')
    profiles = M.pitch_class_profiles(train)
    ends = {m: Counter() for m in P.MAQAMS}
    for p in train:  # training phrase-final pitch classes (note directly followed by a phrase break)
        tokens = RR.pseudo_from_v1(p['tokens'])
        for a, b in zip(tokens, tokens[1:]):
            if a.startswith('N:') and b == P.BREAK and 'UNK' not in a:
                ends[p['maqam']][int(a.split(':')[1]) % 12] += 1
    return {'v1': {p['performance_id']: p for p in v1 if p['split'] == 'validation'},
            'v1_vocab': json.loads((out / 'vocabulary.json').read_text(encoding='utf-8')),
            'vocab_sha': T.sha256((out / 'vocabulary.json').read_bytes()),
            'package': package, 'tasks': sorted(tasks, key=lambda t: t['task_id']),
            'validation': {p['performance_id']: p for p in package['validation']},
            'profiles': profiles, 'critic': RR.MaqamCritic.fit(train), 'train_phrase_ends': ends}


def backend_factory(name, inputs):
    """Returns make(task) -> (backend, prompt_pseudo, maqam). Loads the checkpoint read-only."""
    if name == 'lstm_v1':
        from src.lstm_model import load_checkpoint
        model, meta = load_checkpoint(MODELS[name], expected_vocabulary_sha256=inputs['vocab_sha'])
        vocab = inputs['v1_vocab']['token_to_id']

        def make(task):
            p = inputs['validation'][task['performance_id']]
            ids = inputs['v1'][task['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
            return RR.V1Backend(model, vocab, p['maqam'], ids), pseudo_tokens(p['arrays'], task['prompt_start'], task['cut']), p['maqam']
    else:
        from src.v3 import representation as V
        from src.v3.model import load
        package = inputs['package']
        model, meta = load(MODELS[name], expected_vocabulary_sha256=package['vocabulary_sha256'])
        vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']

        def make(task):
            p = inputs['validation'][task['performance_id']]
            a = p['arrays']
            ids, tempo = V.encode(a, vocab, stats, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
            offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']],
                                              a['kind'][task['prompt_start']:task['cut']]) if k == 0]
            backend = RR.V3Backend(model, vocab, stats, p['maqam'], ids, tempo, (min(offsets) - 12, max(offsets) + 12))
            return backend, pseudo_tokens(a, task['prompt_start'], task['cut']), p['maqam']
    if meta.get('test_set_used'):
        raise RuntimeError(f'{name} reports test-set use')
    return make


def run_condition(condition, backend, critic, maqam, prompt_pseudo, length, seed, stream):
    if condition == 'plain':
        return RR.plain(backend, length, seed, stream), {'events_sampled': length}
    if condition == 'best_of_8_maqam':
        return RR.best_of_n(backend, critic, maqam, prompt_pseudo, length, seed, stream)
    return RR.chunked(backend, critic, maqam, prompt_pseudo, length, condition.split('_', 1)[1], seed, stream)


# ------------------------------------------------------------------ metrics

def metrics(prompt_pseudo, pseudo, maqam, inputs, length):
    row = {k: v for k, v in M.continuation_metrics(prompt_pseudo, pseudo, maqam, inputs['profiles']).items()
           if k != 'duration_bins'}
    rare = {pc for pc, share in inputs['profiles'][maqam].items() if share < 0.02}
    blocks = []
    for start in range(0, length, BLOCK):
        notes = M.note_offsets(pseudo[start:start + BLOCK])
        blocks.append(float(np.mean([o % 12 in rare for o in notes])) if notes else None)
    row['characteristic_share'] = row['rare_pitch_class_fraction']
    row['block_characteristic_share'] = blocks
    row['late_characteristic_share'] = blocks[-1] if blocks else None
    ends = [int(a.split(':')[1]) % 12 for a, b in zip(pseudo, pseudo[1:])
            if a.startswith('N:') and 'UNK' not in a and b == P.BREAK]
    row['phrase_ends'], row['phrase_end_tonic'], row['phrase_end_classes'] = len(ends), sum(e == 0 for e in ends), ends
    row['critic_score'] = inputs['critic'].score(maqam, prompt_pseudo, pseudo)
    return row


def generate(model_name, out=OUT):
    inputs = load_inputs()
    make = backend_factory(model_name, inputs)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f'records_{model_name}.jsonl'
    if path.exists():
        raise RuntimeError(f'{path} exists; move it away to regenerate')
    started, rows = time.perf_counter(), []
    with path.open('w', encoding='utf-8') as handle:
        for number, task in enumerate(inputs['tasks'], 1):
            backend, prompt_pseudo, maqam = make(task)
            p = inputs['validation'][task['performance_id']]
            base = {'task_id': task['task_id'], 'performance_id': task['performance_id'], 'maqam': maqam,
                    'dataset_group': p['dataset_group']}
            for length in LENGTHS:
                end = task['cut'] + length
                if end <= len(p['arrays']['kind']) and model_name == 'lstm_v1':  # human reference, written once
                    human = pseudo_tokens(p['arrays'], task['cut'], end)
                    handle.write(json.dumps({**base, 'model': 'human', 'condition': 'human', 'length': length,
                                             'seed': None, 'tokens': human,
                                             **metrics(prompt_pseudo, human, maqam, inputs, length)}) + '\n')
                for seed in SEEDS:
                    stream = stream_id(task['task_id'], length)
                    for condition in CONDITIONS:
                        t0 = time.perf_counter()
                        ids, info = run_condition(condition, backend, inputs['critic'], maqam, prompt_pseudo, length,
                                                  seed, stream)
                        pseudo = backend.pseudo(ids)
                        handle.write(json.dumps({**base, 'model': model_name, 'condition': condition, 'length': length,
                                                 'seed': seed, 'tokens': pseudo, 'events_sampled': info['events_sampled'],
                                                 'seconds': time.perf_counter() - t0,
                                                 **metrics(prompt_pseudo, pseudo, maqam, inputs, length)}) + '\n')
            handle.flush()
            print(f'{model_name}: {number}/{len(inputs["tasks"])} tasks, {time.perf_counter() - started:.0f}s', flush=True)
    return path


# ------------------------------------------------------------------ report

def load_records(out=OUT):
    rows = []
    for path in sorted(out.glob('records_*.jsonl')):
        rows += [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    return rows


def perf_mean(rows, metric):
    by_perf = defaultdict(list)
    for r in rows:
        if r.get(metric) is not None:
            by_perf[r['performance_id']].append(float(r[metric]))
    return float(np.mean([np.mean(v) for v in by_perf.values()])) if by_perf else None


def pooled_tonic_share(rows):
    ends = sum(r['phrase_ends'] for r in rows)
    return (sum(r['phrase_end_tonic'] for r in rows) / ends if ends else None), ends


def phrase_end_tvd(rows, reference):
    counts = Counter(c for r in rows for c in r['phrase_end_classes'])
    return M.total_variation(counts, reference) if counts else None


def paired_bootstrap(a_rows, b_rows, metric, reps=2000, seed=0):
    """Mean difference b - a over (task, seed) pairs, performance-level bootstrap 95% CI."""
    a = {(r['task_id'], r['seed']): r for r in a_rows}
    diffs = defaultdict(list)
    for r in b_rows:
        other = a.get((r['task_id'], r['seed']))
        if other and r.get(metric) is not None and other.get(metric) is not None:
            diffs[r['performance_id']].append(float(r[metric]) - float(other[metric]))
    perfs = sorted(diffs)
    if not perfs:
        return None, None, None
    means = np.array([np.mean(diffs[p]) for p in perfs])
    rng = np.random.default_rng(seed)
    boot = [means[rng.integers(len(means), size=len(means))].mean() for _ in range(reps)]
    return float(means.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def report(out=OUT):
    rows = load_records(out)
    inputs_ends = load_inputs()['train_phrase_ends']
    models = [m for m in MODELS if any(r['model'] == m for r in rows)]
    table, decisions, lines = [], {}, []
    pick = lambda **kw: [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    for length in LENGTHS:
        for scope in ('all', 'Bayati', 'Rast'):
            scoped = lambda rs: [r for r in rs if scope == 'all' or r['maqam'] == scope]
            human = scoped(pick(model='human', length=length))
            entries = [('human', 'human', human)] + [(m, c, scoped(pick(model=m, condition=c, length=length)))
                                                      for m in models for c in CONDITIONS]
            for model, condition, selected in entries:
                if not selected:
                    continue
                tonic, ends = pooled_tonic_share(selected)
                entry = {'model': model, 'condition': condition, 'length': length, 'maqam': scope, 'samples': len(selected),
                         **{k: perf_mean(selected, k) for k in HELD_OUT + RELATED if k != 'phrase_end_tonic_share'},
                         'phrase_end_tonic_share': tonic, 'phrase_ends': ends,
                         'phrase_end_tvd_vs_training': None if scope == 'all' else phrase_end_tvd(selected, inputs_ends[scope]),
                         'events_sampled_per_continuation': float(np.mean([r['events_sampled'] for r in selected]))
                         if model != 'human' else None,
                         'seconds_per_continuation': float(np.mean([r['seconds'] for r in selected])) if model != 'human' else None}
                blocks = [r['block_characteristic_share'] for r in selected]
                entry['block_profile'] = [perf_mean([{'performance_id': r['performance_id'], 'v': b[i]}
                                                     for r, b in zip(selected, blocks)], 'v') for i in range(length // BLOCK)]
                table.append(entry)
    find = lambda **kw: next((e for e in table if all(e[k] == v for k, v in kw.items())), None)
    for model in models:
        plain = pick(model=model, condition='plain', length=64)
        rerank = pick(model=model, condition='chunk_maqam', length=64)
        rand = pick(model=model, condition='chunk_random', length=64)
        bay = lambda rs: [r for r in rs if r['maqam'] == 'Bayati']
        s42 = perf_mean([r for r in bay(plain) if r['seed'] == 42], 'late_characteristic_share')
        s43 = perf_mean([r for r in bay(plain) if r['seed'] == 43], 'late_characteristic_share')
        noise = abs(s42 - s43) if s42 is not None and s43 is not None else 0.0
        diff, lo, hi = paired_bootstrap(bay(plain), bay(rerank), 'late_characteristic_share')
        diff_r, lo_r, hi_r = paired_bootstrap(bay(rand), bay(rerank), 'late_characteristic_share')
        e = lambda c, s='all': find(model=model, condition=c, length=64, maqam=s)
        human_entry = find(model='human', condition='human', length=64, maqam='all')
        human_tonic = human_entry['phrase_end_tonic_share'] if human_entry else None
        def check(fn):
            try:
                return bool(fn())
            except TypeError:   # a statistic is undefined (e.g. no phrase endings): not evaluable
                return None
        guard = {
            'repeated_pitch_4gram': check(lambda: e('chunk_maqam')['repeated_pitch_4gram'] - e('plain')['repeated_pitch_4gram'] <= 0.02),
            'outside_prompt_register': check(lambda: e('chunk_maqam')['outside_prompt_register'] - e('plain')['outside_prompt_register'] <= 0.02),
            'abs_register_drift': check(lambda: e('chunk_maqam')['abs_register_drift'] - e('plain')['abs_register_drift'] <= 0.5),
            'phrase_end_tonic_share': check(lambda: abs(e('chunk_maqam')['phrase_end_tonic_share'] - human_tonic)
                                            - abs(e('plain')['phrase_end_tonic_share'] - human_tonic) <= 0.05)}
        primary = bool(diff is not None and diff > 0 and lo > 0 and diff > noise and diff_r is not None and diff_r > 0)
        decisions[model] = {'late_bayati_gain_vs_plain': diff, 'ci95': [lo, hi], 'gain_vs_chunk_random': diff_r,
                            'ci95_vs_random': [lo_r, hi_r], 'noise_floor_plain_seeds': noise, 'primary_pass': primary,
                            'guard_rails': guard, 'decision': 'PASS' if primary and all(v is not False for v in guard.values()) else 'FAIL'}
    result = {'table': table, 'decisions': decisions, 'test_set_used': False}
    (out / 'summary.json').write_text(json.dumps(result, indent=1) + '\n', encoding='utf-8')
    (out / 'REPORT.md').write_text(markdown(result), encoding='utf-8')
    return result


def markdown(result):
    pct = lambda v: '' if v is None else f'{100 * v:.1f}%'
    num = lambda v, d=2: '' if v is None else f'{v:.{d}f}'
    lines = ['# Chunked generate-and-rerank: validation study', '',
             'Frozen checkpoints, 106 validation tasks, seeds 42+43, equal-performance means. No test data. '
             'Held-out metrics were not used by the critic; "related" columns are not independent evidence.', '']
    for length in LENGTHS:
        for scope in ('all', 'Bayati', 'Rast'):
            lines += [f'## {length} events, {scope}', '',
                      '| Model | Condition | char. share | final-block char. | phrase-end tonic (n) | pitch 4-gram rep | loop | outside reg. | '
                      '|drift| | rests | breaks | distinct | leaps* | TVD pc* | events sampled | s/cont. |',
                      '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
            for e in result['table']:
                if e['length'] == length and e['maqam'] == scope:
                    lines.append(f"| {e['model']} | {e['condition']} | {pct(e['characteristic_share'])} | {pct(e['late_characteristic_share'])} | "
                                 f"{pct(e['phrase_end_tonic_share'])} ({e['phrase_ends']}) | {pct(e['repeated_pitch_4gram'])} | "
                                 f"{num(e['longest_pitch_loop'])} | {pct(e['outside_prompt_register'])} | {num(e['abs_register_drift'])} | "
                                 f"{pct(e['rest_frequency'])} | {pct(e['break_frequency'])} | {num(e['distinct_pitches'], 1)} | "
                                 f"{pct(e['large_leap_fraction'])} | {num(e['pitch_class_tvd_vs_training'], 3)} | "
                                 f"{num(e['events_sampled_per_continuation'], 0)} | {num(e['seconds_per_continuation'], 2)} |")
            lines.append('')
    lines += ['## Bayati characteristic-note share by 8-event block (64 events, all tasks)', '',
              '| Model | Condition | ' + ' | '.join(f'{i * 8 + 1}-{i * 8 + 8}' for i in range(8)) + ' |', '|---|---|' + '---:|' * 8]
    for e in result['table']:
        if e['length'] == 64 and e['maqam'] == 'Bayati':
            lines.append(f"| {e['model']} | {e['condition']} | " + ' | '.join(pct(v) for v in e['block_profile']) + ' |')
    lines += ['', '## Pre-registered decision (chunk_maqam, 64 events)', '']
    for model, d in result['decisions'].items():
        lines.append(f"- **{model}: {d['decision']}**. Final-block Bayati characteristic share vs plain "
                     f"{pct(d['late_bayati_gain_vs_plain'])} (95% CI {pct(d['ci95'][0])} to {pct(d['ci95'][1])}); vs chunk_random "
                     f"{pct(d['gain_vs_chunk_random'])} (CI {pct(d['ci95_vs_random'][0])} to {pct(d['ci95_vs_random'][1])}); plain seed noise "
                     f"{pct(d['noise_floor_plain_seeds'])}. Guard rails: " +
                     ', '.join(f"{k} {'n/a' if v is None else 'ok' if v else 'FAILED'}" for k, v in d['guard_rails'].items()) + '.')
    lines += ['', '* related to the critic score. Statistics are proxies; only listening decides musical quality.']
    return '\n'.join(lines) + '\n'


# ------------------------------------------------------------------ blind A/B listening set

AB_GUIDE = """MAQAM AI - A/B LISTENING TEST
==============================

16 short pairs. In each folder (pair_01 ... pair_16):
  prompt.wav  the beginning of a melody
  A.wav, B.wav  the same beginning, about 1 second of silence, then a continuation.

Both continuations in a pair were generated by computer for the SAME beginning, in the maqam named in
rating_sheet.csv. The letters are shuffled separately for every pair.

For each pair, write A, B or "same" in each column of rating_sheet.csv:
  maqam_character     which sounds more like the stated maqam (its characteristic notes and colour)?
  melodic_continuity  which follows the beginning more naturally and hangs together better?
  overall_preference  which do you prefer overall?
Comments are welcome. Playback uses a sampled guitar in 12-tone tuning, not an oud.
"""


def listening(out=OUT, share=SHARE_ZIP):
    import io
    import zipfile
    from src import playback as R
    from src import playback_diagnostics as D
    from src import rhythm as H
    from src.duration_decoder import DurationDecoder
    from src.listening_package import choose_tasks
    from src.v3 import representation as V
    from src.v3.evaluate import human_timeline
    from src.v3.share_listening import FIXED_TIME, FORBIDDEN, wav_chunks
    folder = out / 'listening_ab'
    if (folder / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError(f'{folder} already exists')
    inputs = load_inputs()
    torch.set_num_threads(1)
    by_id = inputs['validation']
    chosen = choose_tasks(inputs['tasks'], {pid: {'maqam': p['maqam'], 'dataset_group': p['dataset_group']} for pid, p in by_id.items()})
    decoder = DurationDecoder.load('models/playback_duration_v1/decoder_profile.json', inputs['vocab_sha'])
    edges = inputs['v1_vocab']['duration_edges_s']
    stats = inputs['package']['vocabulary']['stats']
    bank = R.SampleBank(Path(D.OUTPUT) / D.SFZ, release_s=0.15)
    makers = {m: backend_factory(m, inputs) for m in MODELS}
    key, sheet, number, length, seed = [], [], 0, 64, 42
    for task in chosen:
        p = by_id[task['performance_id']]
        maqam, tonic = p['maqam'], V.TONIC_REFERENCE[p['maqam']]
        prompt = human_timeline(p['arrays'], task['prompt_start'], task['cut'], 1.0)
        prompt = R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in prompt.notes), prompt.duration_s, prompt.silences)
        for model in MODELS:
            backend, prompt_pseudo, _ = makers[model](task)
            stream = stream_id(task['task_id'], length)
            versions = {}
            for condition in ('plain', 'chunk_maqam'):
                ids, _ = run_condition(condition, backend, inputs['critic'], maqam, prompt_pseudo, length, seed, stream)
                if model == 'lstm_v1':  # studio rendering: median duration decoder + pace matching
                    tokens = [backend.id_to_token[i] for i in ids]
                    versions[condition], _ = H.match([n['onset'] for n in prompt.notes], tokens, maqam, edges, decoder)
                else:
                    notes, silences, total = V.decode([backend.id_to_token[i] for i in ids], stats, maqam)
                    versions[condition] = R.Timeline(tuple(notes), total, tuple(silences))
            number += 1
            order = ['plain', 'chunk_maqam']
            random.Random(f'rerank-ab:{task["task_id"]}:{model}').shuffle(order)
            pair = folder / 'stimuli' / f'pair_{number:02d}'
            R.write_wav(pair / 'prompt.wav', bank.synthesize(prompt))
            for label, condition in zip('AB', order):
                R.render_pair_wav(prompt, versions[condition], bank, pair / f'{label}.wav')
                key.append({'pair': number, 'label': label, 'condition': condition, 'model': model,
                            'task_id': task['task_id'], 'maqam': maqam})
            sheet.append({'rater': '', 'pair': number, 'maqam': maqam, 'maqam_character': '', 'melodic_continuity': '',
                          'overall_preference': '', 'comments': ''})
    (folder / 'PRIVATE_answer_key.json').write_text(json.dumps(
        {'stimuli': key, 'length_events': length, 'seed': seed, 'test_set_used': False,
         'conditions': {'plain': 'one ordinary sample (studio settings)',
                        'chunk_maqam': '8-event chunks, 8 candidates, MaqamCritic selection'}}, indent=1) + '\n', encoding='utf-8')
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(sheet[0]))
    writer.writeheader()
    writer.writerows(sheet)
    (folder / 'rating_sheet.csv').write_text(buffer.getvalue(), encoding='utf-8')
    (folder / 'README.md').write_text('# Rerank A/B listening set (PRIVATE folder: contains the answer key)\n\n'
                                      f'Share only {share.as_posix()}.\n', encoding='utf-8')
    for text in (AB_GUIDE, buffer.getvalue()):
        if FORBIDDEN.search(text) or any(w in text.lower() for w in ('rerank', 'plain', 'chunk', 'critic')):
            raise RuntimeError('shared text would reveal a condition name')
    share.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(share, 'w', zipfile.ZIP_DEFLATED) as z:
        def add(name, data):
            info = zipfile.ZipInfo(f'MAQAM_AI_listening_AB/{name}', FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
        add('README.txt', AB_GUIDE.encode('utf-8'))
        add('rating_sheet.csv', buffer.getvalue().encode('utf-8-sig'))
        for pair in sorted((folder / 'stimuli').iterdir()):
            for name in ('prompt.wav', 'A.wav', 'B.wav'):
                data = (pair / name).read_bytes()
                if wav_chunks(data) != ['fmt ', 'data']:
                    raise RuntimeError(f'{pair / name} carries metadata')
                add(f'{pair.name}/{name}', data)
    return {'pairs': number, 'private': str(folder), 'share': str(share)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('generate', 'report', 'listening'))
    parser.add_argument('--model', choices=tuple(MODELS))
    args = parser.parse_args()
    if args.step == 'generate':
        if not args.model:
            parser.error('--model is required for generate')
        print(generate(args.model))
    elif args.step == 'report':
        print((OUT / 'REPORT.md').read_text(encoding='utf-8') if report() else '')
    else:
        print(json.dumps(listening(), indent=1))
