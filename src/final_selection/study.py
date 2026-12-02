"""Final model-selection study (validation only; frozen checkpoints; no training).

    python -m src.final_selection.study teacher            # teacher-forced pitch bits for guided combinations
    python -m src.final_selection.study screen             # Stage 1-2: checkpoints, decoding, guided (53 tasks, seed 42)
    python -m src.final_selection.study full --systems A B  # Stage 3: chosen systems, 106 tasks, seeds 42-44, + 2x prompts
    python -m src.final_selection.study report             # tables, paired CIs, figures -> models/final_selection_v1/

Pre-registered settings and decision rules: configs/final_selection/study_v1.json (written before any result).
Every task must be a validation task; checkpoints that report test-set use are refused.
"""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time
import zlib

import numpy as np
import torch

from src import generation as G
from src import musical_metrics as M
from src import motion_study as S
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder
from src.final_selection import systems as SY
from src.v3 import representation as V
from src.v3 import train as TR
from src.v3.evaluate import human_timeline, pseudo_tokens
from src.v3.model import generate as v3_generate, load as v3_load

OUT = Path('models/final_selection_v1')
CONFIG = Path('configs/final_selection/study_v1.json')
V3_DATA = Path('data/processed/taqasim_v3')
CHECKPOINTS = {
    'v3_main': 'models/v3/v3_main/best.pt',
    'v3_main_s43': 'models/v3/v3_main_s43/best.pt',
    'v3_stretch_moderate_s42': 'models/v3/v3_stretch_moderate_s42/best.pt',
    'v3_stretch_moderate_s43': 'models/v3/v3_stretch_moderate_s43/best.pt',
}
V1_CHECKPOINT = 'models/lstm_v1/best.pt'
MOTION_DIR = Path('models/motion_ngram_v1/selection/models')
REGISTER = 12
LENGTH = 64
ANALYSED = (32, 64)
RHYTHM = ('log_pace_error', 'ioi_cv', 'median_note_s', 'long_note_share', 'detached_share', 'distinct_ioi_per10')
GUARD = ('repeated_pitch_4gram', 'longest_pitch_loop', 'outside_prompt_register', 'abs_register_drift',
         'large_leap_fraction', 'bayati_colour_share', 'longest_training_copy')
BOOT = 2000


# ------------------------------------------------------------------ inputs

def load_inputs():
    out = Path(P.OUTPUT_DIR)
    manifest = json.loads((out / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name in ('performances.jsonl', 'vocabulary.json'):
        if T.sha256((out / name).read_bytes()) != manifest[name]:
            raise RuntimeError(f'{name} differs from the frozen export')
    v1_perf = [json.loads(line) for line in (out / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    train = [p for p in v1_perf if p['split'] == 'train']
    vocab_bytes = (out / 'vocabulary.json').read_bytes()
    v1_vocabulary = json.loads(vocab_bytes)
    package = TR.load_package(V3_DATA)
    tasks = json.loads((V3_DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    if any(t['split'] != 'validation' for t in tasks):
        raise RuntimeError('only validation tasks may be used')
    validation = {p['performance_id']: p for p in package['validation']}
    v1_val = {p['performance_id']: p for p in v1_perf if p['split'] == 'validation'}
    for pid, p in validation.items():
        if len(p['arrays']['kind']) != len(v1_val[pid]['token_ids']):
            raise RuntimeError(f'{pid}: v1 and v3 event counts differ')
    train_pitch = defaultdict(set)
    for p in train:
        pitches = M.note_offsets(p['tokens'])
        for i in range(len(pitches)):
            for j in range(i + 1, min(len(pitches), i + 40) + 1):
                if j - i >= 6:
                    train_pitch[p['maqam']].add(tuple(pitches[i:j]))
    return {'v1_vocab': v1_vocabulary['token_to_id'], 'v1_edges': v1_vocabulary['duration_edges_s'],
            'v1_sha': T.sha256(vocab_bytes), 'v1_val': v1_val, 'package': package,
            'vocab': package['vocabulary']['token_to_id'], 'stats': package['vocabulary']['stats'],
            'tasks': sorted(tasks, key=lambda t: t['task_id']), 'validation': validation,
            'profiles': M.pitch_class_profiles(train), 'train_pitch': train_pitch,
            'decoder': DurationDecoder.load('models/playback_duration_v1/decoder_profile.json', T.sha256(vocab_bytes))}


def load_v1(inputs, path=V1_CHECKPOINT):
    from src.lstm_model import load_checkpoint
    model, meta = load_checkpoint(path, expected_vocabulary_sha256=inputs['v1_sha'])
    if meta.get('test_set_used'):
        raise RuntimeError('v1 checkpoint reports test-set use')
    return model


def load_v3(inputs, name):
    model, meta = v3_load(CHECKPOINTS[name], expected_vocabulary_sha256=inputs['package']['vocabulary_sha256'])
    if meta.get('test_set_used'):
        raise RuntimeError(f'{name} reports test-set use')
    return model


def aux_factory(inputs, name, v1_model=None):
    """maqam -> AuxPitch for 'lstm_v1' or 'ngram_pi' (pitch x interval)."""
    if name == 'lstm_v1':
        return lambda maqam: SY.AuxPitch(G.LSTMScorer(v1_model, maqam), inputs['v1_vocab'], inputs['vocab'])
    if name == 'ngram_pi':
        from src import motion_ngram as MN
        cache = {}
        vocabulary = json.loads((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_text(encoding='utf-8'))
        return lambda maqam: SY.AuxPitch(MN.product_scorer(MOTION_DIR, vocabulary, maqam, cache=cache),
                                         inputs['v1_vocab'], inputs['vocab'])
    raise ValueError(name)


# ------------------------------------------------------------------ teacher-forced pitch bits

@torch.inference_mode()
def teacher(inputs, v3_name='v3_stretch_moderate_s42', aux_names=('lstm_v1', 'ngram_pi'),
            weights=(0.0, 0.1, 0.25, 0.5, 0.75, 1.0)):
    """Pitch bits/note on every validation note: -log [ q3(note, known offsets) * combine(q3|note, aux|note) ]."""
    model = load_v3(inputs, v3_name)
    v1_model = load_v1(inputs)
    vocab, stats = inputs['vocab'], inputs['stats']
    kinds = V.token_kinds(vocab)
    result = {}
    for aux_name in aux_names:
        if aux_name == 'ngram_pi' and not MOTION_DIR.exists():
            result[aux_name] = 'skipped: models/motion_ngram_v1 not available'
            continue
        make = aux_factory(inputs, aux_name, v1_model)
        totals = defaultdict(float)
        counts = defaultdict(int)
        for pid, p in sorted(inputs['validation'].items()):
            a, maqam = p['arrays'], p['maqam']
            aux = make(maqam)
            ids, tempo = V.encode(a, vocab, stats, 1.0, 0, None, bos=True)
            logits, _ = model(torch.tensor([ids.tolist()]), torch.tensor([tempo.tolist()]),
                              torch.tensor([V.MAQAM_TO_ID[maqam]]))
            logq = torch.log_softmax(logits[0].double(), dim=-1).numpy()
            seq = P.sequence_ids(inputs['v1_val'][pid], inputs['v1_vocab'])
            pos = 1  # token position in ids (0 = BOS)
            for k, kind in enumerate(a['kind']):
                if kind == 0:
                    offset = int(a['pitch'][k])
                    if offset in aux.offsets:
                        j = aux.offsets.index(offset)
                        lq = logq[pos - 1][aux.v3_ids]
                        note_mass = np.exp(lq).sum()
                        q3c = np.exp(lq) / note_mass
                        history = seq[max(0, k + 1 - 64):k + 1]
                        la = aux.log_pitch(history)
                        ac = np.exp(la - la.max())
                        ac /= ac.sum()
                        for mode in ('poe', 'mix'):
                            for w in weights:
                                c = SY.combine(q3c, ac, w, mode)
                                nll = -math.log(max(note_mass * c[j], 1e-300)) / math.log(2)
                                for scope in ('all', maqam):
                                    totals[(mode, w, scope)] += nll
                                    counts[(mode, w, scope)] += 1
                        aux_nll = -math.log(max(ac[j], 1e-300)) / math.log(2)
                        for scope in ('all', maqam):
                            totals[('aux_conditional', 1.0, scope)] += aux_nll
                            counts[('aux_conditional', 1.0, scope)] += 1
                    pos += 2
                else:
                    pos += 1
        result[aux_name] = {f'{m}|{w}|{s}': totals[(m, w, s)] / counts[(m, w, s)] for (m, w, s) in totals}
    out = {'v3': v3_name, 'weights': list(weights), 'bits_per_note': result,
           'note': 'w = 0 is v3 alone; values are pitch bits/note over validation notes with a known offset'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'teacher_forced.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    return out


# ------------------------------------------------------------------ rhythm statistics from playback

def rhythm_row(timeline, human):
    notes = sorted(timeline.notes, key=lambda n: n['onset'])
    onsets = [n['onset'] for n in notes]
    iois = [b - a for a, b in zip(onsets, onsets[1:]) if 0 < b - a <= P.BREAK_THRESHOLD_S]
    gaps = [b['onset'] - a['offset'] for a, b in zip(notes, notes[1:]) if 0 < b['onset'] - a['onset'] <= P.BREAK_THRESHOLD_S]
    sounding = [n['offset'] - n['onset'] for n in notes]
    rate = len(notes) / timeline.duration_s if timeline.duration_s else 0.0
    row = {'notes_per_s': rate,
           'ioi_cv': float(np.std(iois) / np.mean(iois)) if len(iois) > 1 else 0.0,
           'median_note_s': float(np.median(sounding)) if sounding else 0.0,
           'long_note_share': float(np.mean([s >= 1.0 for s in sounding])) if sounding else 0.0,
           'detached_share': float(np.mean([g >= 0.05 for g in gaps])) if gaps else 0.0,
           'distinct_ioi_per10': len({round(i, 2) for i in iois}) / len(notes) * 10 if notes else 0.0,
           'overlaps': sum(b['onset'] < a['offset'] - 1e-9 for a, b in zip(notes, notes[1:])),
           'nonpositive': sum(n['offset'] <= n['onset'] for n in notes)}
    row['log_pace_error'] = abs(math.log(rate / human)) if human and rate else None
    return row


def truncate_timeline(timeline, n_events, n_notes_silences=None):
    """Timeline of the first n events (notes + silences in time order)."""
    items = sorted([('n', n['onset'], n) for n in timeline.notes] + [('s', s['onset'], s) for s in timeline.silences],
                   key=lambda x: x[1])[:n_events]
    if not items:
        return timeline
    notes = tuple(i[2] for i in items if i[0] == 'n')
    silences = tuple(i[2] for i in items if i[0] == 's')
    last = items[-1]
    end = last[2]['offset'] if last[0] == 'n' else last[2]['onset'] + last[2]['duration_s']
    if len(items) < len(timeline.notes) + len(timeline.silences):
        nxt = sorted([n['onset'] for n in timeline.notes] + [s['onset'] for s in timeline.silences])[n_events]
        end = nxt
    return R_Timeline(notes, end, silences)


def R_Timeline(notes, end, silences):
    from src.playback import Timeline
    return Timeline(notes, end, silences)


def prefix_v3(tokens, n):
    out, count = [], 0
    for t in tokens:
        if count >= n:
            break
        out.append(t)
        if t.startswith(('D:', 'R:', 'B:')):
            count += 1
    return out


# ------------------------------------------------------------------ generation

def system_specs(kind):
    """Pre-registered systems (configs/final_selection/study_v1.json)."""
    if kind == 'screen_checkpoints':
        return [{'name': 'lstm_v1', 'kind': 'v1'}] + [{'name': n, 'kind': 'v3', 'checkpoint': n} for n in CHECKPOINTS]
    raise ValueError(kind)


def make_runner(inputs, spec, cache):
    """Returns run(task, seed, stretch) -> dict(tokens_v1like, timeline (absolute), latency)."""
    vocab, stats = inputs['vocab'], inputs['stats']
    if 'v1' not in cache:
        cache['v1'] = load_v1(inputs)
    kind = spec['kind']
    if kind in ('v1', 'ngram_pi'):
        model = cache['v1']
        if kind == 'ngram_pi':
            from src import motion_ngram as MN
            vocabulary = json.loads((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_text(encoding='utf-8'))
            mcache = cache.setdefault('motion', {})
            scorer_for = lambda maqam: MN.product_scorer(MOTION_DIR, vocabulary, maqam, cache=mcache)
        else:
            scorer_for = lambda maqam: G.LSTMScorer(model, maqam)

        def run(task, seed, stretch, length):
            p = inputs['v1_val'][task['performance_id']]
            ids = p['token_ids'][task['prompt_start']:task['cut']]
            t0 = time.perf_counter()
            tokens = SY.v1_generate(scorer_for(p['maqam']), ids, length, inputs['v1_vocab'], rng_for(task, seed, stretch),
                                    spec.get('temperature', 1.0), spec.get('top_p', 1.0), REGISTER)
            tl = SY.v1_timeline(tokens, p['maqam'], inputs['v1_edges'], inputs['decoder'])
            return {'tokens_v1like': tokens, 'raw_tokens': tokens, 'timeline': tl, 'latency': time.perf_counter() - t0}
        return run
    ckpt = spec['checkpoint']
    if ckpt not in cache:
        cache[ckpt] = load_v3(inputs, ckpt)
    model = cache[ckpt]
    aux_make = None
    if kind == 'guided':
        key = 'aux:' + spec['aux']
        if key not in cache:
            cache[key] = aux_factory(inputs, spec['aux'], cache['v1'])
        aux_make = cache[key]

    def run(task, seed, stretch, length):
        p = inputs['validation'][task['performance_id']]
        a, maqam = p['arrays'], p['maqam']
        ids, tempo = V.encode(a, vocab, stats, stretch, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
        offsets = [int(o) for o, k in zip(a['pitch'][task['prompt_start']:task['cut']], a['kind'][task['prompt_start']:task['cut']]) if k == 0]
        register = (min(offsets) - REGISTER, max(offsets) + REGISTER)
        rng = rng_for(task, seed, stretch)
        t0 = time.perf_counter()
        if kind == 'v3':
            g = v3_generate(model, ids, tempo, maqam, vocab, length, rng, temperature=spec.get('temperature', 1.0),
                            top_p=spec.get('top_p', 1.0), tempo_mode='lock', stats=stats, register=register)
        else:
            history = inputs['v1_val'][task['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
            g = SY.generate_guided(model, ids, tempo, maqam, vocab, length, rng, aux=aux_make(maqam), aux_history=history,
                                   v1_vocab=inputs['v1_vocab'], v1_edges=inputs['v1_edges'], stats=stats, w=spec['w'],
                                   mode=spec['mode'], temperature=spec.get('temperature', 1.0), top_p=spec.get('top_p', 1.0),
                                   register=register)
        tl = SY.v3_timeline(g['tokens'], stats, maqam)
        return {'tokens_v1like': V.events_to_v1_like(g['tokens']), 'raw_tokens': g['tokens'], 'timeline': tl,
                'latency': time.perf_counter() - t0}
    return run


def rng_for(task, seed, stretch):
    return np.random.default_rng([seed, zlib.crc32(task['task_id'].encode()), int(stretch * 10)])


def human_reference(inputs, task, length, stretch):
    p = inputs['validation'][task['performance_id']]
    a = p['arrays']
    end = task['cut'] + length
    if end > len(a['kind']):
        return None
    tl = human_timeline(a, task['cut'], end, stretch)
    tl = R_Timeline(tuple({**n, 'pitch': n['pitch'] + V.TONIC_REFERENCE[p['maqam']]} for n in tl.notes), tl.duration_s, tl.silences)
    return {'tokens_v1like': pseudo_tokens(a, task['cut'], end), 'timeline': tl}


def prompt_timeline(inputs, task, stretch):
    p = inputs['validation'][task['performance_id']]
    return human_timeline(p['arrays'], task['prompt_start'], task['cut'], stretch)


def rows_for(inputs, task, name, seed, stretch, result, human_rates):
    p = inputs['validation'][task['performance_id']]
    maqam = p['maqam']
    prompt = pseudo_tokens(p['arrays'], task['prompt_start'], task['cut'])
    ptl = prompt_timeline(inputs, task, stretch)
    rows = []
    for length in ANALYSED:
        if 'raw_tokens' in result and result['raw_tokens'] and result['raw_tokens'][0].startswith(('P:', 'R:', 'B:')):
            tokens = V.events_to_v1_like(prefix_v3(result['raw_tokens'], length))
        else:
            tokens = result['tokens_v1like'][:length]
        tl = truncate_timeline(result['timeline'], length)
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': maqam,
                'group': p['dataset_group'], 'stretch': stretch}
        row = S.row(base, name, seed, length, prompt, tokens, maqam, inputs['profiles'], inputs['train_pitch'],
                    result.get('latency', 0.0))
        row.pop('tokens', None)
        human = human_rates.get((task['task_id'], length, stretch))
        row.update({k: v for k, v in rhythm_row(tl, human).items()})
        if name != 'human':
            matched, info = SY.pace_matched(ptl, tl)
            mrow = rhythm_row(matched, human)
            row.update({f'matched_{k}': mrow[k] for k in ('notes_per_s', 'log_pace_error', 'median_note_s', 'long_note_share')})
            row['match_factor'] = info.factor
        rows.append(row)
    return rows


def run_systems(inputs, specs, tasks, seeds, stretches, out_path, keep_records=True):
    cache, rows, records = {}, [], []
    human_rates = {}
    for task in tasks:
        for stretch in stretches:
            for length in ANALYSED:
                h = human_reference(inputs, task, length, stretch)
                if h:
                    human_rates[(task['task_id'], length, stretch)] = rhythm_row(h['timeline'], None)['notes_per_s']
    done_human = set()
    started = time.perf_counter()
    for spec in specs:
        runner = make_runner(inputs, spec, cache)
        t0 = time.perf_counter()
        for task in tasks:
            for stretch in stretches:
                if (task['task_id'], stretch) not in done_human:
                    h = human_reference(inputs, task, LENGTH, stretch)
                    if h:
                        rows += rows_for(inputs, task, 'human', None, stretch, h, human_rates)
                    done_human.add((task['task_id'], stretch))
                for seed in seeds:
                    result = runner(task, seed, stretch, LENGTH)
                    rows += rows_for(inputs, task, spec['name'], seed, stretch, result, human_rates)
                    if keep_records:
                        records.append({'system': spec['name'], 'task_id': task['task_id'], 'seed': seed, 'stretch': stretch,
                                        'tokens': result['raw_tokens']})
        print(f"{spec['name']}: {time.perf_counter() - t0:.0f}s", flush=True)
    out_path = Path(out_path)
    out_path.mkdir(parents=True, exist_ok=True)
    (out_path / 'rows.jsonl').write_text(''.join(json.dumps(r, default=float) + '\n' for r in rows), encoding='utf-8')
    (out_path / 'records.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
    (out_path / 'specs.json').write_text(json.dumps({'specs': specs, 'seeds': list(seeds), 'stretches': list(stretches),
                                                     'tasks': [t['task_id'] for t in tasks], 'test_set_used': False,
                                                     'seconds': time.perf_counter() - started}, indent=1), encoding='utf-8')
    return rows


# ------------------------------------------------------------------ summaries

def per_perf(rows, key):
    by = defaultdict(list)
    for r in rows:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            by[r['performance_id']].append(float(v))
    return {p: float(np.mean(v)) for p, v in by.items()}


def select(rows, system, length, maqam='all', stretch=1.0):
    return [r for r in rows if r['model'] == system and r['length'] == length and r['stretch'] == stretch
            and maqam in ('all', r['maqam'])]


def distance_fn(rows, length, maqam, stretch, metrics):
    human = select(rows, 'human', length, maqam, stretch)
    sds = {k: (float(np.std([r[k] for r in human if r.get(k) is not None])) or 1.0) for k in metrics}
    hper = {k: per_perf(human, k) for k in metrics}
    if 'log_pace_error' in metrics:
        # The human pace error is 0 by construction (its SD is only rounding noise), so it is scaled by the
        # natural spread of human pace across tasks: SD of log(notes/s) of the human continuations.
        sds['log_pace_error'] = float(np.std([math.log(r['notes_per_s']) for r in human if r.get('notes_per_s')])) or 1.0
        hper['log_pace_error'] = {p: 0.0 for p in hper['log_pace_error']}
    cache = {}

    def per_model(system):
        if system not in cache:
            sel = select(rows, system, length, maqam, stretch)
            cache[system] = {k: per_perf(sel, k) for k in metrics}
        return cache[system]

    def distance(system, sample):
        pm = per_model(system)
        parts = []
        for k in metrics:
            xs = [x for x in sample if x in pm[k] and x in hper[k]]
            if xs:
                parts.append(abs(np.mean([pm[k][x] for x in xs]) - np.mean([hper[k][x] for x in xs])) / sds[k])
        return float(np.mean(parts))
    pids = sorted(hper[metrics[0]])
    return distance, pids


def rhythm_metrics_for(system_rows_have_matched, matched):
    return tuple(('matched_' + k if matched and k in ('log_pace_error', 'median_note_s', 'long_note_share') else k)
                 for k in RHYTHM)


def summarize(rows, systems, length=64, stretch=1.0, reference=None, rng_seed=0):
    out = {}
    for maqam in ('all', 'Bayati', 'Rast'):
        pdist, pids = distance_fn(rows, length, maqam, stretch, S.RANKED)
        rdist, _ = distance_fn(rows, length, maqam, stretch, RHYTHM)
        rng = np.random.default_rng(rng_seed)
        draws = [rng.choice(pids, len(pids)) for _ in range(BOOT)]
        table = {}
        for s in systems:
            sel = select(rows, s, length, maqam, stretch)
            entry = {'pitch_distance': pdist(s, pids), 'rhythm_distance': rdist(s, pids), 'continuations': len(sel)}
            pd = [pdist(s, d) for d in draws]
            entry['pitch_distance_ci'] = np.quantile(pd, [.025, .975]).tolist()
            for k in GUARD + RHYTHM + ('notes_per_s', 'matched_log_pace_error', 'seconds', 'overlaps', 'nonpositive',
                                       'rare_pitch_class_fraction', 'distinct_pitches', 'pitch_range'):
                v = per_perf(sel, k)
                entry[k] = float(np.mean(list(v.values()))) if v else None
            if reference and s != reference and s != 'human':
                diffs = [pdist(s, d) - pdist(reference, d) for d in draws]
                entry['pitch_vs_ref'] = {'diff': pdist(s, pids) - pdist(reference, pids),
                                         'ci': np.quantile(diffs, [.025, .975]).tolist()}
                rd = [rdist(s, d) - rdist(reference, d) for d in draws]
                entry['rhythm_vs_ref'] = {'diff': rdist(s, pids) - rdist(reference, pids),
                                          'ci': np.quantile(rd, [.025, .975]).tolist()}
                entry['guard_vs_ref'] = {}
                for k in GUARD:
                    a, b = per_perf(sel, k), per_perf(select(rows, reference, length, maqam, stretch), k)
                    shared = sorted(set(a) & set(b))
                    if shared:
                        d = np.array([a[x] - b[x] for x in shared])
                        bs = d[np.random.default_rng(0).integers(0, len(d), (BOOT, len(d)))].mean(axis=1)
                        entry['guard_vs_ref'][k] = {'diff': float(d.mean()), 'ci': np.quantile(bs, [.025, .975]).tolist()}
            table[s] = entry
        hsel = select(rows, 'human', length, maqam, stretch)
        table['human'] = {k: (float(np.mean(list(per_perf(hsel, k).values()))) if per_perf(hsel, k) else None)
                          for k in GUARD + RHYTHM + ('notes_per_s', 'rare_pitch_class_fraction', 'distinct_pitches', 'pitch_range')}
        out[maqam] = table
    return out


GUARD_LIMITS = {'repeated_pitch_4gram': 0.02, 'longest_pitch_loop': 0.5, 'outside_prompt_register': 0.02,
                'abs_register_drift': 0.5}


def guard_ok(entry):
    g = entry.get('guard_vs_ref', {})
    return all(g.get(k, {}).get('diff', 0) <= lim for k, lim in GUARD_LIMITS.items())


def load_rows(path):
    return [json.loads(line) for line in (Path(path) / 'rows.jsonl').read_text(encoding='utf-8').splitlines()]


# ------------------------------------------------------------------ CLI

def screen():
    inputs = load_inputs()
    torch.set_num_threads(1)
    tasks = inputs['tasks'][::2]
    specs = system_specs('screen_checkpoints')
    rows = run_systems(inputs, specs, tasks, (42,), (1.0,), OUT / 'screen_checkpoints')
    return rows


def screen_variants(best, specs_extra):
    inputs = load_inputs()
    torch.set_num_threads(1)
    tasks = inputs['tasks'][::2]
    return run_systems(inputs, specs_extra, tasks, (42,), (1.0,), OUT / 'screen_variants')


def full(specs, out_name='full'):
    inputs = load_inputs()
    torch.set_num_threads(1)
    return run_systems(inputs, specs, inputs['tasks'], (42, 43, 44), (1.0, 2.0), OUT / out_name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('step', choices=('teacher', 'screen', 'variants', 'full'))
    parser.add_argument('--specs', help='JSON list of system specs (variants/full)')
    parser.add_argument('--out', default='full')
    args = parser.parse_args()
    if args.step == 'teacher':
        print(json.dumps(teacher(load_inputs()), indent=1))
    elif args.step == 'screen':
        screen()
    elif args.step == 'variants':
        screen_variants(None, json.loads(Path(args.specs).read_text()))
    else:
        full(json.loads(Path(args.specs).read_text()), args.out)
