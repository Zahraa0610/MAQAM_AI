"""Approved constraint study: how scarce maqam-labelled training data affects each model.

Design (fixed before any result):
* Training fractions 25 / 50 / 75 / 100 % of the 139 frozen training performances. Subsets are drawn by
  LEAKAGE GROUP (performances that share a long passage stay together), stratified by maqam x dataset
  group, and NESTED (each smaller subset is a prefix of the same seeded permutation), so a learning curve
  only ever adds data. Validation (20 performances) and the frozen test set never change.
* Replicates: n-grams 5 subset draws per fraction (cheap); LSTM 2 replicates per fraction (subset draw r and
  training seed 42 + r), with exactly the LSTM v1 architecture and budget (16 epochs, patience 3, early
  stopping on validation). At 100 % the two LSTM replicates differ only in training seed.
* n-grams keep the order selected on the full data (pitch 4, direction 3, interval 4) so only data changes.
* Metrics on the common 374-event space and identical validation targets: bits/event, pitch bits/note,
  pitch top-1, Bayati and Rast pitch bits, and pitch bits on RARE targets (pitch classes with < 2 % share of
  that maqam's full training notes); generation proxies on the 106 validation tasks (32 events, seed 42,
  studio 'balanced' decoding): distance to human, Bayati colour, rare pitch classes, loops.

    python -m src.data_efficiency subsets
    python -m src.data_efficiency train-lstm --fraction 25 --rep 0      (one LSTM run; resumable)
    python -m src.data_efficiency ngrams
    python -m src.data_efficiency report
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np

from src import motion_ngram as MN
from src import musical_metrics as M
from src import ngram as N
from src import taqasim_preprocessing as P

OUT = Path('models/data_efficiency_v1')
FRACTIONS = (25, 50, 75, 100)
NGRAM_REPS = 5
LSTM_REPS = 2
ORDERS = {'pitch': 4, 'direction': 3, 'interval': 4}
RARE_SHARE = 0.02


def subsets(train, reps=max(NGRAM_REPS, LSTM_REPS)):
    """{rep: {fraction: sorted performance ids}}, leakage-group aware, stratified, nested."""
    cells = defaultdict(lambda: defaultdict(list))
    for p in train:
        cells[(p['maqam'], p['dataset_group'])][p.get('group_id') or p['performance_id']].append(p['performance_id'])
    out = {}
    for rep in range(reps):
        rng = np.random.default_rng([2026, rep])
        chosen = {f: [] for f in FRACTIONS}
        for cell in sorted(cells):
            groups = sorted(cells[cell])
            order = [groups[i] for i in rng.permutation(len(groups))]
            total = sum(len(cells[cell][g]) for g in groups)
            for f in FRACTIONS:
                target, taken = math.ceil(total * f / 100), []
                for g in order:
                    if len(taken) >= target:
                        break
                    taken += cells[cell][g]
                chosen[f] += taken
        out[rep] = {f: sorted(ids) for f, ids in chosen.items()}
        for a, b in zip(FRACTIONS, FRACTIONS[1:]):
            assert set(out[rep][a]) <= set(out[rep][b]), 'subsets must be nested'
    return out


def load_subsets():
    return {int(r): {int(f): ids for f, ids in v.items()}
            for r, v in json.loads((OUT / 'subsets.json').read_text(encoding='utf-8'))['subsets'].items()}


def write_subsets():
    OUT.mkdir(parents=True, exist_ok=True)
    data = N.load_dataset('.')
    train = [p for p in data['performances'] if p['split'] == 'train']
    s = subsets(train)
    by_id = {p['performance_id']: p for p in train}
    summary = {r: {f: {'performances': len(ids), 'events': sum(len(by_id[i]['tokens']) for i in ids),
                       'by_cell': dict(Counter(f"{by_id[i]['maqam']}/{by_id[i]['dataset_group']}" for i in ids))}
                   for f, ids in v.items()} for r, v in s.items()}
    path = OUT / 'subsets.json'
    payload = {'subsets': s, 'summary': summary, 'rule': __doc__.split('Design')[1].split('* Replicates')[0].strip()}
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))['subsets'] != json.loads(json.dumps(s)):
        raise RuntimeError('subsets.json exists with different content; refusing to overwrite')
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    return payload


# ------------------------------------------------------------------ LSTM

def train_lstm(fraction, rep, threads=2):
    import torch
    from src import lstm_training as L
    from src.lstm_model import MaqamLSTM, ModelConfig
    ids = set(load_subsets()[rep][fraction])
    out = OUT / f'lstm_f{fraction}_r{rep}'
    if (out / 'report.json').exists():
        raise RuntimeError(f'{out} is finished; not overwriting')
    data = L.load_frozen_data('.')
    full = data['train']
    performances = [p for pid, p in full.performances.items() if pid in ids]
    examples = [e for e in full.examples if e['performance_id'] in ids]
    vocab = data['vocabulary']['token_to_id']
    training = L.FrozenExamples(performances, examples, vocab, 'train', ids)
    config = L.TrainingConfig(seed=42 + rep, threads=threads)
    L.seed_everything(config.seed, config.threads)
    model = MaqamLSTM(ModelConfig())
    started = time.perf_counter()
    model, history, metadata = L.train_model(model, training, data['validation'], out, config,
                                             data['vocabulary_sha256'], resume=True)
    report = {'fraction': fraction, 'rep': rep, 'training_performances': len(ids), 'training_examples': len(examples),
              'training_config': asdict(config), 'epochs_run': len(history), 'best_epoch': metadata['epoch'],
              'best_validation_bits': metadata['validation_nll'] / math.log(2),
              'train_seconds': sum(h['seconds'] for h in history), 'wall_seconds_this_session': time.perf_counter() - started,
              'test_set_used': False}
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report), flush=True)
    return report


# ------------------------------------------------------------------ scoring

def rare_classes(train):
    profiles = M.pitch_class_profiles(train)
    return {m: {pc for pc, share in profiles[m].items() if share < RARE_SHARE} for m in P.MAQAMS}


def summarise(rows, rare):
    out = {}
    for scope in ('all',) + P.MAQAMS:
        sel = rows if scope == 'all' else [r for r in rows if r['maqam'] == scope]
        notes = [r for r in sel if 'pitch_nll' in r]
        rare_rows = [r for r in notes if (n := MN.split_note(r['target'])) and n[0] != 'UNK' and n[0] % 12 in rare[r['maqam']]]
        out[scope] = {'bits_per_event': float(np.mean([r['nll'] for r in sel]) / math.log(2)),
                      'pitch_bits_per_note': float(np.mean([r['pitch_nll'] for r in notes]) / math.log(2)),
                      'pitch_top1': float(np.mean([r['pitch_correct'] for r in notes])),
                      'rare_targets': len(rare_rows),
                      'rare_pitch_bits': float(np.mean([r['pitch_nll'] for r in rare_rows]) / math.log(2)) if rare_rows else None}
    return out


def generation_proxies(scorer_for, data, train, rare):
    """32 events on the 106 validation tasks, seed 42, balanced preset; summary vs human."""
    from src import generation as G
    vocab = data['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    validation = {p['performance_id']: p for p in data['performances'] if p['split'] == 'validation'}
    profiles = M.pitch_class_profiles(train)
    config = G.DecodingConfig(temperature=1.0, register_margin=12)
    rows = []
    for task in sorted((t for t in data['tasks'] if t['split'] == 'validation'), key=lambda t: t['task_id']):
        p = validation[task['performance_id']]
        prompt_ids = p['token_ids'][task['prompt_start']:task['cut']]
        prompt = p['tokens'][task['prompt_start']:task['cut']]
        g = G.generate(scorer_for(p['maqam']), prompt_ids, 32, vocab, N.task_rng(42, f"{task['task_id']}:32"), config)
        tokens = [id_to_token[i] for i in g['ids']]
        human = p['tokens'][task['cut']:task['cut'] + 32]
        for who, toks in (('model', tokens), ('human', human)):
            m = M.continuation_metrics(prompt, toks, p['maqam'], profiles)
            offs = M.note_offsets(toks)
            m['bayati_colour'] = float(np.mean([o % 12 in {1, 4, 6, 11} for o in offs])) if p['maqam'] == 'Bayati' and offs else None
            rows.append({'who': who, 'performance_id': p['performance_id'], **m})
    keys = ('pitch_range', 'mean_abs_interval', 'large_leap_fraction', 'distinct_pitches', 'longest_pitch_loop',
            'repeated_pitch_4gram', 'rare_pitch_class_fraction', 'pitch_class_tvd_vs_training', 'abs_register_drift')
    def means(who, k):
        by = defaultdict(list)
        for r in rows:
            if r['who'] == who and r.get(k) is not None:
                by[r['performance_id']].append(r[k])
        return float(np.mean([np.mean(v) for v in by.values()]))
    sds = {k: float(np.std([r[k] for r in rows if r['who'] == 'human'])) or 1.0 for k in keys}
    out = {k: means('model', k) for k in keys + ('bayati_colour',)}
    out['distance_to_human'] = float(np.mean([abs(means('model', k) - means('human', k)) / sds[k] for k in keys]))
    out['human_bayati_colour'] = means('human', 'bayati_colour')
    return out


def run_ngrams():
    data = N.load_dataset('.')
    train = [p for p in data['performances'] if p['split'] == 'train']
    validation = [p for p in data['performances'] if p['split'] == 'validation']
    rare = rare_classes(train)
    subs = load_subsets()
    by_id = {p['performance_id']: p for p in train}
    pitch_space = MN.MotionSpace('pitch', data['vocabulary'])
    results = []
    for rep in range(NGRAM_REPS):
        for fraction in FRACTIONS:
            sub = [by_id[i] for i in subs[rep][fraction]]
            if fraction == 100 and rep > 0:
                continue   # identical data at 100 %
            fitted = {}
            for name, order in ORDERS.items():
                t0 = time.perf_counter()
                space = MN.build_space(name, data['vocabulary'], sub)   # emissions/intervals from the subset only
                models = MN.fit_models(space, sub, order)
                fit_s = time.perf_counter() - t0
                fitted[name] = (space, models)
                rows = MN.evaluate_motion(space, models, validation)
                entry = {'model': f'{name}_ngram', 'fraction': fraction, 'rep': rep, 'fit_seconds': fit_s,
                         'model_entries': MN.model_size(models), **summarise(rows, rare)}
                if rep == 0:
                    entry['generation'] = generation_proxies(lambda m, s=space, ms=models: MN.MotionScorer(s, ms[m], m), data, sub, rare)
                results.append(entry)
                print(f"{name} f={fraction} r={rep}: {entry['all']['pitch_bits_per_note']:.3f} pitch bits/note", flush=True)
            factory = lambda m: MN.ProductScorer([MN.MotionScorer(fitted[r][0], fitted[r][1][m], m) for r in ('pitch', 'interval')])
            rows = MN.evaluate_scorer(factory, pitch_space, validation)
            entry = {'model': 'pitch_x_interval', 'fraction': fraction, 'rep': rep, **summarise(rows, rare)}
            if rep == 0:
                entry['generation'] = generation_proxies(factory, data, sub, rare)
            results.append(entry)
            print(f"pitch_x_interval f={fraction} r={rep}: {entry['all']['pitch_bits_per_note']:.3f}", flush=True)
    (OUT / 'ngram_results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return results


def score_lstms():
    import torch
    from src import lstm_training as L
    from src.lstm_model import load_checkpoint
    from src.motion_study import lstm_rows
    from src import generation as G
    data = N.load_dataset('.')
    train = [p for p in data['performances'] if p['split'] == 'train']
    validation = [p for p in data['performances'] if p['split'] == 'validation']
    rare = rare_classes(train)
    subs = load_subsets()
    by_id = {p['performance_id']: p for p in train}
    frozen = L.load_frozen_data('.')
    torch.set_num_threads(4)
    results = []
    for fraction in FRACTIONS:
        for rep in range(LSTM_REPS):
            folder = OUT / f'lstm_f{fraction}_r{rep}'
            if not (folder / 'report.json').exists():
                print(f'missing {folder}; skipped', flush=True)
                continue
            report = json.loads((folder / 'report.json').read_text(encoding='utf-8'))
            rows = lstm_rows(folder / 'best.pt', data, validation)
            model, _ = load_checkpoint(folder / 'best.pt', expected_vocabulary_sha256=frozen['vocabulary_sha256'])
            sub = [by_id[i] for i in subs[rep][fraction]]
            entry = {'model': 'lstm', 'fraction': fraction, 'rep': rep, 'epochs_run': report['epochs_run'],
                     'best_epoch': report['best_epoch'], 'train_seconds': report['train_seconds'],
                     'parameters': sum(p.numel() for p in model.parameters()), **summarise(rows, rare)}
            if rep == 0:
                entry['generation'] = generation_proxies(lambda m: G.LSTMScorer(model, m), data, sub, rare)
            results.append(entry)
            print(f"lstm f={fraction} r={rep}: {entry['all']['pitch_bits_per_note']:.3f}", flush=True)
    (OUT / 'lstm_results.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')
    return results


def report():
    ngram = json.loads((OUT / 'ngram_results.json').read_text(encoding='utf-8'))
    lstm = json.loads((OUT / 'lstm_results.json').read_text(encoding='utf-8')) if (OUT / 'lstm_results.json').exists() else []
    subs = json.loads((OUT / 'subsets.json').read_text(encoding='utf-8'))['summary']
    rows = ngram + lstm
    models = ['pitch_ngram', 'direction_ngram', 'interval_ngram', 'pitch_x_interval', 'lstm']
    table = {}
    for m in models:
        for f in FRACTIONS:
            sel = [r for r in rows if r['model'] == m and r['fraction'] == f]
            if not sel:
                continue
            agg = lambda key, scope='all': (float(np.mean([r[scope][key] for r in sel if r[scope][key] is not None])),
                                            float(np.std([r[scope][key] for r in sel if r[scope][key] is not None])))
            gen = next((r['generation'] for r in sel if 'generation' in r), None)
            table[f'{m}@{f}'] = {'n': len(sel), 'pitch_bits': agg('pitch_bits_per_note'), 'bits_event': agg('bits_per_event'),
                                 'top1': agg('pitch_top1'), 'bayati': agg('pitch_bits_per_note', 'Bayati'),
                                 'rast': agg('pitch_bits_per_note', 'Rast'), 'rare': agg('rare_pitch_bits'),
                                 'generation': gen,
                                 'train_seconds': float(np.mean([r.get('train_seconds', r.get('fit_seconds', 0)) for r in sel]))}
    out = {'table': table, 'subset_summary': subs, 'test_set_used': False}
    (OUT / 'summary.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    lines = ['# Data-efficiency study (approved constraint: scarce maqam-labelled data; validation only)', '',
             'Nested, leakage-group-aware, maqam × group stratified subsets of the 139 training performances. '
             'Mean ± SD over replicates (n-grams: 5 subset draws; LSTM: 2 runs, subset draw + training seed). '
             'Generation columns: one run per cell (replicate 0), 106 validation tasks, 32 events, balanced preset.', '',
             '| Model | data | n | pitch bits/note | bits/event | pitch top-1 | Bayati pitch bits | rare-note pitch bits | gen. distance to human | gen. rare PC | gen. Bayati colour | train/fit s |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for key, e in table.items():
        m, f = key.split('@')
        g = e['generation'] or {}
        pm = lambda t, pct=False: f"{t[0]:.1%} ± {t[1]:.1%}" if pct else f"{t[0]:.3f} ± {t[1]:.3f}"
        lines.append(f"| {m} | {f}% | {e['n']} | {pm(e['pitch_bits'])} | {pm(e['bits_event'])} | {pm(e['top1'], True)} | "
                     f"{pm(e['bayati'])} | {pm(e['rare'])} | {g.get('distance_to_human', float('nan')):.3f} | "
                     f"{g.get('rare_pitch_class_fraction', float('nan')):.1%} | "
                     f"{(g.get('bayati_colour') or float('nan')):.1%} | {e['train_seconds']:.0f} |")
    lines += ['', f"Human Bayati colour on the same tasks: {next((v['generation']['human_bayati_colour'] for v in table.values() if v['generation']), float('nan')):.1%}.", '']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    figure(table)
    return out


def figure(table):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    styles = {'pitch_ngram': '-o', 'direction_ngram': '--s', 'interval_ngram': ':^', 'pitch_x_interval': '-D', 'lstm': '-*'}
    for m, style in styles.items():
        xs = [f for f in FRACTIONS if f'{m}@{f}' in table]
        if not xs:
            continue
        for ax, key in zip(axes[:2], ('pitch_bits', 'rare')):
            y = [table[f'{m}@{f}'][key][0] for f in xs]
            e = [table[f'{m}@{f}'][key][1] for f in xs]
            ax.errorbar(xs, y, yerr=e, fmt=style, capsize=3, label=m)
        g = [table[f'{m}@{f}']['generation']['distance_to_human'] if table[f'{m}@{f}']['generation'] else np.nan for f in xs]
        axes[2].plot(xs, g, style, label=m)
    for ax, title in zip(axes, ('pitch bits per note (validation)', 'pitch bits on rare notes (<2% share)',
                                'generation: distance to human (lower = closer)')):
        ax.set(xlabel='% of training performances', title=title, xticks=list(FRACTIONS))
    axes[0].legend(fontsize=8)
    fig.suptitle('Learning curves under scarce data (mean ± SD over replicates)')
    fig.tight_layout()
    fig.savefig(OUT / 'fig_learning_curves.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=('subsets', 'train-lstm', 'ngrams', 'lstm-score', 'report'))
    parser.add_argument('--fraction', type=int, choices=FRACTIONS)
    parser.add_argument('--rep', type=int, default=0)
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    if args.step == 'subsets':
        s = write_subsets()
        print(json.dumps({r: {f: v['performances'] for f, v in x.items()} for r, x in s['summary'].items()}))
    elif args.step == 'train-lstm':
        train_lstm(args.fraction, args.rep, args.threads)
    elif args.step == 'ngrams':
        run_ngrams()
    elif args.step == 'lstm-score':
        score_lstms()
    else:
        report()


if __name__ == '__main__':
    main()
