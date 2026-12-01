"""Direction / interval n-gram study (validation only; the test set is never read).

Step 1  `select`   : orders 1..6 for each representation, fitted on the 139 training performances
                     (one model per maqam), scored on the 20 validation performances with COMMON
                     metrics over the original 374 events. Order = smallest within one
                     performance-bootstrap SE of the best combined bits/event (the Notebook 05 rule).
                     LSTM v1/v2 are scored on the same targets.
Step 2  `generate` : the selected models + LSTM v1/v2 continue the 106 frozen validation tasks
                     (same prompts, lengths, seeds and decoding) and are compared with the human
                     continuations on melodic-motion, maqam, rhythm and copying statistics.

    python -m src.motion_study select
    python -m src.motion_study generate
Outputs go to models/motion_ngram_v1/ (never overwritten: a new --output is required to re-run).
"""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from src import generation as G
from src import motion_ngram as MN
from src import musical_metrics as M
from src import ngram as N
from src import taqasim_preprocessing as P

ORDERS = (1, 2, 3, 4, 5, 6)
BOOTSTRAP = 1000
OUT = Path('models/motion_ngram_v1')
LSTMS = {'lstm_v1': 'models/lstm_v1/best.pt', 'lstm_v2': 'models/lstm_v2/lstm_v2_long/best.pt'}
BAYATI_COLOUR = {1, 4, 6, 11}
LENGTHS = (32, 64)
SEEDS = (42, 43, 44)
CONFIG = G.DecodingConfig(temperature=1.0, register_margin=12)
# Mitigation for the interval model's missing pitch anchor (motivated by the generation finding):
# primary = pitch x interval; the 3-expert product is exploratory.
PRODUCTS = {'pitch_x_interval': ('pitch', 'interval'), 'pitch_x_interval_x_direction': ('pitch', 'interval', 'direction')}   # studio "balanced" preset, fixed in advance


def chain_states(tokens):
    """Chain pitch before each event (None after start / BREAK / UNK), for direction accuracy."""
    states, prev = [], None
    for t in tokens + [P.EOS]:
        states.append(prev)
        note = MN.split_note(t)
        if note is None:
            if t == P.BREAK:
                prev = None
        else:
            prev = None if note[0] == 'UNK' else note[0]
    return states


def aggregate(rows):
    nll = np.array([r['nll'] for r in rows])
    notes = [r for r in rows if 'pitch_nll' in r]
    dirs = [r for r in rows if 'direction_correct' in r]
    out = {'targets': len(rows), 'bits_per_event': float(nll.mean() / math.log(2)),
           'perplexity': float(math.exp(nll.mean())), 'notes': len(notes),
           'pitch_bits_per_note': float(np.mean([r['pitch_nll'] for r in notes]) / math.log(2)),
           'pitch_top1': float(np.mean([r['pitch_correct'] for r in notes])),
           'direction_targets': len(dirs),
           'direction_top1': float(np.mean([r['direction_correct'] for r in dirs])),
           'direction_bits': float(np.mean([r['direction_nll'] for r in dirs]) / math.log(2))}
    if rows and 'full_context_seen' in rows[0]:
        out['full_context_coverage'] = float(np.mean([r['full_context_seen'] for r in rows]))
        out['mean_longest_seen_history'] = float(np.mean([r['longest_seen_history'] for r in rows]))
    return out


def scoped(rows):
    res = {'all': aggregate(rows)}
    for m in P.MAQAMS:
        res[m] = aggregate([r for r in rows if r['maqam'] == m])
    return res


def bootstrap_bits(rows, rng, draws=BOOTSTRAP):
    by = defaultdict(list)
    for r in rows:
        by[r['performance_id']].append(r['nll'])
    pids = sorted(by)
    sums = {p: (sum(v), len(v)) for p, v in by.items()}
    out = []
    for _ in range(draws):
        s = rng.choice(pids, len(pids))
        out.append(sum(sums[p][0] for p in s) / sum(sums[p][1] for p in s) / math.log(2))
    return np.array(out)


def paired_order_se(rows_by_order, best, draws=BOOTSTRAP, seed=42):
    """SE of CE(order) - CE(best) over shared performance resamples (Notebook 05 cell 15)."""
    sums = {}
    for o, rows in rows_by_order.items():
        by = defaultdict(lambda: [0.0, 0])
        for r in rows:
            by[r['performance_id']][0] += r['nll']
            by[r['performance_id']][1] += 1
        sums[o] = by
    pids = sorted(sums[best])
    rng = np.random.default_rng(seed)
    samples = [rng.choice(pids, len(pids)) for _ in range(draws)]
    ce = {o: np.array([sum(sums[o][x][0] for x in s) / sum(sums[o][x][1] for x in s) for s in samples]) / math.log(2)
          for o in rows_by_order}
    return {o: float(np.std(ce[o] - ce[best], ddof=1)) for o in rows_by_order}


def paired_bootstrap(rows_a, rows_b, key, rng, draws=BOOTSTRAP):
    """Mean difference a - b of a per-target metric, resampling validation performances."""
    def per(rows):
        by = defaultdict(list)
        for r in rows:
            if key in r:
                by[r['performance_id']].append(float(r[key]))
        return by
    a, b = per(rows_a), per(rows_b)
    pids = sorted(set(a) & set(b))
    diffs = []
    for _ in range(draws):
        s = rng.choice(pids, len(pids))
        diffs.append(np.mean([x for p in s for x in a[p]]) - np.mean([x for p in s for x in b[p]]))
    point = np.mean([x for p in pids for x in a[p]]) - np.mean([x for p in pids for x in b[p]])
    return {'difference': float(point), 'ci95': np.quantile(diffs, [.025, .975]).tolist()}


def lstm_rows(path, data, validation):
    from src import lstm_training as L
    from src.lstm_model import load_checkpoint
    space = MN.MotionSpace('pitch', data['vocabulary'])
    frozen = L.load_frozen_data('.')
    model, _ = load_checkpoint(path, expected_vocabulary_sha256=frozen['vocabulary_sha256'])
    dataset = frozen['validation']
    id_to_token = {i: t for t, i in data['vocabulary']['token_to_id'].items()}
    states = {p['performance_id']: chain_states(p['tokens']) for p in validation}
    meta = {p['performance_id']: p for p in validation}
    rows = []
    with torch.inference_mode():
        for x, lengths, maqams, targets, indices in L.make_loader(dataset, 512):
            probs = torch.softmax(model(x, lengths, maqams).double(), dim=-1).numpy()
            for row, (target, index) in enumerate(zip(targets.tolist(), indices.tolist())):
                e = dataset.examples[index]
                p = meta[e['performance_id']]
                prev = states[e['performance_id']][e['target_position'] - 1]
                rows.append({'performance_id': p['performance_id'], 'maqam': p['maqam'],
                             'dataset_group': p['dataset_group'], 'position': e['target_position'],
                             'target': id_to_token[target], **MN.target_rows(probs[row], id_to_token[target], prev, space)})
    return rows


def select(output):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    data = N.load_dataset('.')
    train = [p for p in data['performances'] if p['split'] == 'train']
    validation = [p for p in data['performances'] if p['split'] == 'validation']
    rng = np.random.default_rng(42)
    report = {'representations': {}, 'beta': MN.BETA, 'orders': list(ORDERS), 'test_set_used': False,
              'validation_performances': len(validation), 'training_performances': len(train)}
    all_rows = {}
    for rep in MN.REPRESENTATIONS:
        space = MN.build_space(rep, data['vocabulary'], train)
        entries = []
        for order in ORDERS:
            t0 = time.perf_counter()
            models = MN.fit_models(space, train, order)
            fit_s = time.perf_counter() - t0
            t0 = time.perf_counter()
            rows = MN.evaluate_motion(space, models, validation)
            eval_s = time.perf_counter() - t0
            boot = bootstrap_bits(rows, rng)
            entries.append({'order': order, **scoped(rows), 'bootstrap_se_bits': float(boot.std()),
                            'model_entries': MN.model_size(models), 'fit_seconds': fit_s,
                            'eval_ms_per_target': 1000 * eval_s / len(rows),
                            'motion_vocabulary': len(space.tokens)})
            all_rows[(rep, order)] = rows
            print(f"{rep} n={order}: {entries[-1]['all']['bits_per_event']:.4f} bits/event, "
                  f"pitch {entries[-1]['all']['pitch_bits_per_note']:.4f} bits/note", flush=True)
        best = min(entries, key=lambda e: e['all']['bits_per_event'])
        # Notebook 05 rule: paired bootstrap SE of (order - best) on the SAME performance resamples.
        paired = paired_order_se({o: all_rows[(rep, o)] for o in ORDERS}, best['order'])
        for e in entries:
            e['minus_best_bits'] = e['all']['bits_per_event'] - best['all']['bits_per_event']
            e['paired_se_of_difference_bits'] = paired[e['order']]
            e['within_one_se'] = e['minus_best_bits'] <= paired[e['order']]
        chosen = min(e['order'] for e in entries if e['within_one_se'])
        limit = best['all']['bits_per_event'] + best['bootstrap_se_bits']
        loose = min(e['order'] for e in entries if e['all']['bits_per_event'] <= limit)
        report['representations'][rep] = {'orders': entries, 'best_order': best['order'], 'selected_order': chosen,
                                          'rule': 'smallest N with (bits - best) <= paired performance-bootstrap SE of that difference (Notebook 05)',
                                          'sensitivity_marginal_se_order': loose, 'motion_vocabulary': len(space.tokens),
                                          'intervals': space.intervals}
        MN.save(space, MN.fit_models(space, train, chosen), out / 'models',
                extra={'selected_by': 'one performance-bootstrap SE rule on validation bits/event'})
    from src import taqasim as T
    MN.write_metadata(out / 'models', T.sha256((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_bytes()),
                      {rep: r['selected_order'] for rep, r in report['representations'].items()})
    lstm = {}
    for name, path in LSTMS.items():
        if Path(path).exists():
            rows = lstm_rows(path, data, validation)
            lstm[name] = scoped(rows)
            all_rows[(name, None)] = rows
    report['lstm'] = lstm
    # paired differences on identical targets, vs the pitch n-gram at its selected order
    control = all_rows[('pitch', report['representations']['pitch']['selected_order'])]
    comparisons = {}
    for key, rows in all_rows.items():
        name, order = key
        if name in MN.REPRESENTATIONS and order != report['representations'][name]['selected_order']:
            continue
        if name == 'pitch':
            continue
        label = name if order is None else f'{name}_n{order}'
        comparisons[label + ' - pitch_ngram'] = {k: paired_bootstrap(rows, control, k, rng)
                                                for k in ('nll', 'pitch_nll', 'pitch_correct', 'direction_correct')}
    report['paired_vs_pitch_ngram'] = comparisons
    report['notes'] = ('All metrics are on the original 374-event space and identical validation targets. '
                       'Rep-native perplexities are not comparable across representations and are not used.')
    (out / 'selection.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (out / 'selection_rows.jsonl').open('w', encoding='utf-8') as h:
        for (name, order), rows in all_rows.items():
            if name in MN.REPRESENTATIONS and order != report['representations'][name]['selected_order']:
                continue
            for r in rows:
                h.write(json.dumps({'model': name, 'order': order, **r}) + '\n')
    (out / 'SELECTION.md').write_text(selection_markdown(report), encoding='utf-8')
    selection_figure(report, out)
    return report


def selection_markdown(report):
    lines = ['# Direction / interval n-gram: order selection (validation only)', '',
             f"Training {report['training_performances']} performances, validation {report['validation_performances']}. "
             'All numbers are on the original 374-event space, so they are comparable across representations. '
             'Order rule (Notebook 05): smallest N whose bits/event minus the best is within one paired performance-bootstrap SE of that difference.', '']
    for rep, r in report['representations'].items():
        lines += [f"## {rep} (selected N = {r['selected_order']}, lowest at N = {r['best_order']}; "
                  f"motion vocabulary {r['motion_vocabulary']} tokens; looser marginal-SE rule would give N = {r['sensitivity_marginal_se_order']})", '',
                  '| N | bits/event | − best | paired SE | pitch bits/note | pitch top-1 | direction top-1 | Bayati pitch bits | Rast pitch bits | full-context coverage | entries | fit s |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for e in r['orders']:
            a = e['all']
            lines.append(f"| {e['order']}{' **✓**' if e['order'] == r['selected_order'] else ''} | {a['bits_per_event']:.4f} | "
                         f"{e['minus_best_bits']:.4f} | {e['paired_se_of_difference_bits']:.4f} | {a['pitch_bits_per_note']:.4f} | {a['pitch_top1']:.1%} | "
                         f"{a['direction_top1']:.1%} | {e['Bayati']['pitch_bits_per_note']:.3f} | {e['Rast']['pitch_bits_per_note']:.3f} | "
                         f"{a['full_context_coverage']:.1%} | {e['model_entries']:,} | {e['fit_seconds']:.1f} |")
        lines.append('')
    if report['lstm']:
        lines += ['## LSTMs on the same targets', '', '| Model | bits/event | pitch bits/note | pitch top-1 | direction top-1 | Bayati pitch bits | Rast pitch bits |',
                  '|---|---|---|---|---|---|---|']
        for name, r in report['lstm'].items():
            a = r['all']
            lines.append(f"| {name} | {a['bits_per_event']:.4f} | {a['pitch_bits_per_note']:.4f} | {a['pitch_top1']:.1%} | "
                         f"{a['direction_top1']:.1%} | {r['Bayati']['pitch_bits_per_note']:.3f} | {r['Rast']['pitch_bits_per_note']:.3f} |")
        lines.append('')
    lines += ['## Paired differences vs the pitch n-gram (performance bootstrap, 95% CI)', '',
              '| Model − pitch n-gram | Δ nats/event | Δ pitch nats/note | Δ pitch top-1 | Δ direction top-1 |', '|---|---|---|---|---|']
    for name, c in report['paired_vs_pitch_ngram'].items():
        f = lambda k, pct=False: (f"{c[k]['difference']:+.1%} [{c[k]['ci95'][0]:+.1%}, {c[k]['ci95'][1]:+.1%}]" if pct else
                                  f"{c[k]['difference']:+.4f} [{c[k]['ci95'][0]:+.4f}, {c[k]['ci95'][1]:+.4f}]")
        lines.append(f"| {name} | {f('nll')} | {f('pitch_nll')} | {f('pitch_correct', True)} | {f('direction_correct', True)} |")
    lines.append('')
    return '\n'.join(lines)


def selection_figure(report, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for rep, style in zip(MN.REPRESENTATIONS, ('-o', '--s', ':^')):
        r = report['representations'][rep]
        x = [e['order'] for e in r['orders']]
        for ax, key in zip(axes, ('bits_per_event', 'pitch_bits_per_note', 'direction_top1')):
            y = [e['all'][key] for e in r['orders']]
            line, = ax.plot(x, y, style, label=f"{rep} n-gram (N={r['selected_order']})")
            if key == 'bits_per_event':
                ax.errorbar(x, y, yerr=[e['bootstrap_se_bits'] for e in r['orders']], fmt='none', color=line.get_color(), alpha=.5)
            ax.plot(r['selected_order'], [e['all'][key] for e in r['orders'] if e['order'] == r['selected_order']][0],
                    'o', ms=12, mfc='none', color=line.get_color())
    for name, r in report['lstm'].items():
        for ax, key in zip(axes, ('bits_per_event', 'pitch_bits_per_note', 'direction_top1')):
            ax.axhline(r['all'][key], ls='--' if name == 'lstm_v1' else ':', color='grey', lw=1)
            ax.text(6, r['all'][key], f' {name}', fontsize=7, va='bottom', ha='right', color='grey')
    for ax, title in zip(axes, ('bits per event (lower = better)', 'pitch bits per note (lower = better)', 'direction top-1 (higher = better)')):
        ax.set(xlabel='n-gram order N', title=title)
    axes[0].legend(fontsize=8)
    fig.suptitle('Order selection on validation, common 374-event space (circle = selected N, 1-SE rule)')
    fig.tight_layout()
    fig.savefig(out / 'fig_order_selection.png', dpi=150)
    plt.close(fig)


# -------------------------------------------------------------- generation comparison

def motion_stats(prompt_tokens, tokens):
    """Direction shares, run lengths and direction changes along the note chain (BREAK resets)."""
    dirs, runs, changes, intervals = [], [], 0, []
    prev = None
    for t in prompt_tokens[-8:]:
        note = MN.split_note(t)
        if note is None:
            prev = None if t == P.BREAK else prev
        else:
            prev = None if note[0] == 'UNK' else note[0]
    for t in tokens:
        note = MN.split_note(t)
        if note is None:
            if t == P.BREAK:
                prev = None
            continue
        if note[0] == 'UNK':
            prev = None
            continue
        if prev is not None:
            dirs.append(MN.direction_of(prev, note[0]))
            intervals.append(note[0] - prev)
        prev = note[0]
    moving = [d for d in dirs if d != 'SAME']
    current, length = None, 0
    for d in moving:
        if d == current:
            length += 1
        else:
            if current:
                runs.append(length)
            current, length = d, 1
    if current:
        runs.append(length)
    changes = sum(a != b for a, b in zip(moving, moving[1:]))
    n = len(dirs)
    return {'up_share': dirs.count('UP') / n if n else 0.0, 'down_share': dirs.count('DOWN') / n if n else 0.0,
            'same_share': dirs.count('SAME') / n if n else 0.0,
            'mean_run_length': float(np.mean(runs)) if runs else 0.0,
            'direction_change_rate': changes / (len(moving) - 1) if len(moving) > 1 else 0.0,
            'intervals': intervals, 'directions': dirs}


def longest_common_run(a, b_index, k=6):
    """Longest contiguous pitch run of `a` that also occurs in a training performance (via k-gram index)."""
    best = 0
    for i in range(len(a)):
        for j in range(len(a), i + best, -1):
            if tuple(a[i:j]) in b_index:
                best = j - i
                break
    return best


def generate(output, selection_dir):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    data = N.load_dataset('.')
    vocab = data['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    train = [p for p in data['performances'] if p['split'] == 'train']
    validation = {p['performance_id']: p for p in data['performances'] if p['split'] == 'validation'}
    tasks = [t for t in data['tasks'] if t['split'] == 'validation']
    profiles = M.pitch_class_profiles(train)
    selection = json.loads((Path(selection_dir) / 'selection.json').read_text(encoding='utf-8'))
    spaces = {rep: MN.load(Path(selection_dir) / 'models', rep, data['vocabulary']) for rep in MN.REPRESENTATIONS}
    from src.lstm_model import load_checkpoint
    from src import taqasim as T
    sha = T.sha256((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_bytes())
    lstms = {name: load_checkpoint(path, expected_vocabulary_sha256=sha)[0] for name, path in LSTMS.items()}
    # training pitch index for copying: every contiguous pitch run of every training performance of a maqam
    train_pitch = defaultdict(set)
    for p in train:
        pitches = M.note_offsets(p['tokens'])
        for i in range(len(pitches)):
            for j in range(i + 1, min(len(pitches), i + 40) + 1):
                train_pitch[p['maqam']].add(tuple(pitches[i:j]))
    torch.set_num_threads(1)
    rows = []
    t_start = time.perf_counter()
    for number, task in enumerate(sorted(tasks, key=lambda t: t['task_id']), 1):
        if number % 10 == 0:
            print(f'{number}/{len(tasks)} tasks, {time.perf_counter() - t_start:.0f}s', flush=True)
        p = validation[task['performance_id']]
        maqam = p['maqam']
        prompt_ids = p['token_ids'][task['prompt_start']:task['cut']]
        prompt = p['tokens'][task['prompt_start']:task['cut']]
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': maqam}
        scorers = {f'{rep}_ngram': MN.MotionScorer(space, models[maqam], maqam) for rep, (space, models) in spaces.items()}
        for label, reps in PRODUCTS.items():
            scorers[label] = MN.ProductScorer([scorers[f'{r}_ngram'] for r in reps])
        scorers.update({name: G.LSTMScorer(model, maqam) for name, model in lstms.items()})
        for length in LENGTHS:
            if length == 32:
                reference = p['tokens'][task['cut']:task['cut'] + length]
                rows.append(row(base, 'human', None, length, prompt, reference, maqam, profiles, train_pitch, 0.0))
            for seed in SEEDS:
                for name, scorer in scorers.items():
                    t0 = time.perf_counter()
                    g = G.generate(scorer, prompt_ids, length, vocab, N.task_rng(seed, f"{task['task_id']}:{length}"), CONFIG)
                    seconds = time.perf_counter() - t0
                    tokens = [id_to_token[i] for i in g['ids']]
                    rows.append(row(base, name, seed, length, prompt, tokens, maqam, profiles, train_pitch, seconds))
    with (out / 'records.jsonl').open('w', encoding='utf-8') as h:
        for r in rows:
            h.write(json.dumps(r) + '\n')
    report = summarize_generation(rows, selection)
    report['decoding'] = CONFIG.as_dict()
    report['seeds'], report['lengths'], report['tasks'] = list(SEEDS), list(LENGTHS), len(tasks)
    report['test_set_used'] = False
    (out / 'generation.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'GENERATION.md').write_text(generation_markdown(report), encoding='utf-8')
    generation_figure(rows, out)
    return report


def row(base, model, seed, length, prompt, tokens, maqam, profiles, train_pitch, seconds):
    metrics = M.continuation_metrics(prompt, tokens, maqam, profiles)
    motion = motion_stats(prompt, tokens)
    pitches = M.note_offsets(tokens)
    colour = [o % 12 in BAYATI_COLOUR for o in pitches] if maqam == 'Bayati' else []
    return {**base, 'model': model, 'seed': seed, 'length': length, 'tokens': tokens, 'seconds': seconds,
            **{k: v for k, v in metrics.items()}, **motion,
            'bayati_colour_share': float(np.mean(colour)) if colour else None,
            'longest_training_copy': longest_common_run(pitches, train_pitch[maqam])}


SUMMARY_KEYS = ('up_share', 'down_share', 'same_share', 'mean_run_length', 'direction_change_rate',
                'mean_abs_interval', 'large_leap_fraction', 'pitch_range', 'abs_register_drift', 'distinct_pitches',
                'repeated_pitch_4gram', 'longest_pitch_loop', 'rare_pitch_class_fraction', 'pitch_class_tvd_vs_training',
                'bayati_colour_share', 'rest_frequency', 'longest_training_copy', 'seconds')
RANKED = ('up_share', 'same_share', 'mean_run_length', 'direction_change_rate', 'mean_abs_interval',
          'large_leap_fraction', 'pitch_range', 'abs_register_drift', 'distinct_pitches', 'repeated_pitch_4gram',
          'longest_pitch_loop', 'rare_pitch_class_fraction', 'pitch_class_tvd_vs_training', 'rest_frequency')


def per_performance(rows, key):
    by = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            by[r['performance_id']].append(float(r[key]))
    return {p: float(np.mean(v)) for p, v in by.items()}


def summarize_generation(rows, selection, rng=None):
    rng = rng or np.random.default_rng(42)
    models = sorted({r['model'] for r in rows if r['model'] != 'human'})
    out = {'models': models, 'selected_orders': {rep: r['selected_order'] for rep, r in selection['representations'].items()},
           'table': {}, 'distance_to_human': {}, 'interval_tvd': {}, 'paired_vs_pitch_ngram': {}}
    for length in LENGTHS:
        for model in ['human'] + models:
            sel = [r for r in rows if r['model'] == model and r['length'] == length]
            if not sel:
                continue
            entry = {k: float(np.mean(list(per_performance(sel, k).values()))) if per_performance(sel, k) else None
                     for k in SUMMARY_KEYS}
            if model == 'human':
                entry['seconds'] = None
            entry['samples'] = len(sel)
            entry['duration_bins'] = dict(sum((Counter(r['duration_bins']) for r in sel), Counter()))
            out['table'][f'{model}@{length}'] = entry
    human = [r for r in rows if r['model'] == 'human']
    human_iv = Counter(max(-13, min(13, i)) for r in human for i in r['intervals'])
    human_bins = out['table']['human@32']['duration_bins']
    sds = {k: float(np.std([r[k] for r in human if r.get(k) is not None])) for k in RANKED}
    hmean = {k: per_performance(human, k) for k in RANKED}
    for model in models:
        sel = [r for r in rows if r['model'] == model and r['length'] == 32]
        iv = Counter(max(-13, min(13, i)) for r in sel for i in r['intervals'])
        out['interval_tvd'][model] = {'tvd': M.total_variation(iv, human_iv),
                                      'duration_tvd': M.total_variation(out['table'][f'{model}@32']['duration_bins'], human_bins)}
        means = {k: per_performance(sel, k) for k in RANKED}
        pids = sorted(hmean[RANKED[0]])
        point = np.mean([abs(np.mean(list(means[k].values())) - np.mean(list(hmean[k].values()))) / (sds[k] or 1) for k in RANKED])
        draws = []
        for _ in range(BOOTSTRAP):
            s = rng.choice(pids, len(pids))
            draws.append(np.mean([abs(np.mean([means[k][x] for x in s if x in means[k]]) -
                                      np.mean([hmean[k][x] for x in s if x in hmean[k]])) / (sds[k] or 1) for k in RANKED]))
        out['distance_to_human'][model] = {'distance': float(point), 'ci95': np.quantile(draws, [.025, .975]).tolist()}
    # paired differences in per-performance |model - human| for key metrics, vs the pitch n-gram
    for model in models:
        if model == 'pitch_ngram':
            continue
        res = {}
        for key in ('bayati_colour_share', 'mean_abs_interval', 'direction_change_rate', 'longest_pitch_loop', 'longest_training_copy'):
            a = per_performance([r for r in rows if r['model'] == model and r['length'] == 32], key)
            b = per_performance([r for r in rows if r['model'] == 'pitch_ngram' and r['length'] == 32], key)
            pids = sorted(set(a) & set(b))
            if not pids:
                continue
            diffs = [np.mean([a[x] - b[x] for x in rng.choice(pids, len(pids))]) for _ in range(BOOTSTRAP)]
            res[key] = {'difference': float(np.mean([a[x] - b[x] for x in pids])), 'ci95': np.quantile(diffs, [.025, .975]).tolist()}
        out['paired_vs_pitch_ngram'][model] = res
    return out


def generation_markdown(report):
    pct = lambda v: '–' if v is None else f'{v:.1%}'
    num = lambda v: '–' if v is None else f'{v:.2f}'
    secs = lambda v: '–' if v is None else f'{v:.3f}'
    lines = ['# Direction / interval n-gram: generation comparison (validation only)', '',
             f"{report['tasks']} frozen validation tasks, seeds {report['seeds']}, decoding {report['decoding']} "
             f"(the studio 'balanced' preset for every model). Selected orders: {report['selected_orders']}. "
             'Means are averaged within each validation performance first. Symbolic proxies, not listening results.', '',
             '## 32 events (human reference available)', '',
             '| Model | up | same | mean run | dir. changes | mean |jump| | leaps ≥8va | range | distinct | loop | rare PC | PC TVD | Bayati colour | longest training copy | s/continuation |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for key, e in report['table'].items():
        if not key.endswith('@32'):
            continue
        lines.append(f"| {key[:-3]} | {pct(e['up_share'])} | {pct(e['same_share'])} | {num(e['mean_run_length'])} | "
                     f"{pct(e['direction_change_rate'])} | {num(e['mean_abs_interval'])} | {pct(e['large_leap_fraction'])} | "
                     f"{num(e['pitch_range'])} | {num(e['distinct_pitches'])} | {num(e['longest_pitch_loop'])} | "
                     f"{pct(e['rare_pitch_class_fraction'])} | {num(e['pitch_class_tvd_vs_training'])} | {pct(e['bayati_colour_share'])} | "
                     f"{num(e['longest_training_copy'])} | {secs(e['seconds'])} |")
    lines += ['', '## Closeness to human continuations (32 events)', '',
              '| Model | standardized distance to human (95% CI) | jump-histogram TVD | duration TVD |', '|---|---|---|---|']
    for model, d in sorted(report['distance_to_human'].items(), key=lambda kv: kv[1]['distance']):
        t = report['interval_tvd'][model]
        lines.append(f"| {model} | {d['distance']:.3f} [{d['ci95'][0]:.3f}, {d['ci95'][1]:.3f}] | {t['tvd']:.3f} | {t['duration_tvd']:.3f} |")
    lines += ['', '## 64 events (no human reference; drift check)', '',
              '| Model | range | abs register drift | Bayati colour | loop | longest training copy |', '|---|---|---|---|---|---|']
    for key, e in report['table'].items():
        if key.endswith('@64'):
            lines.append(f"| {key[:-3]} | {num(e['pitch_range'])} | {num(e['abs_register_drift'])} | {pct(e['bayati_colour_share'])} | "
                         f"{num(e['longest_pitch_loop'])} | {num(e['longest_training_copy'])} |")
    lines += ['', '## Paired differences vs pitch n-gram (32 events, performance bootstrap 95% CI)', '']
    for model, res in report['paired_vs_pitch_ngram'].items():
        parts = [f"{k}: {v['difference']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in res.items()]
        lines.append(f"- **{model}**: " + '; '.join(parts))
    lines.append('')
    return '\n'.join(lines)


def generation_figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    models = ['human', 'pitch_ngram', 'direction_ngram', 'interval_ngram', 'pitch_x_interval', 'lstm_v1', 'lstm_v2', 'lstm_v2']
    bins = list(range(-13, 14))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    human = Counter(max(-13, min(13, i)) for r in rows if r['model'] == 'human' for i in r['intervals'])
    hn = np.array([human.get(b, 0) for b in bins], float) / sum(human.values())
    for ax, model in zip(axes.flat, models[:7]):
        c = Counter(max(-13, min(13, i)) for r in rows if r['model'] == model and r['length'] == 32 for i in r['intervals'])
        if not c:
            continue
        y = np.array([c.get(b, 0) for b in bins], float) / sum(c.values())
        ax.bar(bins, y, color='#264653' if model != 'human' else '#999', alpha=.75, width=.85)
        ax.step(bins, hn, where='mid', color='black', lw=1.2)
        ax.set_title(f"{model}  (TVD {M.total_variation(c, human):.3f})" if model != 'human' else 'human', fontsize=10)
        ax.set_xlabel('jump (semitones; outer bins ≥ ±13)')
    fig.suptitle('Signed-interval histograms of 32-event validation continuations (black line = human)')
    fig.tight_layout()
    fig.savefig(out / 'fig_generation_intervals.png', dpi=150)
    plt.close(fig)


def product_step(output, selection_dir):
    """Teacher-forced common metrics for the product scorers, paired against pitch n-gram and LSTM v1."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    data = N.load_dataset('.')
    validation = [p for p in data['performances'] if p['split'] == 'validation']
    spaces = {rep: MN.load(Path(selection_dir) / 'models', rep, data['vocabulary']) for rep in MN.REPRESENTATIONS}
    pitch_space = MN.MotionSpace('pitch', data['vocabulary'])
    saved = defaultdict(list)
    with (Path(selection_dir) / 'selection_rows.jsonl').open(encoding='utf-8') as h:
        for line in h:
            r = json.loads(line)
            saved[r['model']].append(r)
    rng = np.random.default_rng(42)
    report = {'products': {}, 'test_set_used': False}
    for label, reps in PRODUCTS.items():
        factory = lambda m, reps=reps: MN.ProductScorer([MN.MotionScorer(spaces[r][0], spaces[r][1][m], m) for r in reps])
        rows = MN.evaluate_scorer(factory, pitch_space, validation)
        entry = {'experts': list(reps), **scoped(rows), 'paired': {}}
        for ref in ('pitch', 'lstm_v1', 'lstm_v2'):
            entry['paired'][ref] = {k: paired_bootstrap(rows, saved[ref], k, rng)
                                    for k in ('nll', 'pitch_nll', 'pitch_correct', 'direction_correct')}
        report['products'][label] = entry
        print(label, round(entry['all']['bits_per_event'], 4), round(entry['all']['pitch_bits_per_note'], 4), flush=True)
    (out / 'products.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    lines = ['# Product-of-experts n-grams (validation, teacher-forced, common 374-event space)', '',
             '| Model | bits/event | pitch bits/note | pitch top-1 | direction top-1 | Bayati pitch bits | Rast pitch bits |', '|---|---|---|---|---|---|---|']
    for label, e in report['products'].items():
        a = e['all']
        lines.append(f"| {label} | {a['bits_per_event']:.4f} | {a['pitch_bits_per_note']:.4f} | {a['pitch_top1']:.1%} | "
                     f"{a['direction_top1']:.1%} | {e['Bayati']['pitch_bits_per_note']:.3f} | {e['Rast']['pitch_bits_per_note']:.3f} |")
    lines += ['', '## Paired differences (performance bootstrap 95% CI; negative nats = better)', '',
              '| Product − reference | Δ nats/event | Δ pitch nats/note | Δ pitch top-1 | Δ direction top-1 |', '|---|---|---|---|---|']
    for label, e in report['products'].items():
        for ref, c in e['paired'].items():
            f = lambda k, pct=False: (f"{c[k]['difference']:+.1%} [{c[k]['ci95'][0]:+.1%}, {c[k]['ci95'][1]:+.1%}]" if pct else
                                      f"{c[k]['difference']:+.4f} [{c[k]['ci95'][0]:+.4f}, {c[k]['ci95'][1]:+.4f}]")
            lines.append(f"| {label} − {ref} | {f('nll')} | {f('pitch_nll')} | {f('pitch_correct', True)} | {f('direction_correct', True)} |")
    (out / 'PRODUCTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('step', choices=('select', 'generate', 'product'))
    parser.add_argument('--output', default=None)
    parser.add_argument('--selection', default=str(OUT / 'selection'))
    args = parser.parse_args()
    if args.step == 'select':
        select(args.output or OUT / 'selection')
    elif args.step == 'product':
        product_step(args.output or OUT / 'products', args.selection)
    else:
        generate(args.output or OUT / 'generation', args.selection)


if __name__ == '__main__':
    main()
