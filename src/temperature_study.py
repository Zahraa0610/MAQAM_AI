"""Temperature sweep: quantify note-to-note jumps to find an acceptable sampling temperature.

For every frozen VALIDATION task (never the test set) the LSTM continues the prompt at a
fixed grid of temperatures, with the same per-task random streams for every temperature,
so differences come from temperature alone. Each continuation is reduced to its signed
melodic intervals (semitones between consecutive notes, the first one measured from the
last prompt note; rests are skipped). We then compare:

* the interval histogram at each temperature with the human reference continuations
  of the same tasks (total variation distance, TVD: 0 = identical, 1 = disjoint), and
* the two failure modes: too LOW a temperature gives repeated notes and short loops,
  too HIGH a temperature gives large leaps (>= 1 octave).

"Acceptable" is defined before looking at results: a temperature is acceptable when its
interval TVD to the human histogram is no larger than the 95th percentile of the TVD
between a bootstrap resample of the human performances and the full human histogram
(i.e. the model differs from humans no more than humans differ from each other).
These are symbolic proxies, not listening evidence.

Run from the repository root:
    python -m src.temperature_study
    python -m src.temperature_study --checkpoint models/lstm_v2/lstm_v2_long/best.pt --output models/temperature_study_v2
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from src import generation as G
from src import musical_metrics as M
from src import ngram as N
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.lstm_model import load_checkpoint

TEMPERATURES = (0.2, 0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.4, 1.6, 2.0)  # app range is 0.1-2.0
SEEDS = (42, 43, 44)
LENGTH = 32                 # frozen human references stop at 32 events
CLIP = 12                   # histogram bins -12..+12; larger jumps go into the two outer bins
BOOTSTRAP = 1000
GROUPS = ('All',) + P.MAQAMS


def intervals(prompt_tokens, tokens):
    """Signed semitone jumps between consecutive notes, starting from the last prompt note."""
    path = M.note_offsets(prompt_tokens)[-1:] + M.note_offsets(tokens)
    return [b - a for a, b in zip(path, path[1:])]


def binned(values):
    return Counter(int(np.clip(v, -CLIP - 1, CLIP + 1)) for v in values)


def load_inputs(root, checkpoint):
    out = root / P.OUTPUT_DIR
    manifest = json.loads((out / 'artifact_manifest.json').read_text(encoding='utf-8'))
    for name in ('performances.jsonl', 'vocabulary.json'):
        if T.sha256((out / name).read_bytes()) != manifest[name]:
            raise RuntimeError(f'{name} differs from the frozen export')
    vocabulary = json.loads((out / 'vocabulary.json').read_text(encoding='utf-8'))
    vocab_sha = T.sha256((out / 'vocabulary.json').read_bytes())
    performances = [json.loads(line) for line in (out / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
    tasks = [t for t in json.loads((root / P.CONFIG_DIR / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks']
             if t['split'] == 'validation']
    model, metadata = load_checkpoint(root / checkpoint, expected_vocabulary_sha256=vocab_sha)
    if metadata.get('test_set_used'):
        raise RuntimeError('Checkpoint reports test-set use')
    return {'vocabulary': vocabulary, 'model': model, 'tasks': tasks,
            'validation': {p['performance_id']: p for p in performances if p['split'] == 'validation'},
            'profiles': M.pitch_class_profiles([p for p in performances if p['split'] == 'train'])}


def generate_rows(inputs):
    vocab = inputs['vocabulary']['token_to_id']
    id_to_token = {i: t for t, i in vocab.items()}
    rows, started = [], time.perf_counter()
    tasks = sorted(inputs['tasks'], key=lambda t: t['task_id'])
    for number, task in enumerate(tasks, 1):
        if number % 10 == 0:
            print(f'{number}/{len(tasks)} tasks, {time.perf_counter() - started:.0f}s', flush=True)
        p = inputs['validation'][task['performance_id']]
        prompt_ids = p['token_ids'][task['prompt_start']:task['cut']]
        prompt = p['tokens'][task['prompt_start']:task['cut']]
        base = {'task_id': task['task_id'], 'performance_id': p['performance_id'], 'maqam': p['maqam']}
        reference = p['tokens'][task['cut']:task['cut'] + LENGTH]
        rows.append({**base, 'temperature': 'human', 'seed': None, 'intervals': intervals(prompt, reference),
                     **M.continuation_metrics(prompt, reference, p['maqam'], inputs['profiles'])})
        scorer = G.LSTMScorer(inputs['model'], p['maqam'])
        for seed in SEEDS:
            for temperature in TEMPERATURES:
                rng = N.task_rng(seed, f"{task['task_id']}:{LENGTH}")  # same stream for every temperature
                g = G.generate(scorer, prompt_ids, LENGTH, vocab, rng, G.DecodingConfig(temperature=temperature))
                tokens = [id_to_token[i] for i in g['ids']]
                rows.append({**base, 'temperature': temperature, 'seed': seed, 'tokens': tokens,
                             'intervals': intervals(prompt, tokens),
                             **M.continuation_metrics(prompt, tokens, p['maqam'], inputs['profiles'])})
    return rows, time.perf_counter() - started


def per_performance_hist(rows):
    by = defaultdict(Counter)
    for r in rows:
        by[r['performance_id']].update(binned(r['intervals']))
    return by


def pooled(hists, pids):
    total = Counter()
    for pid in pids:
        total.update(hists[pid])
    return total


def jump_stats(counts):
    n = sum(counts.values())
    if not n:
        return {}
    share = lambda f: sum(c for k, c in counts.items() if f(k)) / n
    return {'repeat_share': share(lambda k: k == 0), 'step_share': share(lambda k: 1 <= abs(k) <= 2),
            'skip_share': share(lambda k: 3 <= abs(k) <= 7), 'leap_share': share(lambda k: 8 <= abs(k) <= 11),
            'octave_plus_share': share(lambda k: abs(k) >= 12),
            'mean_abs_jump': sum(abs(k) * c for k, c in counts.items()) / n}


def analyse(rows):
    rng = np.random.default_rng(42)
    result = {}
    for group in GROUPS:
        sel = [r for r in rows if group == 'All' or r['maqam'] == group]
        human_rows = [r for r in sel if r['temperature'] == 'human']
        human = per_performance_hist(human_rows)
        pids = sorted(human)
        human_all = pooled(human, pids)
        # Human-vs-human noise floor: resample performances, compare with the full human histogram.
        floor = [M.total_variation(pooled(human, rng.choice(pids, len(pids))), human_all) for _ in range(BOOTSTRAP)]
        threshold = float(np.quantile(floor, .95))
        entries = []
        for temperature in TEMPERATURES:
            gen_rows = [r for r in sel if r['temperature'] == temperature]
            gen = per_performance_hist(gen_rows)
            gen_all = pooled(gen, pids)
            draws = []
            for _ in range(BOOTSTRAP):  # paired: the same resampled performances for model and human
                sample = rng.choice(pids, len(pids))
                draws.append(M.total_variation(pooled(gen, sample), pooled(human, sample)))
            tvd = M.total_variation(gen_all, human_all)
            entries.append({'temperature': temperature, 'tvd_vs_human': tvd,
                            'tvd_bootstrap_95': np.quantile(draws, [.025, .975]).tolist(),
                            'acceptable': tvd <= threshold,
                            'longest_pitch_loop': float(np.mean([r['longest_pitch_loop'] for r in gen_rows])),
                            'repeated_pitch_4gram': float(np.mean([r['repeated_pitch_4gram'] for r in gen_rows])),
                            'distinct_pitches': float(np.mean([r['distinct_pitches'] for r in gen_rows])),
                            'histogram': {str(k): v for k, v in sorted(gen_all.items())},
                            **jump_stats(gen_all)})
        accepted = [e['temperature'] for e in entries if e['acceptable']]
        best = min(entries, key=lambda e: e['tvd_vs_human'])
        result[group] = {'performances': len(pids), 'human_noise_floor_95': threshold,
                         'human': {'histogram': {str(k): v for k, v in sorted(human_all.items())},
                                   'longest_pitch_loop': float(np.mean([r['longest_pitch_loop'] for r in human_rows])),
                                   'repeated_pitch_4gram': float(np.mean([r['repeated_pitch_4gram'] for r in human_rows])),
                                   'distinct_pitches': float(np.mean([r['distinct_pitches'] for r in human_rows])),
                                   **jump_stats(human_all)},
                         'temperatures': entries, 'best_temperature': best['temperature'],
                         'acceptable_temperatures': accepted,
                         'acceptable_band': [min(accepted), max(accepted)] if accepted else None}
    return result


def figures(report, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    bins = list(range(-CLIP - 1, CLIP + 2))
    labels = [f'≤{-CLIP - 1}' if b == -CLIP - 1 else f'≥{CLIP + 1}' if b == CLIP + 1 else str(b) for b in bins]
    norm = lambda h: np.array([h.get(str(b), 0) for b in bins], float) / max(1, sum(h.values()))
    groups = report['groups']

    # 1. Histogram grid, all maqamat pooled.
    data = groups['All']
    temps = [e for e in data['temperatures'] if e['temperature'] in (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 2.0)]
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), sharex=True, sharey=True)
    human = norm(data['human']['histogram'])
    for ax, e in zip(axes.flat, temps):
        colour = '#2a9d8f' if e['acceptable'] else '#c0392b'
        ax.bar(bins, norm(e['histogram']), color=colour, alpha=.75, width=.85, label=f"model T={e['temperature']}")
        ax.step(bins, human, where='mid', color='black', lw=1.3, label='human')
        ax.set_title(f"T = {e['temperature']}   TVD = {e['tvd_vs_human']:.3f}" + ('  ✓' if e['acceptable'] else ''),
                     color=colour, fontsize=10)
        ax.legend(fontsize=7, loc='upper right', frameon=False)
    for ax in axes[-1]:
        ax.set_xticks(bins[::2], labels[::2], fontsize=7)
        ax.set_xlabel('jump between consecutive notes (semitones)')
    for ax in axes[:, 0]:
        ax.set_ylabel('share of jumps')
    fig.suptitle('Jump histograms by sampling temperature vs human continuations (LSTM, validation, 32 events)\n'
                 f"green = within human-to-human variation (TVD ≤ {data['human_noise_floor_95']:.3f})", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fig1_jump_histograms.png', dpi=150)
    plt.close(fig)

    # 2. U-curve of distance to human, with the acceptable band.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for group, style in zip(GROUPS, ('-o', '--s', ':^')):
        g = groups[group]
        x = [e['temperature'] for e in g['temperatures']]
        y = [e['tvd_vs_human'] for e in g['temperatures']]
        lo = [e['tvd_bootstrap_95'][0] for e in g['temperatures']]
        hi = [e['tvd_bootstrap_95'][1] for e in g['temperatures']]
        line, = ax.plot(x, y, style, label=group)
        if group == 'All':
            ax.fill_between(x, lo, hi, color=line.get_color(), alpha=.15)
            ax.axhline(g['human_noise_floor_95'], color='grey', ls='--', lw=1)
            ax.text(x[-1], g['human_noise_floor_95'], ' human-to-human\n variation (95%)', fontsize=8,
                    va='bottom', ha='right', color='grey')
            if g['acceptable_band']:
                ax.axvspan(*g['acceptable_band'], color='#2a9d8f', alpha=.12, label='acceptable band (All)')
    ax.set(xlabel='sampling temperature', ylabel='TVD of jump histogram vs human',
           title='How far the generated jumps are from human jumps')
    ax.text(.02, .97, '← too low: repeats & loops', transform=ax.transAxes, fontsize=8, va='top')
    ax.text(.98, .97, 'too high: big leaps →', transform=ax.transAxes, fontsize=8, va='top', ha='right')
    ax.legend(fontsize=8, loc='upper center')
    fig.tight_layout()
    fig.savefig(out / 'fig2_distance_vs_temperature.png', dpi=150)
    plt.close(fig)

    # 3. The two failure modes, each against its human level.
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    specs = (('repeat_share', 'share of repeated notes (jump = 0)'),
             ('octave_plus_share', 'share of jumps ≥ 1 octave'),
             ('longest_pitch_loop', 'longest repeated motif (count)'))
    x = [e['temperature'] for e in data['temperatures']]
    for ax, (key, title) in zip(axes, specs):
        ax.plot(x, [e[key] for e in data['temperatures']], '-o', color='#264653', label='model')
        ax.axhline(data['human'][key], color='black', ls='--', lw=1, label='human')
        if data['acceptable_band']:
            ax.axvspan(*data['acceptable_band'], color='#2a9d8f', alpha=.12)
        ax.set(title=title, xlabel='sampling temperature')
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle('Failure modes: low temperature loops small steps, high temperature leaps', fontsize=11)
    fig.tight_layout()
    fig.savefig(out / 'fig3_failure_modes.png', dpi=150)
    plt.close(fig)


def markdown(report):
    lines = ['# Temperature study: jumps between consecutive notes (validation only)', '',
             f"Checkpoint `{report['checkpoint']}`; {report['validation_tasks']} frozen validation tasks, "
             f"seeds {report['seeds']}, {report['length']} events, temperatures {report['temperatures']}. "
             'Test set not used.', '',
             '**Rule (fixed before results):** a temperature is *acceptable* when the total variation distance '
             'between its jump histogram and the human one is at most the 95th percentile of human-to-human '
             'bootstrap variation. Symbolic proxy only — not a listening result.', '']
    for group, g in report['groups'].items():
        band = f"{g['acceptable_band'][0]}–{g['acceptable_band'][1]}" if g['acceptable_band'] else 'none'
        lines += [f'## {group} ({g["performances"]} performances)', '',
                  f"Best temperature: **{g['best_temperature']}**. Acceptable band: **{band}** "
                  f"(threshold TVD ≤ {g['human_noise_floor_95']:.3f}).", '',
                  '| T | TVD vs human (95% CI) | repeats | steps 1–2 | skips 3–7 | leaps 8–11 | ≥ octave | mean abs jump | longest loop | OK |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        h = g['human']
        lines.append(f"| human | – | {h['repeat_share']:.1%} | {h['step_share']:.1%} | {h['skip_share']:.1%} | "
                     f"{h['leap_share']:.1%} | {h['octave_plus_share']:.1%} | {h['mean_abs_jump']:.2f} | "
                     f"{h['longest_pitch_loop']:.2f} | |")
        for e in g['temperatures']:
            lo, hi = e['tvd_bootstrap_95']
            lines.append(f"| {e['temperature']} | {e['tvd_vs_human']:.3f} ({lo:.3f}–{hi:.3f}) | {e['repeat_share']:.1%} | "
                         f"{e['step_share']:.1%} | {e['skip_share']:.1%} | {e['leap_share']:.1%} | "
                         f"{e['octave_plus_share']:.1%} | {e['mean_abs_jump']:.2f} | {e['longest_pitch_loop']:.2f} | "
                         f"{'✓' if e['acceptable'] else ''} |")
        lines.append('')
    lines += ['Figures: `fig1_jump_histograms.png`, `fig2_distance_vs_temperature.png`, `fig3_failure_modes.png`.', '']
    return '\n'.join(lines)


def run(root='.', checkpoint='models/lstm_v1/best.pt', output='models/temperature_study_v1'):
    root = Path(root).resolve()
    out = root / output
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    inputs = load_inputs(root, checkpoint)
    rows, seconds = generate_rows(inputs)
    with (out / 'records.jsonl').open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + '\n')
    report = {'checkpoint': checkpoint, 'temperatures': list(TEMPERATURES), 'seeds': list(SEEDS), 'length': LENGTH,
              'validation_tasks': len(inputs['tasks']), 'generation_seconds': seconds, 'test_set_used': False,
              'groups': analyse(rows)}
    (out / 'summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (out / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    figures(report, out)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--checkpoint', default='models/lstm_v1/best.pt')
    parser.add_argument('--output', default='models/temperature_study_v1')
    args = parser.parse_args()
    report = run(checkpoint=args.checkpoint, output=args.output)
    for group, g in report['groups'].items():
        print(f"{group}: best T={g['best_temperature']}, acceptable band={g['acceptable_band']}")


if __name__ == '__main__':
    main()
