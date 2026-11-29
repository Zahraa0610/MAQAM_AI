"""Professor-facing summary of the fine-tuning comparison: one table and three figures (validation only).

    python -m src.v3.finetune_figures            # reads models/v3/finetune_comparison/comparison.json

Writes SUMMARY.md, fig1_bayati_colour_by_position.png, fig2_effect_intervals.png, fig3_temperature.png into the
same folder. Colours: validated categorical slots (dataviz reference palette); human = neutral reference ink;
seed-43 runs share their pair's hue with dashed lines; every series also has its own marker.
"""

import argparse
import json
from pathlib import Path

import numpy as np

FOLDER = Path('models/v3/finetune_comparison')
LABELS = {'human': 'Human', 'original': 'A  original v3', 'teacher_forcing': 'B  teacher forcing (s42)',
          'scheduled_sampling': 'C  scheduled sampling (s42)', 'teacher_forcing_s43': 'B  teacher forcing (s43)',
          'scheduled_sampling_s43': 'C  scheduled sampling (s43)'}
STYLE = {'human': ('#3a3a3a', '-', 's'), 'original': ('#257de0', '-', 'o'), 'teacher_forcing': ('#f47230', '-', '^'),
         'scheduled_sampling': ('#00b894', '-', 'D'), 'teacher_forcing_s43': ('#f47230', '--', '^'),
         'scheduled_sampling_s43': ('#00b894', '--', 'D')}
ORDER = ['human', 'original', 'teacher_forcing', 'scheduled_sampling', 'teacher_forcing_s43', 'scheduled_sampling_s43']


def entry(report, system, maqam, stretch, temperature, length):
    for e in report['table']:
        if (e['system'], e['maqam'], e['stretch'], e['length']) == (system, maqam, stretch, length) and \
                (system == 'human' or e['temperature'] == temperature):
            return e
    return None


def tidy(ax):
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.grid(axis='y', alpha=0.2)


def summary_table(report):
    systems = [s for s in ORDER if s == 'human' or s in report['models']]
    head = ('| System | pitch bits/note (Bayati) | Bayati colour, events 33–64 | Rast PC distance to training | '
            '4-gram repetition | longest loop | leaps ≥ 12 | outside prompt register | register drift, 2nd half | '
            'pace error 2× | pace corr. 2× |')
    lines = [head, '|---|' + '---:|' * 10]
    for s in systems:
        b, r = entry(report, s, 'Bayati', 1.0, 1.0, 64), entry(report, s, 'Rast', 1.0, 1.0, 64)
        a = entry(report, s, 'all', 1.0, 1.0, 64)
        p = entry(report, s, 'all', 2.0, 1.0, 32)
        tf = report['teacher_forced'].get(s)
        pitch = f"{tf['all']['pitch_bits_per_note']:.3f} ({tf['maqam/Bayati']['pitch_bits_per_note']:.3f})" if tf else '–'
        pace = '0' if s == 'human' else f"{p['log_density_error']:.3f}"
        lines.append(f"| {LABELS[s]} | {pitch} | {100 * b['characteristic_share_late']:.1f}% | {r['pc_tvd_training']:.3f} | "
                     f"{100 * a['repeated_pitch_4gram']:.1f}% | {a['longest_pitch_loop']:.2f} | {100 * a['large_leap_fraction']:.1f}% | "
                     f"{100 * a['outside_prompt_register']:.1f}% | {a['abs_register_drift_late']:.2f} | {pace} | {p['pace_corr']:.2f} |")
    return lines


def figure_positions(report, out, plt):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, temperature in zip(axes, (0.7, 1.0, 1.3)):
        prof = report['positions'][f'Bayati@{temperature}']
        for s in ORDER:
            if s not in prof:
                continue
            colour, dash, marker = STYLE[s]
            bins = [b for b in prof[s] if b != 'prompt']
            ax.plot([int(b.split('_')[0]) + 3.5 for b in bins], [100 * prof[s][b] for b in bins], color=colour, ls=dash,
                    marker=marker, lw=2, ms=5, label=LABELS[s])
        ax.axhline(100 * prof['original']['prompt'], color='#9c9c9c', lw=1, ls=':')
        ax.text(64, 100 * prof['original']['prompt'] + 0.3, 'prompt level', ha='right', va='bottom', fontsize=7, color='#6b6b6b')
        ax.set(title=f'T = {temperature}' + (' (human shown for reference)' if temperature != 1.0 else ''),
               xlabel='continuation event (8-event bins)')
        tidy(ax)
    axes[0].set_ylabel('Bayati colour notes (+1, +4, +6, +11), % of notes')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle('Do the Bayati colours survive 64 events of free generation? (106 validation prompts, 3 seeds)', fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out / 'fig1_bayati_colour_by_position.png', dpi=160)
    plt.close(fig)


def figure_effects(report, out, plt):
    wanted = [('teacher_forcing - original', 'B − A: extra training alone (s42)'),
              ('scheduled_sampling - original', 'C − A: scheduled sampling vs original (s42)'),
              ('scheduled_sampling - teacher_forcing', 'C − B: scheduled sampling effect (s42)'),
              ('scheduled_sampling_s43 - teacher_forcing_s43', 'C − B: scheduled sampling effect (s43)')]
    metrics = [('characteristic_share_late', 'Colour notes, 2nd half (pp)', 100),
               ('longest_pitch_loop', 'Longest loop (repeats)', 1),
               ('outside_prompt_register', 'Outside prompt register (pp)', 100)]
    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 3.6), sharey=True)
    for ax, (metric, title, scale) in zip(axes, metrics):
        y = 0
        ticks, names = [], []
        for comparison, label in wanted:
            for maqam, marker in (('Bayati', 'o'), ('Rast', 's')):
                d = next((d['value'] for d in report['differences'] if d['comparison'] == comparison and d['maqam'] == maqam
                          and d['metric'] == metric), None)
                if d is None:
                    continue
                colour = '#00b894' if comparison.startswith('scheduled_sampling - teacher') or 's43' in comparison else \
                    '#f47230' if comparison.startswith('teacher') else '#257de0'
                ax.plot([scale * d['low'], scale * d['high']], [y, y], color=colour, lw=2)
                ax.plot(scale * d['mean'], y, marker=marker, color=colour, ms=6, mec='white', mew=1)
                ticks.append(y)
                names.append(f'{label} — {maqam}')
                y -= 1
            y -= 0.6
        ax.axvline(0, color='#6b6b6b', lw=1)
        ax.set(title=title)
        ax.set_yticks(ticks, names, fontsize=7)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle('Paired differences with 95% bootstrap intervals over validation performances (1×, T = 1.0, 64 events). '
                 'Circles Bayati, squares Rast.', fontsize=10)
    fig.tight_layout()
    fig.savefig(out / 'fig2_effect_intervals.png', dpi=160)
    plt.close(fig)


def figure_temperature(report, out, plt):
    panels = [('Bayati', 'characteristic_share_late', 'Bayati colour, events 33–64 (%)', 100),
              ('all', 'longest_pitch_loop', 'Longest pitch loop (repeats)', 1),
              ('Rast', 'characteristic_share', 'Rast foreign notes (+1, +3, +6, +8) (%)', 100),
              ('all', 'outside_prompt_register', 'Outside prompt register (%)', 100)]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    temps = (0.7, 1.0, 1.3)
    for ax, (maqam, metric, title, scale) in zip(axes, panels):
        human = entry(report, 'human', maqam, 1.0, None, 64)
        ax.axhline(scale * human[metric], color='#3a3a3a', lw=1.2, ls=':', label='Human')
        for s in ORDER[1:]:
            if s not in report['models']:
                continue
            colour, dash, marker = STYLE[s]
            ax.plot(temps, [scale * entry(report, s, maqam, 1.0, t, 64)[metric] for t in temps], color=colour, ls=dash,
                    marker=marker, lw=2, ms=5, label=LABELS[s])
        ax.set(title=title, xlabel='sampling temperature', xticks=temps)
        tidy(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=8, frameon=False)
    fig.suptitle('Robustness to sampling temperature (64 events, prompts at 1×; dotted line = human)', fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(out / 'fig3_temperature.png', dpi=160)
    plt.close(fig)


def run(folder=FOLDER):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder = Path(folder)
    report = json.loads((folder / 'comparison.json').read_text(encoding='utf-8'))
    figure_positions(report, folder, plt)
    figure_effects(report, folder, plt)
    figure_temperature(report, folder, plt)
    lines = ['# Scheduled-sampling fine-tuning: summary table (validation only)', '',
             '1× prompts, T = 1.0, 64-event continuations, 106 frozen validation prompts × 3 seeds, equal-performance means; '
             'pace columns use 2× slower prompts and 32 events. Pitch bits/note is teacher-forced (lower = better prediction, '
             'not better music). Human row = what the musicians played.', ''] + summary_table(report)
    (folder / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return [str(folder / f) for f in ('SUMMARY.md', 'fig1_bayati_colour_by_position.png', 'fig2_effect_intervals.png',
                                      'fig3_temperature.png')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', default=str(FOLDER))
    print('\n'.join(run(parser.parse_args().folder)))
