"""Figures for docs/archive/MAQAM_AI_PROJECT_STATUS.tex, computed from saved validation artifacts only.

Reads models/v3/<run>/history.json, report.json, evaluation/generation_records.jsonl and
models/v3/comparison_round2/round2_checks.json. Never trains, never loads test data.
Writes docs/figures/*.pdf and docs/figures/figure_data.json (the exact numbers plotted).

    python -m src.v3.report_figures
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from src.v3 import bayati_diagnostics as BD  # noqa: E402

OUT = Path('docs/figures')
V3 = Path('models/v3')
FAMILIES = {'v3_main': ['v3_main', 'v3_main_s43'],
            'v3_modulation': ['v3_modulation_s42', 'v3_modulation_s43'],
            'v3_stretch_moderate': ['v3_stretch_moderate_s42', 'v3_stretch_moderate_s43']}
# Validated categorical slots 1-3 (dataviz reference palette, all-pairs CVD-safe); references in neutral ink.
COLOR = {'v3_main': '#2a78d6', 'v3_modulation': '#eb6834', 'v3_stretch_moderate': '#1baf7a'}
HUMAN, V1, GRID, MUTED = '#0b0b0b', '#8a8986', '#e4e3df', '#52514e'
SEED_STYLE = ['-', '--']  # first listed run (seed 42) solid, second (seed 43) dashed


def style(ax):
    ax.grid(axis='y', color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def seed_label(run):
    return 'seed 43' if run.endswith('s43') else 'seed 42'


def curves(data):
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    rows = {}
    for family, runs in FAMILIES.items():
        for i, run in enumerate(runs):
            history = json.loads((V3 / run / 'history.json').read_text(encoding='utf-8'))
            epochs = [h['epoch'] for h in history]
            bits = [h['validation']['all']['bits_per_event'] for h in history]
            rows[run] = {'epoch': epochs, 'validation_bits_per_event': bits}
            ax.plot(epochs, bits, SEED_STYLE[i], color=COLOR[family], linewidth=1.6,
                    label=f'{family} ({seed_label(run)})')
            best = min(range(len(bits)), key=bits.__getitem__)
            ax.plot(epochs[best], bits[best], 'o', color=COLOR[family], markersize=5,
                    markeredgecolor='white', markeredgewidth=1)
    ax.set_ylim(4.7, 5.3)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_xlabel('Epoch (100 steps each)', fontsize=9, color=MUTED)
    ax.set_ylabel('Validation bits/event', fontsize=9, color=MUTED)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=2, loc='upper right')
    fig.tight_layout()
    fig.savefig(OUT / 'v3_validation_curves.pdf')
    plt.close(fig)
    data['validation_curves'] = rows


def fade(data):
    BD.V3_RUNS = tuple(r for runs in FAMILIES.values() for r in runs)  # read-only reuse of the saved records
    profile = BD.position_profile()
    parts = ['prompt', '0-8', '8-16', '16-24', '24-32']
    labels = ['prompt', '1–8', '9–16', '17–24', '25–32']
    x = range(len(parts))
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    series = {}
    for name, color, ls in (('human', HUMAN, '-'), ('lstm_v1', V1, '-')):
        y = [100 * profile[f'{name}|Bayati'][p] for p in parts]
        series[name] = y
        ax.plot(x, y, ls, color=color, linewidth=2.2 if name == 'human' else 1.6, marker='o', markersize=4)
        ax.annotate('musician' if name == 'human' else 'LSTM v1', (x[-1], y[-1]), xytext=(6, 0),
                    textcoords='offset points', fontsize=7.5, color=MUTED, va='center')
    for family, runs in FAMILIES.items():
        for i, run in enumerate(runs):
            y = [100 * profile[f'{run}|Bayati'][p] for p in parts]
            series[run] = y
            ax.plot(x, y, SEED_STYLE[i], color=COLOR[family], linewidth=1.5, marker='o', markersize=3.5,
                    label=f'{family} ({seed_label(run)})')
    ax.set_xticks(list(x), labels)
    ax.set_xlabel('Position (prompt, then continuation events)', fontsize=9, color=MUTED)
    ax.set_ylabel('Bayati less-common pitch classes (% of notes)', fontsize=8.5, color=MUTED)
    ax.set_ylim(0, 18)
    style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    fig.savefig(OUT / 'bayati_modulation_by_position.pdf')
    plt.close(fig)
    data['bayati_less_common_by_position_percent'] = {'positions': labels, 'series': series,
                                                      'note': 'Real-tempo prompts, seeds 42 and 43 pooled, 106 validation tasks'}


def round2(data):
    checks = json.loads((V3 / 'comparison_round2' / 'round2_checks.json').read_text(encoding='utf-8'))
    stats = checks['stats']
    order = [r for runs in FAMILIES.values() for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
    panels = [('pitch_bits', 'Pitch bits/note (lower is better)', 1.942, None),
              ('late_modulation_bayati', 'Late Bayati less-common share, %', 5.0, 14.0)]
    for ax, (key, title, v1, human) in zip(axes, panels):
        for j, run in enumerate(order):
            family = next(f for f, rs in FAMILIES.items() if run in rs)
            value = stats[run][key] * (100 if key.startswith('late') else 1)
            ax.plot(value, j, 'o' if run.endswith(('s42', 'main')) else 's', color=COLOR[family], markersize=7,
                    markeredgecolor='white', markeredgewidth=1)
            ax.annotate(f'{value:.3f}' if key == 'pitch_bits' else f'{value:.1f}', (value, j), xytext=(7, 0),
                        textcoords='offset points', fontsize=7, color=MUTED, va='center')
        ax.axvline(v1, color=V1, linewidth=1.2, linestyle=':')
        ax.annotate('LSTM v1', (v1, len(order) - 0.4), fontsize=7, color=MUTED, ha='center')
        if human is not None:
            ax.axvline(human, color=HUMAN, linewidth=1.2, linestyle=':')
            ax.annotate('musician', (human, len(order) - 0.4), fontsize=7, color=MUTED, ha='center')
        ax.set_title(title, fontsize=8.5, color=MUTED)
        style(ax)
        ax.grid(axis='x', color=GRID, linewidth=0.8)
        ax.grid(axis='y', visible=False)
    axes[0].set_xlim(1.74, 1.96)
    axes[1].set_xlim(0, 16)
    axes[0].set_yticks(range(len(order)), order, fontsize=7.5)
    axes[0].set_ylim(-0.6, len(order) - 0.1)
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(OUT / 'round2_dotplot.pdf')
    plt.close(fig)
    data['round2'] = {r: stats[r] for r in order}


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {'test_set_used': False}
    curves(data)
    fade(data)
    round2(data)
    (OUT / 'figure_data.json').write_text(json.dumps(data, indent=1), encoding='utf-8')
    return data


if __name__ == '__main__':
    d = run()
    for run_name, y in d['bayati_less_common_by_position_percent']['series'].items():
        print(f'{run_name:26s}', ' '.join(f'{v:5.1f}' for v in y))
