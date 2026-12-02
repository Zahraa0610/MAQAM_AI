"""Gate decision and the final A-E comparison on identical held-out notes.

    python -m src.audio_microtonality.report            (prints decision + comparison, writes figures)
"""

import json
from collections import defaultdict

import numpy as np

from src.audio_microtonality import degree_study as DS
from src.audio_microtonality import sources as S

FIG = DS.FIG_DIR


def _load(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def decide():
    """Apply configs/audio_microtonality/go_no_go_v1.json to the saved results."""
    summ = _load(DS.OUT_DIR / 'summary.json')
    stim = _load(S.OUT / 'matched' / 'mocap_full_stimulus' / 'gates.json')
    d = {}
    if stim:
        best = max(stim['methods'].values(), key=lambda v: v['G2_coverage'])
        d['stimulus'] = {'G1_acoustic_like': best['G1_acoustic_like'], 'G2_coverage': round(best['G2_coverage'], 3),
                         'G3_agreement': round(best['G3_agreement'], 3), 'G3_pass': best['G3_pass'],
                         'note': 'not a Taqasim performance; no maqam label'}
    if summ:
        deg = summ['degrees']
        for name in ('Rast III (segah, half-flat)', 'Rast VII (awj, half-flat)', 'Bayati II (segah, half-flat)'):
            v = deg[name]
            maqam = name.split()[0]
            controls = [deg[f'{maqam} {c}']['median_offset'] for c in DS.CONTROLS[maqam]]
            ci = v['ci95_median']
            d[name] = {'G5_reliable_share': round(v['reliable_share'], 2), 'G5_pass': v['reliable_share'] >= 0.70,
                       'G6_groups': v['groups'], 'G6_artists': v['artists'],
                       'G6_pass': v['groups'] >= 8 and v['artists'] >= 4,
                       'G7_median': round(v['median_offset'], 1), 'G7_ci95': [round(c, 1) for c in ci],
                       'G7_pass': (ci[1] < 0 or ci[0] > 0) and abs(v['median_offset']) > 15
                       and all(abs(c) <= 15 for c in controls)}
    d['G4_tonic'] = 'Cairo: human-annotated tonics used; histogram-only estimation failed (<= 63% within 25 c) -> oud set excluded'
    d['G8_taqasim_training'] = False
    d['G8_reason'] = ('No original audio exists for any Taqasim train/validation performance; the single author '
                      'stimulus is a different performance. Needs >= 20 matched performances (G8).')
    return d


def compare(neural_name='neural_pilot', figures=False):
    """Join level-E predictions to the A-D note predictions (same notes, same order per recording)."""
    base = _load(DS.OUT_DIR / 'note_predictions.json')
    neural = _load(S.OUT / 'neural' / neural_name / 'predictions.json') or []
    cost = _load(S.OUT / 'neural' / neural_name / 'cost.json') or {}
    # Join on (recording, degree, order within degree): A-D rows are grouped by degree, E rows are in time order.
    by_key = defaultdict(list)
    for p in neural:
        by_key[(p['id'], p['degree'])].append(p)
    base_by_key = defaultdict(list)
    for p in base:
        base_by_key[(p['id'], p['degree'])].append(p)
    joined, mismatched = [], 0
    for key, rows in base_by_key.items():
        e = by_key.get(key, [])
        if len(e) != len(rows):
            mismatched += 1
            continue
        for a, b in zip(rows, e):
            if abs(a['offset_cents'] - b['offset_cents']) > 1e-6:
                raise ValueError(f'note mismatch in {key}')
            joined.append({**a, 'E': b['E']})
    methods = 'ABCDE' if joined else 'ABCD'
    rows = joined or base
    out = {'notes': len(rows), 'recording_degrees_without_E': mismatched,
           'errors': DS.error_summary(rows, methods),
           'C_minus_B': DS.paired_diff(rows, 'C', 'B'), 'D_minus_C': DS.paired_diff(rows, 'D', 'C'),
           'E_minus_C': DS.paired_diff(rows, 'E', 'C') if joined else None,
           'E_minus_D': DS.paired_diff(rows, 'E', 'D') if joined else None,
           'neural_cost': cost, 'per_degree': {}, 'per_artist': {}, 'robustness': {}}
    for key in DS.SEG_WINDOWS:
        P = [p for p in rows if (p['maqam'], p['degree']) == key]
        if P:
            out['per_degree'][f'{key[0]} {key[1]}'] = {m: round(float(np.mean([abs(p['offset_cents'] - p[m]) for p in P])), 1)
                                                       for m in methods} | {'n': len(P)}
    for a in sorted({p['artist'] for p in rows}):
        P = [p for p in rows if p['artist'] == a]
        out['per_artist'][a] = {m: round(float(np.mean([abs(p['offset_cents'] - p[m]) for p in P])), 1)
                                for m in methods} | {'n': len(P)}
    # Robustness: long, stable segments only (less pitch-estimate uncertainty)
    long_rows = [p for p in rows if p['dur'] >= 0.3]
    out['robustness']['segments_>=0.3s'] = {m: round(v['mae'], 1) for m, v in DS.error_summary(long_rows, methods).items()} \
        | {'n': len(long_rows)}
    # Direction: approach from below vs above, per method error and measured medians
    for lab, f in (('from_below', 'from_below'), ('from_above', 'from_above')):
        P = [p for p in rows if p.get(f)]
        out['robustness'][f'approached_{lab}'] = {'n': len(P), 'measured_median': round(float(np.median([p['offset_cents'] for p in P])), 1)}
    if figures:
        _figure(rows, methods, out)
    return out


def _figure(rows, methods, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    labels = {'A': 'A 12-TET', 'B': 'B rule', 'C': 'C statistical', 'D': 'D context ridge', 'E': 'E GRU cents head'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    mae = [out['errors'][m]['mae'] for m in methods]
    lo = [out['errors'][m]['mae'] - out['errors'][m]['mae_ci95'][0] for m in methods]
    hi = [out['errors'][m]['mae_ci95'][1] - out['errors'][m]['mae'] for m in methods]
    colors = {'A': '0.65', 'B': 'tab:blue', 'C': 'tab:green', 'D': 'tab:purple', 'E': 'tab:orange'}
    axes[0].bar([labels[m] for m in methods], mae, yerr=[lo, hi], color=[colors[m] for m in methods], capsize=3)
    axes[0].set_ylabel('MAE, cents (95% CI over groups)')
    axes[0].set_title(f'Half-flat notes, leave-one-artist-out (Cairo 1932, n={out["notes"]})', fontsize=9)
    axes[0].tick_params(axis='x', rotation=20)
    keys = list(out['per_degree'])
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        axes[1].bar(np.arange(len(keys)) + i * w, [out['per_degree'][k][m] for k in keys], w, label=labels[m], color=colors[m])
    axes[1].set_xticks(np.arange(len(keys)) + 0.4 - w / 2, [k.split(' (')[0] for k in keys])
    axes[1].set_ylabel('MAE (cents)')
    axes[1].legend(fontsize=7)
    axes[1].set_title('By degree', fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / 'levels_comparison.png', dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    print(json.dumps(decide(), indent=1, ensure_ascii=False))
    print(json.dumps(compare(figures=True), indent=1, ensure_ascii=False)[:5000])
