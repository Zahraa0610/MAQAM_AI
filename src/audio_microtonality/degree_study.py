"""Empirical half-flat intonation in real Rast/Bayati recordings and tuning-method comparison.

Run:  python -m src.audio_microtonality.degree_study
Out:  models/audio_microtonality/degree_study/ (private JSON/CSV)
      docs/figures/audio_microtonality/*.png (figures only; no audio or contours)

Corpus: Cairo Congress 1932 Rast/Bayati recordings WITH a human-annotated tonic (MaqamNet derived f0,
pinned commit). Performance groups merge consecutive 'Suite' tracks. Cross-validation folds are
whole artists (leave-one-artist-out), so no performer contributes to both fitting and evaluation.
Gates and decision rules: configs/audio_microtonality/go_no_go_v1.json (written before these results).

Levels compared (identical held-out targets):
  A  12-TET, 0 cents
  B  existing rule layer (src/microtonal PROVISIONAL_DIARMAQAR: Rast III -46, VII -50, Bayati II -50)
  C  data-driven statistical: mean offset per (maqam, degree) from the training artists
  D  context-aware: C + ridge regression on melodic context (approach direction, departure direction,
     log duration), fitted on training artists' note segments only
No neural model (E) is trained: there is no corpus pairing these recordings with symbolic Taqasim notes.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.audio_microtonality import degrees as G
from src.audio_microtonality import sources as S

OUT_DIR = S.OUT / 'degree_study'
FIG_DIR = S.ROOT / 'docs' / 'figures' / 'audio_microtonality'
CONFIG = S.ROOT / 'configs' / 'audio_microtonality' / 'go_no_go_v1.json'
SEED = 42
CONTROLS = {'Rast': ('II', 'IV', 'V'), 'Bayati': ('III', 'IV', 'V')}
# Note-segment windows (cents above tonic, octave-wrapped) for the half-flat degrees.
SEG_WINDOWS = {('Rast', 'III (segah, half-flat)'): (400, 325, 450),
               ('Rast', 'VII (awj, half-flat)'): (1100, 1025, 1150),
               ('Bayati', 'II (segah, half-flat)'): (200, 125, 250)}


# ------------------------------------------------------------------------------------------
# Measurement
# ------------------------------------------------------------------------------------------

def tonic_cents(tonic_hz):
    return float((1200 * np.log2(tonic_hz / G.REF_HZ)) % 1200)


def measure_recordings(records):
    rows = []
    for r in records:
        f0 = S.load_cairo_track(r)
        voiced_s = np.isfinite(f0).sum() / S.CAIRO_FRAME_RATE
        m = G.measure_degrees(G.pc_histogram(f0), r['maqam'], tonic_cents(r['tonic_hz']))
        for deg in G.DEGREES[r['maqam']]:
            rows.append({'id': r['id'], 'group': r['group'], 'artist': r['artist'], 'region': r['region'],
                         'vocal_only': r['vocal_only'], 'maqam': r['maqam'], 'degree': deg,
                         'offset_cents': m[deg]['offset_cents'], 'peak_share': m[deg]['peak_share'],
                         'at_edge': m[deg]['at_edge'], 'voiced_s': voiced_s})
    return rows


def reliable(row):
    return (not row['at_edge']) and row['peak_share'] >= 0.02 and row['voiced_s'] >= 30


def group_table(rows, only_reliable=True):
    """Median offset per (maqam, degree, performance group)."""
    acc = defaultdict(list)
    meta = {}
    for r in rows:
        if only_reliable and not reliable(r):
            continue
        k = (r['maqam'], r['degree'], r['group'])
        acc[k].append(r['offset_cents'])
        meta[k] = (r['artist'], r['region'])
    return [{'maqam': k[0], 'degree': k[1], 'group': k[2], 'artist': meta[k][0], 'region': meta[k][1],
             'offset_cents': float(np.median(v)), 'tracks': len(v)} for k, v in acc.items()]


def bootstrap_ci(values, stat=np.median, draws=2000, seed=SEED):
    v = np.asarray(values, float)
    if v.size < 2:
        return [float('nan'), float('nan')]
    rng = np.random.default_rng(seed)
    bs = [stat(v[rng.integers(0, v.size, v.size)]) for _ in range(draws)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ------------------------------------------------------------------------------------------
# Note segmentation (stable pitch segments from a continuous f0 track)
# ------------------------------------------------------------------------------------------

def segments(f0_hz, tonic_hz, frame_rate=S.CAIRO_FRAME_RATE, tol_cents=30.0, min_s=0.12):
    """Stable-pitch segments: maximal runs of voiced frames within +-tol of the run's running median.

    Returns dicts with start/end (s), cents above tonic (unwrapped), and duration. Transitions,
    glides and wide vibrato break runs, so ornaments are not mistaken for stable notes."""
    c = 1200 * np.log2(np.asarray(f0_hz, float) / tonic_hz)
    out, i, n = [], 0, c.size
    min_len = int(round(min_s * frame_rate))
    while i < n:
        if not np.isfinite(c[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(c[j + 1]) and abs(c[j + 1] - np.median(c[i:j + 1])) <= tol_cents:
            j += 1
        if j - i + 1 >= min_len:
            seg = c[i:j + 1]
            core = seg[int(0.2 * seg.size): max(int(0.8 * seg.size), int(0.2 * seg.size) + 1)]
            out.append({'start': i / frame_rate, 'end': (j + 1) / frame_rate, 'cents': float(np.median(core)),
                        'dur': (j - i + 1) / frame_rate})
        i = j + 1
    return out


def note_table(records):
    """Half-flat note segments with melodic context (previous / next stable segment)."""
    rows = []
    for r in records:
        segs = segments(S.load_cairo_track(r), r['tonic_hz'])
        for k, s in enumerate(segs):
            pc = s['cents'] % 1200
            for (maqam, deg), (written, lo, hi) in SEG_WINDOWS.items():
                if maqam != r['maqam'] or not lo <= pc <= hi:
                    continue
                prev = segs[k - 1] if k > 0 and s['start'] - segs[k - 1]['end'] < 0.5 else None
                nxt = segs[k + 1] if k + 1 < len(segs) and segs[k + 1]['start'] - s['end'] < 0.5 else None
                rows.append({'id': r['id'], 'group': r['group'], 'artist': r['artist'], 'maqam': maqam, 'degree': deg,
                             'offset_cents': float(pc - written), 'dur': s['dur'],
                             'from_below': None if prev is None else bool(prev['cents'] < s['cents'] - 50),
                             'from_above': None if prev is None else bool(prev['cents'] > s['cents'] + 50),
                             'to_above': None if nxt is None else bool(nxt['cents'] > s['cents'] + 50),
                             'to_below': None if nxt is None else bool(nxt['cents'] < s['cents'] - 50)})
    return rows


# ------------------------------------------------------------------------------------------
# Methods A-D and leave-one-artist-out evaluation
# ------------------------------------------------------------------------------------------

def context_features(n):
    f = lambda v: 0.0 if v is None else (1.0 if v else -1.0)
    return np.array([f(n['from_below']), f(n['from_above']), f(n['to_above']), f(n['to_below']),
                     np.log(max(n['dur'], 1e-3))])


def fit_ridge(X, y, lam=1.0):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: y.mean() + ((Xn - mu) / sd) @ w


def evaluate_notes(notes, lam=10.0):
    """Leave-one-artist-out predictions for every half-flat note segment, methods A-D."""
    preds = []
    artists = sorted({n['artist'] for n in notes})
    for held in artists:
        train = [n for n in notes if n['artist'] != held]
        test = [n for n in notes if n['artist'] == held]
        for key in SEG_WINDOWS:
            tr = [n for n in train if (n['maqam'], n['degree']) == key]
            te = [n for n in test if (n['maqam'], n['degree']) == key]
            if not te or len(tr) < 20:
                continue
            y = np.array([n['offset_cents'] for n in tr])
            mean_c = float(np.median(y))
            ridge = fit_ridge(np.stack([context_features(n) for n in tr]), y - mean_c, lam)
            for n in te:
                d = float(ridge(context_features(n)[None])[0])
                preds.append({**n, 'A': 0.0, 'B': G.RULE_B[key], 'C': mean_c, 'D': mean_c + d})
    return preds


def evaluate_groups(gtab):
    """Leave-one-artist-out at the performance-group level (degree-level static offsets, A-C)."""
    preds = []
    for key in G.RULE_B:
        rows = [g for g in gtab if (g['maqam'], g['degree']) == key]
        for g in rows:
            train = [x['offset_cents'] for x in rows if x['artist'] != g['artist']]
            if len(train) < 3:
                continue
            preds.append({**g, 'A': 0.0, 'B': G.RULE_B[key], 'C': float(np.median(train))})
    return preds


def error_summary(preds, methods, unit='group', draws=2000, seed=SEED):
    """MAE/median/RMSE per method with a bootstrap over performance groups (not notes)."""
    groups = sorted({p['group'] for p in preds})
    by = defaultdict(list)
    for p in preds:
        by[p['group']].append(p)
    rng = np.random.default_rng(seed)
    out = {}
    for m in methods:
        e = np.array([p['offset_cents'] - p[m] for p in preds])
        boot = []
        for _ in range(draws):
            pick = rng.integers(0, len(groups), len(groups))
            ee = np.concatenate([[p['offset_cents'] - p[m] for p in by[groups[i]]] for i in pick])
            boot.append(np.mean(np.abs(ee)))
        out[m] = {'n': int(e.size), 'groups': len(groups), 'mae': float(np.mean(np.abs(e))),
                  'median_ae': float(np.median(np.abs(e))), 'rmse': float(np.sqrt(np.mean(e ** 2))),
                  'mae_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


def paired_diff(preds, m1, m2, draws=2000, seed=SEED):
    groups = sorted({p['group'] for p in preds})
    by = defaultdict(list)
    for p in preds:
        by[p['group']].append(abs(p['offset_cents'] - p[m1]) - abs(p['offset_cents'] - p[m2]))
    rng = np.random.default_rng(seed)
    point = float(np.mean([d for g in groups for d in by[g]]))
    boot = [np.mean(np.concatenate([by[groups[i]] for i in rng.integers(0, len(groups), len(groups))]))
            for _ in range(draws)]
    return {'diff_mae': point, 'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


# ------------------------------------------------------------------------------------------
# Figures
# ------------------------------------------------------------------------------------------

def figures(records, gtab, notes, group_preds, note_preds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(G.BINS) * G.CENTS_PER_BIN
    # 1. Tonic-aligned pitch-class histograms
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ax, maqam in zip(axes, ('Rast', 'Bayati')):
        for r in records:
            if r['maqam'] != maqam:
                continue
            h = G.smooth(G.pc_histogram(S.load_cairo_track(r)))
            h = np.roll(h, -int(round(tonic_cents(r['tonic_hz']) / G.CENTS_PER_BIN)))
            ax.plot(x, h / h.max(), color='0.6', lw=0.7, alpha=0.6)
        for k in range(0, 1200, 100):
            ax.axvline(k, color='tab:blue', lw=0.5, ls=':')
        for (mq, deg), c in G.RULE_B.items():
            if mq == maqam:
                w = G.DEGREES[mq][deg][0]
                ax.axvline(w + c, color='tab:red', lw=1.2, ls='--', label=f'rule B: {deg} {c:+.0f} c')
        ax.set_title(f'{maqam}: Cairo 1932 recordings, tonic-aligned (annotated tonic), one line per track')
        ax.set_ylabel('relative frame density')
        ax.legend(loc='upper right', fontsize=8)
    axes[-1].set_xlabel('cents above tonic (blue dotted = 12-TET keys)')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'cairo_tonic_aligned_histograms.png', dpi=130)
    plt.close(fig)
    # 2. Per-group degree offsets incl. controls
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, maqam in zip(axes, ('Rast', 'Bayati')):
        degs = list(CONTROLS[maqam]) + list(G.HALF_FLATS[maqam])
        for i, d in enumerate(degs):
            v = [g['offset_cents'] for g in gtab if g['maqam'] == maqam and g['degree'] == d]
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.12, 0.12, len(v)), v, s=14,
                       color='tab:red' if 'half' in d else '0.4')
            if v:
                ax.hlines(np.median(v), i - 0.3, i + 0.3, color='k')
            if (maqam, d) in G.RULE_B:
                ax.hlines(G.RULE_B[(maqam, d)], i - 0.3, i + 0.3, color='tab:blue', ls='--')
        ax.axhline(0, color='0.7', lw=0.8)
        ax.set_xticks(range(len(degs)), [d.split(' (')[0] + ('*' if 'half' in d else '') for d in degs])
        ax.set_title(f'{maqam}: offset from 12-TET per performance group\n(black = median, blue dashed = rule B, * = half-flat)',
                     fontsize=9)
        ax.set_ylabel('cents vs written 12-TET key')
    fig.tight_layout()
    fig.savefig(FIG_DIR / 'cairo_degree_offsets.png', dpi=130)
    plt.close(fig)
    # 3. Note-level predicted vs actual distributions
    if note_preds:
        fig, axes = plt.subplots(1, len(SEG_WINDOWS), figsize=(13, 3.6))
        for ax, key in zip(axes, SEG_WINDOWS):
            P = [p for p in note_preds if (p['maqam'], p['degree']) == key]
            if not P:
                continue
            ax.hist([p['offset_cents'] for p in P], bins=np.arange(-80, 55, 5), color='0.75', label='measured notes')
            for m, col in (('B', 'tab:blue'), ('C', 'tab:green')):
                ax.axvline(np.median([p[m] for p in P]), color=col, ls='--', label=f'{m}')
            ax.hist([p['D'] for p in P], bins=np.arange(-80, 55, 5), histtype='step', color='tab:purple', label='D (context)')
            ax.axvline(0, color='k', lw=0.8, label='A (12-TET)')
            ax.set_title(f'{key[0]} {key[1].split(" (")[0]} (n={len(P)})', fontsize=9)
            ax.set_xlabel('cents vs written key')
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG_DIR / 'cairo_note_level_distributions.png', dpi=130)
        plt.close(fig)


# ------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--no-figures', action='store_true')
    args = ap.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gates = json.loads(CONFIG.read_text(encoding='utf-8'))
    records = [r for r in S.cairo_records() if r['tonic_hz']]
    rows = measure_recordings(records)
    gtab = group_table(rows)

    summary = {'config': gates['version'], 'corpus': 'Cairo Congress 1932 (MaqamNet derived f0, annotated tonic)',
               'recordings': len(records), 'groups': len({r['group'] for r in records}),
               'artists': len({r['artist'] for r in records}), 'degrees': {}}
    for maqam in ('Rast', 'Bayati'):
        recs = [r for r in records if r['maqam'] == maqam]
        for deg in G.DEGREES[maqam]:
            all_rows = [r for r in rows if r['maqam'] == maqam and r['degree'] == deg]
            v = [g['offset_cents'] for g in gtab if g['maqam'] == maqam and g['degree'] == deg]
            summary['degrees'][f'{maqam} {deg}'] = {
                'tracks': len(all_rows), 'reliable_share': float(np.mean([reliable(r) for r in all_rows])),
                'groups': len(v), 'artists': len({g['artist'] for g in gtab if g['maqam'] == maqam and g['degree'] == deg}),
                'median_offset': float(np.median(v)) if v else None, 'ci95_median': bootstrap_ci(v),
                'iqr': [float(np.percentile(v, 25)), float(np.percentile(v, 75))] if v else None,
                'by_region': {reg: float(np.median([g['offset_cents'] for g in gtab if g['maqam'] == maqam
                                                     and g['degree'] == deg and g['region'] == reg]))
                              for reg in sorted({g['region'] for g in gtab if g['maqam'] == maqam and g['degree'] == deg})},
                'rule_B': G.RULE_B.get((maqam, deg))}
        summary[f'{maqam}_recordings'] = len(recs)

    group_preds = evaluate_groups(gtab)
    notes = note_table(records)
    note_preds = evaluate_notes(notes)
    summary['group_level'] = {'errors': error_summary(group_preds, 'ABC'),
                              'C_minus_B': paired_diff(group_preds, 'C', 'B'),
                              'B_minus_A': paired_diff(group_preds, 'B', 'A')}
    summary['note_level'] = {'segments': len(notes), 'errors': error_summary(note_preds, 'ABCD'),
                             'C_minus_B': paired_diff(note_preds, 'C', 'B'),
                             'D_minus_C': paired_diff(note_preds, 'D', 'C')}
    for key in SEG_WINDOWS:
        P = [p for p in note_preds if (p['maqam'], p['degree']) == key]
        if P:
            summary['note_level'][f'{key[0]} {key[1]}'] = error_summary(P, 'ABCD')
    # direction dependence (descriptive, group-level medians to avoid one performer dominating)
    direction = {}
    for key in SEG_WINDOWS:
        for label, f in (('approached_from_below', 'from_below'), ('approached_from_above', 'from_above')):
            per_group = defaultdict(list)
            for n in notes:
                if (n['maqam'], n['degree']) == key and n[f]:
                    per_group[n['group']].append(n['offset_cents'])
            meds = [np.median(v) for v in per_group.values() if len(v) >= 5]
            direction[f'{key[0]} {key[1]} {label}'] = {'groups': len(meds), 'notes': sum(len(v) for v in per_group.values()),
                                                       'median_of_group_medians': float(np.median(meds)) if meds else None,
                                                       'ci95': bootstrap_ci(meds)}
    summary['direction'] = direction
    (OUT_DIR / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding='utf-8')
    (OUT_DIR / 'note_predictions.json').write_text(json.dumps(note_preds, ensure_ascii=False), encoding='utf-8')
    (OUT_DIR / 'group_predictions.json').write_text(json.dumps(group_preds, ensure_ascii=False), encoding='utf-8')
    for name, data in (('recording_degrees.csv', rows), ('group_degrees.csv', gtab), ('note_segments.csv', notes)):
        with open(OUT_DIR / name, 'w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    if not args.no_figures:
        figures(records, gtab, notes, group_preds, note_preds)
    print(json.dumps({k: summary[k] for k in ('recordings', 'groups', 'artists')}, ensure_ascii=False))
    for k, v in summary['degrees'].items():
        print(f"{k:32s} groups={v['groups']:2d} reliable={v['reliable_share']:.2f} median={v['median_offset']} "
              f"ci={[round(c, 1) for c in v['ci95_median']]} regions={ {a: round(b, 1) for a, b in v['by_region'].items()} }")
    print('GROUP', json.dumps(summary['group_level'], indent=0))
    print('NOTE', json.dumps({k: v for k, v in summary['note_level'].items()}, indent=0))
    print('DIRECTION', json.dumps(direction, indent=0))
    return summary


if __name__ == '__main__':
    main()
