"""Analyse filled-in listening rating sheets with the pre-registered rules (docs/v3_experiment.md §3B).

    python -m src.v3.listening_analysis --key models/v3/v3_main/evaluation/listening_package/PRIVATE_answer_key.json \
        --ratings ratings/rater1.csv ratings/rater2.csv ratings/rater3.csv

* Primary outcome: "overall". Candidate vs baseline is compared on paired (rater, excerpt)
  differences with a Wilcoxon signed-rank test, reported for all excerpts and for Bayati
  and Rast separately, with the rank-biserial effect size. The other criteria are descriptive.
* Decision rule: the candidate may become SELECTABLE if its mean overall rating >= the
  baseline overall AND for Bayati, and no criterion's mean is more than 0.5 below the
  baseline. Replacing the website default additionally needs explicit human approval;
  this script never changes the website.
Works for any package with the same key/sheet format (models/listening_eval_v1 too). If the answer key
names its own "criteria" and "primary" (round 2: src.v3.round2_listening), those are used instead.
Optional "listener_background" column (expert / musician / listener): summaries are also reported
per background, so the Arabic-music expert's ratings can be read on their own.
"""

import argparse
import csv
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import stats

CRITERIA = ('continuity_with_prompt', 'maqam_coherence', 'melodic_phrase_quality', 'rhythmic_naturalness', 'overall')
PRIMARY = 'overall'
MAX_CRITERION_DROP = 0.5
MIN_RATERS = 3  # pre-registered minimum (docs/v3_experiment.md §3B)


def key_criteria(key_path):
    key = json.loads(Path(key_path).read_text(encoding='utf-8'))
    return tuple(key.get('criteria', CRITERIA)), key.get('primary', PRIMARY)


def read_ratings(key_path, rating_paths, criteria=None):
    key = json.loads(Path(key_path).read_text(encoding='utf-8'))
    criteria = tuple(criteria or key.get('criteria', CRITERIA))
    system = {(int(s['task']), s['label']): s for s in key['stimuli']}
    rows = []
    for path in rating_paths:
        background = ''
        with Path(path).open(encoding='utf-8-sig', newline='') as handle:
            for line, row in enumerate(csv.DictReader(handle), start=2):
                background = (row.get('listener_background') or '').strip().lower() or background
                if not any((row.get(c) or '').strip() for c in criteria):
                    continue  # an unrated stimulus
                rater = (row.get('rater') or '').strip() or Path(path).stem
                # Shared sheets say excerpt/version; internal sheets say task/label.
                ident = (int(row.get('task') or row['excerpt']), (row.get('label') or row['version']).strip())
                if ident not in system:
                    raise ValueError(f'{path}:{line}: task {ident[0]} label {ident[1]} is not in the answer key')
                scores = {}
                for c in criteria:
                    value = (row.get(c) or '').strip()
                    if value not in {'1', '2', '3', '4', '5'}:
                        raise ValueError(f'{path}:{line}: {c} must be an integer 1-5, got "{value}"')
                    scores[c] = int(value)
                rows.append({'rater': rater, 'task': ident[0], 'label': ident[1], 'system': system[ident]['system'],
                             'maqam': system[ident]['maqam'], 'file': str(path), **scores})
        for r in rows:  # the background may be written on any row of that rater's sheet
            if r['file'] == str(path):
                r['background'] = background or 'unspecified'
    if not rows:
        raise ValueError('No completed ratings found')
    duplicates = [k for k, n in Counter((r['rater'], r['task'], r['label']) for r in rows).items() if n > 1]
    if duplicates:
        raise ValueError(f'Duplicate ratings for (rater, task, label): {duplicates[:3]}')
    return rows


def describe(rows, criteria=CRITERIA):
    out = {}
    backgrounds = sorted({r.get('background', 'unspecified') for r in rows})
    scopes = ['all', 'Bayati', 'Rast'] + ([f'background:{b}' for b in backgrounds] if backgrounds != ['unspecified'] else [])
    for scope in scopes:
        if scope.startswith('background:'):
            selected = [r for r in rows if f"background:{r.get('background', 'unspecified')}" == scope]
        else:
            selected = [r for r in rows if scope == 'all' or r['maqam'] == scope]
        out[scope] = {}
        for system in sorted({r['system'] for r in selected}):
            values = [r for r in selected if r['system'] == system]
            out[scope][system] = {'ratings': len(values),
                                  **{c: float(np.mean([v[c] for v in values])) for c in criteria},
                                  **{f'{c}_sd': float(np.std([v[c] for v in values])) for c in criteria}}
    return out


def paired(rows, candidate, baseline, criterion=PRIMARY):
    """Paired differences per (rater, task) for one criterion, by maqam scope."""
    result = {}
    for scope in ('all', 'Bayati', 'Rast'):
        a, b = {}, {}
        for r in rows:
            if scope != 'all' and r['maqam'] != scope:
                continue
            if r['system'] == candidate:
                a[(r['rater'], r['task'])] = r[criterion]
            elif r['system'] == baseline:
                b[(r['rater'], r['task'])] = r[criterion]
        keys = sorted(set(a) & set(b))
        diffs = np.array([a[k] - b[k] for k in keys], dtype=float)
        entry = {'pairs': len(keys), 'mean_difference': float(diffs.mean()) if len(keys) else None,
                 'median_difference': float(np.median(diffs)) if len(keys) else None}
        nonzero = diffs[diffs != 0]
        if len(nonzero) >= 1:
            test = stats.wilcoxon(nonzero)
            ranks = stats.rankdata(np.abs(nonzero))
            entry.update(wilcoxon_statistic=float(test.statistic), p_value=float(test.pvalue),
                         rank_biserial=float((ranks[nonzero > 0].sum() - ranks[nonzero < 0].sum()) / ranks.sum()))
        else:
            entry.update(wilcoxon_statistic=None, p_value=None, rank_biserial=0.0,
                         note='All paired differences are zero (or there are no pairs).')
        result[scope] = entry
    return result


def decide(summary, candidate, baseline, raters=MIN_RATERS, criteria=CRITERIA, primary=PRIMARY):
    s = summary['all']
    if candidate not in s or baseline not in s:
        return {'selectable': False, 'reasons': [f'Missing ratings for {candidate} or {baseline}']}
    reasons = []
    if raters < MIN_RATERS:
        reasons.append(f'only {raters} rater(s); the plan requires at least {MIN_RATERS}')
    if s[candidate][primary] < s[baseline][primary]:
        reasons.append(f'{primary} mean {s[candidate][primary]:.2f} < baseline {s[baseline][primary]:.2f}')
    bayati = summary.get('Bayati', {})
    if candidate in bayati and baseline in bayati and bayati[candidate][primary] < bayati[baseline][primary]:
        reasons.append(f'Bayati {primary} mean {bayati[candidate][primary]:.2f} < baseline {bayati[baseline][primary]:.2f}')
    for c in criteria:
        if s[baseline][c] - s[candidate][c] > MAX_CRITERION_DROP:
            reasons.append(f'{c} is {s[baseline][c] - s[candidate][c]:.2f} below baseline (> {MAX_CRITERION_DROP})')
    return {'selectable': not reasons, 'reasons': reasons or ['All pre-registered conditions met.'],
            'default_change': 'Never automatic: requires these ratings AND explicit approval from the project owners.'}


def markdown(report):
    c, b = report['candidate'], report['baseline']
    criteria, primary = report.get('criteria', CRITERIA), report.get('primary', PRIMARY)
    who = report.get('backgrounds') or {}
    lines = [f'# Listening results: {c} vs {b}', '', f"{report['ratings']} ratings from {report['raters']} rater(s)"
             + (f" ({', '.join(f'{k}: {v}' for k, v in who.items())})" if who else '') + '.', '',
             '| Scope | System | n | ' + ' | '.join(criteria) + ' |', '|---|---|---:|' + '---:|' * len(criteria)]
    for scope, systems in report['summary'].items():
        for system, v in systems.items():
            lines.append(f"| {scope} | {system} | {v['ratings']} | " + ' | '.join(f'{v[k]:.2f}' for k in criteria) + ' |')
    lines += ['', f'## Primary outcome ("{primary}"), paired {c} - {b}', '',
              '| Scope | Pairs | Mean diff | Median diff | Wilcoxon p | Rank-biserial |', '|---|---:|---:|---:|---:|---:|']
    for scope, e in report['paired'].items():
        f = lambda x: '' if x is None else f'{x:.3f}'
        lines.append(f"| {scope} | {e['pairs']} | {f(e['mean_difference'])} | {f(e['median_difference'])} | "
                     f"{f(e.get('p_value'))} | {f(e.get('rank_biserial'))} |")
    d = report['decision']
    lines += ['', f"## Decision: {'SELECTABLE' if d['selectable'] else 'NOT selectable'}", '', *[f'- {r}' for r in d['reasons']],
              f"- {d.get('default_change', '')}", '', 'Small samples: treat p-values as descriptive, and report effect sizes and '
              'rater comments alongside them.']
    return '\n'.join(lines) + '\n'


def run(key, ratings, candidate='lstm_v3', baseline='lstm_v1', out=None):
    criteria, primary = key_criteria(key)
    rows = read_ratings(key, ratings, criteria)
    summary = describe(rows, criteria)
    raters = {r['rater']: r.get('background', 'unspecified') for r in rows}
    report = {'candidate': candidate, 'baseline': baseline, 'criteria': list(criteria), 'primary': primary,
              'ratings': len(rows), 'raters': len(raters), 'backgrounds': dict(Counter(raters.values())),
              'summary': summary, 'paired': paired(rows, candidate, baseline, primary)}
    report['decision'] = decide(summary, candidate, baseline, report['raters'], criteria, primary)
    out = Path(out or Path(key).parent / 'analysis')
    out.mkdir(parents=True, exist_ok=True)
    (out / 'listening_results.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    (out / 'LISTENING_RESULTS.md').write_text(markdown(report), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--key', required=True)
    parser.add_argument('--ratings', nargs='+', required=True)
    parser.add_argument('--candidate', default='lstm_v3')
    parser.add_argument('--baseline', default='lstm_v1')
    parser.add_argument('--out')
    args = parser.parse_args()
    result = run(args.key, args.ratings, args.candidate, args.baseline, args.out)
    print(markdown(result))
