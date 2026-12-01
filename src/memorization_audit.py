"""Memorization / copying audit of generated continuations (validation tasks only).

For every continuation in models/motion_ngram_v1/generation_with_products/records.jsonl (106 tasks x 3 seeds,
32 and 64 events, every model) and for the human reference continuation of the same task:
* longest run of consecutive pitches (tonic-relative) that also occurs in a TRAINING performance of that maqam;
* longest exact run of full event tokens (pitch + duration + rests) found in training;
* longest transposition-invariant interval run found in training.
The human continuations are the reference for what ordinary shared vocabulary (scales, cadential figures)
looks like in this repertoire: a model is flagged only where it copies clearly MORE than the musicians do.

    python -m src.memorization_audit
"""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from src import musical_metrics as M
from src import ngram as N

RECORDS = Path('models/motion_ngram_v1/generation_with_products/records.jsonl')
OUT = Path('models/memorization_audit_v1')
MAX = 64


def index(seqs, max_len=MAX):
    idx = set()
    for s in seqs:
        for i in range(len(s)):
            for j in range(i + 1, min(len(s), i + max_len) + 1):
                idx.add(tuple(s[i:j]))
    return idx


def longest(seq, idx):
    best = 0
    for i in range(len(seq)):
        j = i + best + 1
        while j <= len(seq) and tuple(seq[i:j]) in idx:
            best = j - i
            j += 1
    return best


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    data = N.load_dataset('.')
    train = [p for p in data['performances'] if p['split'] == 'train']
    idx = {}
    for maqam in ('Rast', 'Bayati'):
        ps = [p for p in train if p['maqam'] == maqam]
        pitches = [M.note_offsets(p['tokens']) for p in ps]
        idx[maqam] = {'pitch': index(pitches), 'token': index([p['tokens'] for p in ps], 40),
                      'interval': index([[b - a for a, b in zip(s, s[1:])] for s in pitches])}
    rows = []
    for line in RECORDS.open(encoding='utf-8'):
        r = json.loads(line)
        pitches = M.note_offsets(r['tokens'])
        ivs = [b - a for a, b in zip(pitches, pitches[1:])]
        rows.append({'model': r['model'], 'length': r['length'], 'task_id': r['task_id'], 'seed': r['seed'],
                     'maqam': r['maqam'], 'performance_id': r['performance_id'], 'notes': len(pitches),
                     'pitch_run': longest(pitches, idx[r['maqam']]['pitch']),
                     'token_run': longest(r['tokens'], idx[r['maqam']]['token']),
                     'interval_run': longest(ivs, idx[r['maqam']]['interval'])})
    summary = {}
    for length in (32, 64):
        for model in sorted({r['model'] for r in rows}):
            sel = [r for r in rows if r['model'] == model and r['length'] == length]
            if not sel:
                continue
            summary[f'{model}@{length}'] = {
                'continuations': len(sel),
                'pitch_run_median': float(np.median([r['pitch_run'] for r in sel])),
                'pitch_run_p95': float(np.percentile([r['pitch_run'] for r in sel], 95)),
                'pitch_run_max': int(max(r['pitch_run'] for r in sel)),
                'share_pitch_run_ge_16': float(np.mean([r['pitch_run'] >= 16 for r in sel])),
                'share_pitch_run_ge_24': float(np.mean([r['pitch_run'] >= 24 for r in sel])),
                'token_run_median': float(np.median([r['token_run'] for r in sel])),
                'token_run_max': int(max(r['token_run'] for r in sel)),
                'share_token_run_ge_16': float(np.mean([r['token_run'] >= 16 for r in sel])),
                'interval_run_median': float(np.median([r['interval_run'] for r in sel])),
            }
    human = summary['human@32']
    flagged = sorted((r for r in rows if r['model'] != 'human' and r['pitch_run'] > human['pitch_run_max']),
                     key=lambda r: -r['pitch_run'])
    report = {'summary': summary, 'human_max_pitch_run_32': human['pitch_run_max'],
              'continuations_copying_more_than_any_human_reference': len(flagged),
              'top_cases': flagged[:10], 'test_set_used': False}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    lines = ['# Memorization audit (validation continuations; training = copy source)', '',
             '| model @ events | n | longest copied pitch run: median / p95 / max | ≥16 notes | ≥24 notes | exact token run: median / max | token run ≥16 |',
             '|---|---|---|---|---|---|---|']
    for key, s in summary.items():
        lines.append(f"| {key} | {s['continuations']} | {s['pitch_run_median']:.0f} / {s['pitch_run_p95']:.0f} / {s['pitch_run_max']} | "
                     f"{s['share_pitch_run_ge_16']:.1%} | {s['share_pitch_run_ge_24']:.1%} | {s['token_run_median']:.0f} / {s['token_run_max']} | "
                     f"{s['share_token_run_ge_16']:.1%} |")
    lines += ['', f"Generated continuations whose copied pitch run exceeds the longest found in ANY human reference continuation "
              f"({human['pitch_run_max']} notes): **{len(flagged)}**.", '']
    for r in flagged[:5]:
        lines.append(f"- {r['model']} {r['task_id']} seed {r['seed']} ({r['length']} events): {r['pitch_run']} notes, token run {r['token_run']}")
    (OUT / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    print((OUT / 'REPORT.md').read_text() if run() else '')
