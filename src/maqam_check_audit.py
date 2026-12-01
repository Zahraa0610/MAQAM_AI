"""Risk audit: can the studio detect a WRONG maqam label? (validation prompts only)

Most consequential risk identified in docs/RESPONSIBLE_ML.md: a continuation presented as maqam X when the melody
is not in X (wrong maqam chosen, or modulation). Two checks:
1. Existing mitigation (tonic check, POST /api/tonic): for each of the 106 validation prompts, declare the CORRECT
   and the SWAPPED maqam (Rast <-> Bayati) and record whether the declared reference tonic is flagged.
2. Candidate mitigation: pick the (maqam, tonic) whose order-4 pitch n-gram gives the prompt the highest mean
   log-probability; report maqam accuracy and the false-alarm rate a warning would have on correctly labelled prompts.

    python -m src.maqam_check_audit
"""

import base64
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from src import ngram as N
from src import taqasim_preprocessing as P

OUT = Path('models/maqam_check_audit_v1')
REF = {'Rast': 60, 'Bayati': 62}


def run():
    from fastapi.testclient import TestClient
    from app.backend.main import create_app
    from app.backend.service import InferenceService
    OUT.mkdir(parents=True, exist_ok=True)
    d = N.load_dataset('.')
    vocab, offs = d['vocabulary']['token_to_id'], set(d['vocabulary']['pitch_offsets'])
    edges = d['vocabulary']['duration_edges_s']
    models = {m: N.load(f'models/ngram_v1/{m.lower()}_order4.json.gz') for m in P.MAQAMS}
    val = {p['performance_id']: p for p in d['performances'] if p['split'] == 'validation'}
    client = TestClient(create_app(InferenceService(Path('.').resolve())))

    def shifted(tokens, s):
        out = []
        for t in tokens:
            if t.startswith('N:') and not t.startswith('N:UNK'):
                _, o, du = t.split(':')
                o = int(o) + s
                out.append(f'N:{o:+d}:{du}' if o in offs else f'N:UNK:{du}')
            else:
                out.append(t)
        return out

    def score(m, toks):
        ids = [vocab[t] for t in toks]
        return float(np.mean([math.log(models[m].distribution(ids[max(0, i - 3):i])[ids[i]]) for i in range(len(ids))]))

    rows = []
    for t in sorted((t for t in d['tasks'] if t['split'] == 'validation'), key=lambda t: t['task_id']):
        p = val[t['performance_id']]
        toks = p['tokens'][t['prompt_start']:t['cut']]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'p.mid'
            N.render_midi(toks, p['maqam'], edges, path, legacy=False)
            b64 = base64.b64encode(path.read_bytes()).decode()
        row = {'task_id': t['task_id'], 'maqam': p['maqam']}
        for label, declared in (('correct', p['maqam']), ('swapped', 'Rast' if p['maqam'] == 'Bayati' else 'Bayati')):
            r = client.post('/api/tonic', json={'midi_base64': b64, 'maqam': declared}).json()
            status = {c['pitch_class']: c['status'] for c in r['candidates']}[r['reference_tonic']]
            row[f'{label}_reference_status'] = status
            row[f'{label}_flagged'] = status != 'supported' or r['changed_from_reference']
        best = {(m, s): score(m, shifted(toks, REF[p['maqam']] - REF[m] - s)) for m in P.MAQAMS for s in range(-6, 6)}
        top = max(best, key=best.get)
        row['ngram_best_maqam_correct'] = top[0] == p['maqam']
        row['ngram_margin'] = best[(p['maqam'], 0)] - max(v for (m, s), v in best.items() if m != p['maqam'])
        rows.append(row)
    n = len(rows)
    report = {
        'prompts': n,
        'tonic_check_flags_correct_label': float(np.mean([r['correct_flagged'] for r in rows])),
        'tonic_check_flags_swapped_label': float(np.mean([r['swapped_flagged'] for r in rows])),
        'swapped_label_status_counts': {s: sum(r['swapped_reference_status'] == s for r in rows) for s in ('supported', 'uncertain', 'conflict')},
        'ngram_maqam_accuracy': float(np.mean([r['ngram_best_maqam_correct'] for r in rows])),
        'ngram_false_alarm_on_correct_label': {str(th): float(np.mean([r['ngram_margin'] < -th for r in rows])) for th in (0, 0.05, 0.1, 0.2)},
        'decision': 'not deployed: accuracy too low and false alarms too frequent for a warning users would trust',
        'rows': rows, 'test_set_used': False}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    r = run()
    print(json.dumps({k: v for k, v in r.items() if k != 'rows'}, indent=1))
