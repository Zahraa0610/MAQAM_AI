"""Non-destructive Bayati/Rast diagnostics: phrase endings, pitch-class use and their causes.

    python -m src.v3.bayati_diagnostics

Validation-only model analyses plus training-data statistics (no test data, no
training, no weight changes). Outputs models/v3/diagnostics/{bayati_diagnostics.json, BAYATI_DIAGNOSTICS.md}.

A. Data: phrase-final pitch classes (the note right before a phrase BREAK) per maqam, dataset
   group and performance; less-common pitch-class use per group.
B. The "ends on tonic" statistic: how often a human 32-event window actually ends at a phrase.
C. Generated continuations (saved evaluation records): window-final vs phrase-final notes.
D. Teacher-forced prediction (no sampling): at every real validation note, each model's
   predicted pitch-class distribution given the true context (pitch probabilities renormalized
   over notes), compared with what the human played; separately at phrase-final notes.
E. Free generation that ends at the model's OWN first phrase break (16-48 events), to see which
   notes v3 chooses when it decides to end a phrase.
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import zlib

import numpy as np
import torch

from src.v3 import representation as V
from src.v3.model import generate, load
from src.v3.train import load_package

DATA = Path('data/processed/taqasim_v3')
OUTPUT = Path('models/v3/diagnostics')
V3_RUNS = ('v3_main', 'v3_no_tempo', 'v3_no_stretch')
DEGREES = {0: 'tonic', 2: '2nd', 3: '3rd(-)', 5: '4th', 7: '5th', 10: '7th(-)'}  # 12-tone offsets mod 12, as stored
RARE = {'Bayati': (1, 4, 6, 11), 'Rast': (1, 6, 8)}  # training classes under 2% of notes (see audit)


def degree_shares(pcs):
    counts = Counter(pcs)
    total = sum(counts.values())
    shares = {name: counts[pc] / total if total else 0.0 for pc, name in DEGREES.items()}
    shares['other'] = 1 - sum(shares.values()) if total else 0.0
    shares['n'] = total
    return shares


def phrase_final_indices(arrays):
    """Note indices immediately followed by a phrase BREAK (and the performance's last note)."""
    kinds = arrays['kind']
    finals = [i for i in range(len(kinds) - 1) if kinds[i] == 0 and kinds[i + 1] == 2]
    last_note = int(np.where(kinds == 0)[0][-1])
    return finals + ([last_note] if last_note not in finals else [])


# ------------------------------------------------------------------ A. data

def data_statistics(package):
    out = {'groups': {}, 'performances': []}
    for split in ('train', 'validation'):
        for maqam in ('Bayati', 'Rast'):
            for group in ('Rami', 'Johnny', 'all'):
                perfs = [p for p in package[split] if p['maqam'] == maqam and (group == 'all' or p['dataset_group'] == group)]
                finals, notes = [], []
                for p in perfs:
                    a = p['arrays']
                    finals += [int(a['pitch'][i]) % 12 for i in phrase_final_indices(a)]
                    notes += [int(x) % 12 for x, k in zip(a['pitch'], a['kind']) if k == 0]
                note_counts = Counter(notes)
                out['groups'][f'{split}/{maqam}/{group}'] = {
                    'performances': len(perfs), 'notes': len(notes), 'phrase_final': degree_shares(finals),
                    'rare_share': sum(note_counts[c] for c in RARE[maqam]) / len(notes) if notes else 0.0,
                    'rare_by_class': {c: note_counts[c] / len(notes) for c in RARE[maqam]} if notes else {}}
    for p in package['train']:
        if p['maqam'] != 'Bayati':
            continue
        a = p['arrays']
        shares = degree_shares([int(a['pitch'][i]) % 12 for i in phrase_final_indices(a)])
        notes = [int(x) % 12 for x, k in zip(a['pitch'], a['kind']) if k == 0]
        out['performances'].append({'performance_id': p['performance_id'], 'group': p['dataset_group'],
                                    'instrument': p['instrument'], 'phrase_finals': shares['n'],
                                    'tonic': shares['tonic'], 'fifth': shares['5th'], 'fourth': shares['4th'],
                                    'rare_share': sum(c in RARE['Bayati'] for c in notes) / len(notes)})
    return out


# ------------------------------------------------------------------ B/C. windows and generated records

def window_statistics(package, tasks):
    by_id = {p['performance_id']: p for p in package['validation']}
    out = {}
    for maqam in ('Bayati', 'Rast'):
        ends_at_phrase, last_pcs = [], []
        for task in tasks:
            p = by_id[task['performance_id']]
            if p['maqam'] != maqam:
                continue
            a, end = p['arrays'], task['cut'] + 32
            note_idx = [i for i in range(task['cut'], end) if a['kind'][i] == 0]
            last = note_idx[-1]
            ends_at_phrase.append(last + 1 < len(a['kind']) and a['kind'][last + 1] == 2)
            last_pcs.append(int(a['pitch'][last]) % 12)
        out[maqam] = {'tasks': len(last_pcs), 'window_end_is_phrase_end': float(np.mean(ends_at_phrase)),
                      'window_final': degree_shares(last_pcs)}
    return out


def record_statistics():
    """Window-final vs phrase-final notes in saved generation records (1x prompts)."""
    systems = defaultdict(lambda: {'window_final': [], 'phrase_final': [], 'has_break': []})
    for run in V3_RUNS:
        path = Path('models/v3') / run / 'evaluation' / 'generation_records.jsonl'
        for line in path.read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['stretch'] != 1.0 or 'tokens' not in r:
                continue
            if r['model'].startswith('v3_'):
                name = f"{run}_{r['model'][3:]}"
            elif run == 'v3_main' and r['model'] in ('human', 'lstm_v1_original', 'lstm_v2_original'):
                name = r['model'].replace('_original', '')
            else:
                continue
            tokens = r['tokens']
            notes = [(i, int(t.split(':')[1])) for i, t in enumerate(tokens) if t.startswith('N:') and 'UNK' not in t]
            if notes:
                systems[(name, r['maqam'])]['window_final'].append(notes[-1][1] % 12)
            for i, pitch in notes:
                if i + 1 < len(tokens) and tokens[i + 1] == '<BREAK>':
                    systems[(name, r['maqam'])]['phrase_final'].append(pitch % 12)
            systems[(name, r['maqam'])]['has_break'].append('<BREAK>' in tokens)
    return {f'{name}|{maqam}': {'window_final': degree_shares(v['window_final']),
                                'phrase_final': degree_shares(v['phrase_final']),
                                'continuations_with_a_break': float(np.mean(v['has_break']))}
            for (name, maqam), v in sorted(systems.items())}


def position_profile():
    """Less-common-class and 5th share by position in the 32-event continuation (1x, saved records),
    and in the prompt: do modulation notes fade as a model continues its own output?"""
    out = {}
    bins = ((0, 8), (8, 16), (16, 24), (24, 32))
    for run in V3_RUNS:
        for line in (Path('models/v3') / run / 'evaluation' / 'generation_records.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            if r['stretch'] != 1.0:
                continue
            if r['model'].startswith('v3_') and r['model'].endswith('lock'):
                name = run
            elif run == 'v3_main' and r['model'] in ('human', 'lstm_v1_original', 'lstm_v2_original'):
                name = r['model'].replace('_original', '')
            else:
                continue
            entry = out.setdefault(f"{name}|{r['maqam']}", {'prompt': [], **{f'{a}-{b}': [] for a, b in bins}, 'fifth': []})
            rare = set(RARE[r['maqam']])
            prompt = [int(t.split(':')[1]) % 12 for t in r['prompt_tokens'] if t.startswith('N:') and 'UNK' not in t]
            entry['prompt'] += [pc in rare for pc in prompt]
            events = r['tokens']
            for a, b in bins:
                entry[f'{a}-{b}'] += [int(t.split(':')[1]) % 12 in rare for t in events[a:b] if t.startswith('N:') and 'UNK' not in t]
            entry['fifth'] += [int(t.split(':')[1]) % 12 == 7 for t in events if t.startswith('N:') and 'UNK' not in t]
    return {k: {part: float(np.mean(v)) if v else None for part, v in e.items()} for k, e in sorted(out.items())}


# ------------------------------------------------------------------ D. teacher-forced prediction

def pitch_class_matrix(vocab):
    """[vocab] -> pitch class (or -1) for v3 pitch tokens."""
    out = np.full(len(vocab), -1)
    for token, i in vocab.items():
        if token.startswith('P:') and token != 'P:UNK':
            out[i] = int(token[2:]) % 12
    return out


@torch.inference_mode()
def v3_teacher_forced(model, package):
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    pcs = pitch_class_matrix(vocab)
    pitch_ids = np.where(pcs >= 0)[0]
    rows = []
    for p in package['validation']:
        a = p['arrays']
        ids, tempo = V.encode(a, vocab, stats, 1.0, bos=True, eos=True)
        logits, _ = model(torch.tensor(ids[None, :-1]), torch.tensor(tempo[None, :-1]),
                          torch.tensor([V.MAQAM_TO_ID[p['maqam']]]))
        logp = torch.log_softmax(logits[0].double(), -1).numpy()
        finals = set(phrase_final_indices(a))
        note_events = [i for i, k in enumerate(a['kind']) if k == 0]
        note_iter = iter(note_events)
        is_pitch = V.token_kinds(vocab) == 1
        for t in range(len(ids) - 1):
            target = ids[t + 1]
            if not is_pitch[target]:
                continue
            event = next(note_iter)  # advance on EVERY pitch token (including P:UNK) to stay aligned
            if pcs[target] < 0:
                continue
            probs = np.exp(logp[t, pitch_ids])
            probs /= probs.sum()
            dist = np.bincount(pcs[pitch_ids], weights=probs, minlength=12)
            rows.append({'maqam': p['maqam'], 'group': p['dataset_group'], 'actual': int(pcs[target]),
                         'phrase_final': event in finals, 'dist': dist})
    return rows


@torch.inference_mode()
def v1_teacher_forced(checkpoint):
    from src import lstm_training as L
    from src.lstm_model import load_checkpoint
    data = L.load_frozen_data('.')
    model, _ = load_checkpoint(checkpoint, expected_vocabulary_sha256=data['vocabulary_sha256'])
    vocab = data['vocabulary']['token_to_id']
    pcs = np.full(len(vocab), -1)
    for token, i in vocab.items():
        if token.startswith('N:') and 'UNK' not in token:
            pcs[i] = int(token.split(':')[1]) % 12
    note_ids = np.where(pcs >= 0)[0]
    dataset = data['validation']
    finals = {pid: set(phrase_final_indices(V.performance_arrays(p))) for pid, p in dataset.performances.items()}
    rows = []
    for x, lengths, maqams, targets, indices in L.make_loader(dataset, 512):
        probs_all = torch.softmax(model(x, lengths, maqams).double(), -1).numpy()
        for row, (target, index) in enumerate(zip(targets.tolist(), indices.tolist())):
            if pcs[target] < 0:
                continue
            e = dataset.examples[index]
            p = dataset.performances[e['performance_id']]
            probs = probs_all[row, note_ids]
            probs /= probs.sum()
            rows.append({'maqam': p['maqam'], 'group': p['dataset_group'], 'actual': int(pcs[target]),
                         'phrase_final': e['target_position'] - 1 in finals[e['performance_id']],
                         'dist': np.bincount(pcs[note_ids], weights=probs, minlength=12)})
    return rows


def summarize_teacher_forced(rows):
    out = {}
    for maqam in ('Bayati', 'Rast'):
        for scope in ('all_notes', 'phrase_final', 'Rami', 'Johnny'):
            sel = [r for r in rows if r['maqam'] == maqam and (
                scope == 'all_notes' or (scope == 'phrase_final' and r['phrase_final']) or r['group'] == scope)]
            if not sel:
                continue
            predicted = np.mean([r['dist'] for r in sel], axis=0)
            actual = np.bincount([r['actual'] for r in sel], minlength=12) / len(sel)
            entry = {'notes': len(sel)}
            for pc, name in DEGREES.items():
                entry[f'{name}_predicted'] = float(predicted[pc])
                entry[f'{name}_actual'] = float(actual[pc])
            entry['rare_predicted'] = float(sum(predicted[c] for c in RARE[maqam]))
            entry['rare_actual'] = float(sum(actual[c] for c in RARE[maqam]))
            entry['nll_bits'] = float(-np.mean([math.log2(max(r['dist'][r['actual']], 1e-12)) for r in sel]))
            out[f'{maqam}/{scope}'] = entry
    return out


# ------------------------------------------------------------------ E. model-chosen phrase endings

def own_phrase_endings(model, package, tasks, seeds=(42, 43), min_events=16, max_events=48):
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    by_id = {p['performance_id']: p for p in package['validation']}
    out = defaultdict(lambda: {'final': [], 'stopped_at_break': [], 'events': []})
    for task in sorted(tasks, key=lambda t: t['task_id']):
        p = by_id[task['performance_id']]
        a = p['arrays']
        ids, tempo = V.encode(a, vocab, stats, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
        offs = [int(x) for x, k in zip(a['pitch'][task['prompt_start']:task['cut']], a['kind'][task['prompt_start']:task['cut']]) if k == 0]
        for seed in seeds:
            rng = np.random.default_rng([seed, zlib.crc32(task['task_id'].encode()), 77])
            g = generate(model, ids, tempo, p['maqam'], vocab, max_events, rng, stats=stats,
                         register=(min(offs) - 12, max(offs) + 12), stop_at_break_after=min_events)
            tokens = g['tokens']
            notes = [int(t[2:]) for t in tokens if t.startswith('P:')]
            stopped = bool(tokens) and tokens[-1].startswith('B:')
            entry = out[p['maqam']]
            entry['stopped_at_break'].append(stopped)
            entry['events'].append(sum(not t.startswith('P:') for t in tokens))
            if stopped and notes:
                entry['final'].append(notes[-1] % 12)
    return {maqam: {'samples': len(v['stopped_at_break']), 'stopped_at_own_break': float(np.mean(v['stopped_at_break'])),
                    'mean_events': float(np.mean(v['events'])), 'phrase_final': degree_shares(v['final'])}
            for maqam, v in out.items()}


# ------------------------------------------------------------------ report

def pct(x):
    return f'{100 * x:.1f}%'


def markdown(r):
    L = ['# Bayati diagnostics (validation-only; no test data; no training)', '',
         'Pitch classes are 12-tone offsets from the fixed tonic (Bayati D, Rast C) as stored in the data; '
         '"5th" = +7 (Bayati A, Rast G), "4th" = +5. These are descriptive statistics, not music-theory rules: '
         'phrases legitimately end on several degrees.', '',
         '## A. Training data: notes right before a phrase break', '',
         '| Split / maqam / group | Perfs | Phrase ends | tonic | 2nd | 3rd(-) | 4th | 5th | 7th(-) | other | Less-common classes (all notes) |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key, g in r['data']['groups'].items():
        f = g['phrase_final']
        L.append(f"| {key} | {g['performances']} | {f['n']} | {pct(f['tonic'])} | {pct(f['2nd'])} | {pct(f['3rd(-)'])} | "
                 f"{pct(f['4th'])} | {pct(f['5th'])} | {pct(f['7th(-)'])} | {pct(f['other'])} | {pct(g['rare_share'])} |")
    flagged = [p for p in r['data']['performances'] if p['phrase_finals'] >= 5 and p['fifth'] > p['tonic']]
    L += ['', f"Bayati training performances (≥5 phrase ends) whose phrase ends land on the 5th more often than on "
          f"the tonic: {len(flagged)} of {sum(p['phrase_finals'] >= 5 for p in r['data']['performances'])}.", '']
    if flagged:
        L += ['| Performance | Group | Instrument | Phrase ends | tonic | 5th | 4th |', '|---|---|---|---:|---:|---:|---:|']
        for p in sorted(flagged, key=lambda p: -p['fifth']):
            L.append(f"| {p['performance_id']} | {p['group']} | {p['instrument']} | {p['phrase_finals']} | "
                     f"{pct(p['tonic'])} | {pct(p['fifth'])} | {pct(p['fourth'])} |")
    L += ['', '## B. What "ends on tonic" measured', '']
    for maqam, w in r['windows'].items():
        L.append(f"- {maqam}: only {pct(w['window_end_is_phrase_end'])} of the {w['tasks']} human 32-event windows end at a "
                 f"phrase break; their last note is the tonic {pct(w['window_final']['tonic'])} of the time.")
    L += ['', '## C. Generated continuations (saved records, 1x prompts)', '',
          '| System | Maqam | Window-final tonic | Window-final 5th | Phrase-final notes (n) | Phrase-final tonic | Phrase-final 5th | With a break |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for key, s in r['records'].items():
        name, maqam = key.split('|')
        L.append(f"| {name} | {maqam} | {pct(s['window_final']['tonic'])} | {pct(s['window_final']['5th'])} | "
                 f"{s['phrase_final']['n']} | {pct(s['phrase_final']['tonic'])} | {pct(s['phrase_final']['5th'])} | "
                 f"{pct(s['continuations_with_a_break'])} |")
    L += ['', '## C2. Less-common pitch classes by position (prompt, then continuation events 1-8 ... 25-32)', '',
          '| System | Maqam | Prompt | 1-8 | 9-16 | 17-24 | 25-32 | 5th share (all continuation notes) |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for key, e in r['positions'].items():
        name, maqam = key.split('|')
        L.append(f"| {name} | {maqam} | {pct(e['prompt'])} | {pct(e['0-8'])} | {pct(e['8-16'])} | {pct(e['16-24'])} | "
                 f"{pct(e['24-32'])} | {pct(e['fifth'])} |")
    L += ['', '## D. Teacher-forced prediction (no sampling): predicted vs actual pitch-class share', '',
          '| Model | Scope | Notes | tonic pred / actual | 5th pred / actual | 4th pred / actual | less-common pred / actual | pitch bits |',
          '|---|---|---:|---|---|---|---|---:|']
    for model, scopes in r['teacher_forced'].items():
        for scope, e in scopes.items():
            L.append(f"| {model} | {scope} | {e['notes']} | {pct(e['tonic_predicted'])} / {pct(e['tonic_actual'])} | "
                     f"{pct(e['5th_predicted'])} / {pct(e['5th_actual'])} | {pct(e['4th_predicted'])} / {pct(e['4th_actual'])} | "
                     f"{pct(e['rare_predicted'])} / {pct(e['rare_actual'])} | {e['nll_bits']:.3f} |")
    L += ['', '## E. v3 ending at its own first phrase break (16-48 events, seeds 42/43)', '',
          '| Model | Maqam | Samples | Stopped at own break | Mean events | tonic | 4th | 5th | other |', '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for model, per in r['own_endings'].items():
        for maqam, e in per.items():
            f = e['phrase_final']
            L.append(f"| {model} | {maqam} | {e['samples']} | {pct(e['stopped_at_own_break'])} | {e['mean_events']:.1f} | "
                     f"{pct(f['tonic'])} | {pct(f['4th'])} | {pct(f['5th'])} | {pct(f['other'])} |")
    return '\n'.join(L) + '\n'


def run():
    torch.set_num_threads(4)
    package = load_package(DATA)
    tasks = json.loads((DATA / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
    report = {'data': data_statistics(package), 'windows': window_statistics(package, tasks),
              'records': record_statistics(), 'positions': position_profile(), 'teacher_forced': {}, 'own_endings': {},
              'test_set_used': False}
    for name, path in (('lstm_v1', 'models/lstm_v1/best.pt'), ('lstm_v2', 'models/lstm_v2/lstm_v2_long/best.pt')):
        report['teacher_forced'][name] = summarize_teacher_forced(v1_teacher_forced(path))
    for run_name in V3_RUNS:
        model, _ = load(Path('models/v3') / run_name / 'best.pt', expected_vocabulary_sha256=package['vocabulary_sha256'])
        report['teacher_forced'][run_name] = summarize_teacher_forced(v3_teacher_forced(model, package))
        report['own_endings'][run_name] = own_phrase_endings(model, package, tasks)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / 'bayati_diagnostics.json').write_text(json.dumps(report, indent=1, default=float) + '\n', encoding='utf-8')
    (OUTPUT / 'BAYATI_DIAGNOSTICS.md').write_text(markdown(report), encoding='utf-8')
    return report


if __name__ == '__main__':
    run()
    print((OUTPUT / 'BAYATI_DIAGNOSTICS.md').read_text(encoding='utf-8').encode('ascii', 'replace').decode())
