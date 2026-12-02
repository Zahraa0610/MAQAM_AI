"""Listening material for Prof. Bakarji (2026-12-03): blind model comparison, tuning/vibrato A/B, curated demo.

    python -m src.final_selection.listening --systems configs/final_selection/listening_systems.json

Outputs
  dist/MAQAM_AI_Bakarji_2026-12-03/            shareable (no answer key)
    1_blind_model_comparison/prompt_<n>_<maqam>/<letter>.wav|.mid   prompt + 1.0 s pause + continuation
    2_tuning_vibrato_AB/<maqam>/<number>.wav|.mid                     same notes, 4 playback conditions
    3_demo_curated/                                                    UNBLINDED, selected by a fixed rule
    EVALUATION_SHEET.md, ratings_template.csv, README.txt
  models/final_selection_v1/listening/PRIVATE_answer_key.json        letters -> systems, statistics, settings

Fixed in configs/final_selection/study_v1.json before any output was seen: 2 Rast + 2 Bayati prompts (first task per
maqam x dataset group among the validation tasks), seed 42, 48 events, the same CC0 guitar, 12-TET, no vibrato, the same
loudness normalisation. Validation data only.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import numpy as np

from src import expression as X
from src import playback as R
from src.final_selection import study as ST
from src.final_selection import systems as SY
from src.microtonal import maqam_tuning as MT
from src.microtonal import render as MR
from src.v3 import representation as V
from src.v3.finetune_listening import choose_tasks

SHARE = Path('dist/MAQAM_AI_Bakarji_2026-12-03')
PRIVATE = Path('models/final_selection_v1/listening')
LENGTH = 48
SEED = 42
PAUSE_S = 1.0
RELEASE_S = 0.15
LETTER_SEED = 20261203
DEMO_SEEDS = tuple(range(42, 50))


# ------------------------------------------------------------------ audio

def guitar_voice_bend(bank, key, static_cents, bend, seconds, velocity):
    """MR.guitar_voice with a time-varying pitch: bend = [(s from onset, cents relative to static)]."""
    region = min(bank.regions, key=lambda r: (0 if r['low'] <= key <= r['high'] else
                                              min(abs(key - r['low']), abs(key - r['high'])), abs(key - r['root'])))
    path = region['sample_path']
    if path not in bank.samples:
        bank.samples[path] = R.read_pcm(path)
    source, source_rate = bank.samples[path]
    sr = MR.SAMPLE_RATE
    gate = max(1, round(seconds * sr))
    release = round(bank.release_s * sr)
    t = np.arange(gate + release) / sr
    if bend:
        knots_t = [0.0] + [p[0] for p in bend] + [seconds, seconds + 10]
        knots_c = [0.0] + [p[1] for p in bend] + [0.0, 0.0]
        cents = static_cents + np.interp(t, knots_t, knots_c)
    else:
        cents = np.full(len(t), static_cents)
    ratio = source_rate / sr * 2 ** ((key + cents / 100 - region['root']) / 12)
    position = np.concatenate(([0.0], np.cumsum(ratio)[:-1]))
    voice = np.interp(position, np.arange(len(source)), source, left=0, right=0)
    if release:
        voice[gate:] *= np.linspace(1, 0, release)
    return voice * (velocity / 127)


def render(notes, bank, use_cents=False, use_bends=False):
    end = max(n['offset'] for n in notes) + 0.4
    audio = np.zeros(round(end * MR.SAMPLE_RATE))
    for n in notes:
        start = round(n['onset'] * MR.SAMPLE_RATE)
        voice = guitar_voice_bend(bank, int(n['pitch']), float(n.get('cents', 0.0)) if use_cents else 0.0,
                                  n.get('bend') if use_bends else None, n['offset'] - n['onset'], n['velocity'])
        count = min(len(voice), len(audio) - start)
        audio[start:start + count] += voice[:count]
    return audio


def join(prompt, continuation):
    shift = prompt.duration_s + PAUSE_S
    notes = [dict(n) for n in prompt.notes] + [{**n, 'onset': n['onset'] + shift, 'offset': n['offset'] + shift}
                                               for n in continuation.notes]
    return sorted(notes, key=lambda n: n['onset']), shift


def absolute_prompt(inputs, task, stretch=1.0):
    p = inputs['validation'][task['performance_id']]
    tl = ST.prompt_timeline(inputs, task, stretch)
    tonic = V.TONIC_REFERENCE[p['maqam']]
    return R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in tl.notes), tl.duration_s, tl.silences)


def write_midi(notes, path, marker_s, use_cents=False):
    MR.write_microtonal_midi(notes, path, program=24, marker_s=marker_s, use_cents=use_cents)
    return path


def continuation(inputs, runner, spec, task, seed, length=LENGTH, stretch=1.0):
    if spec.get('kind') == 'human':
        return ST.human_reference(inputs, task, length, stretch)['timeline'], None
    result = runner(task, seed, stretch, length)
    tl = result['timeline']
    info = None
    if spec.get('pace_match'):
        tl, info = SY.pace_matched(ST.prompt_timeline(inputs, task, stretch), tl)
    return tl, {'tokens': result['raw_tokens'], 'latency_s': result['latency'],
                'pace_factor': info.factor if info else None}


def check_timeline(notes):
    s = sorted(notes, key=lambda n: n['onset'])
    overlaps = sum(b['onset'] < a['offset'] - 1e-9 for a, b in zip(s, s[1:]))
    nonpos = sum(n['offset'] <= n['onset'] for n in s)
    if overlaps or nonpos:
        raise RuntimeError(f'invalid timeline: {overlaps} overlaps, {nonpos} non-positive notes')


# ------------------------------------------------------------------ build

def build(system_specs, recommended, isolation=None):
    if (PRIVATE / 'PRIVATE_answer_key.json').exists() or SHARE.exists():
        raise RuntimeError('Package already built; move it away to rebuild (never overwritten)')
    inputs = ST.load_inputs()
    import torch
    torch.set_num_threads(1)
    cache = {}
    runners = {s['name']: (ST.make_runner(inputs, s, cache) if s.get('kind') != 'human' else None) for s in system_specs}
    bank = R.SampleBank(MR.GUITAR_SFZ, release_s=RELEASE_S)
    tasks = choose_tasks(inputs['tasks'], inputs['validation'], per_cell=1)
    tasks = sorted(tasks, key=lambda t: (inputs['validation'][t['performance_id']]['maqam'] != 'Rast', t['task_id']))
    rng = np.random.default_rng(LETTER_SEED)
    key = {'settings': {'length_events': LENGTH, 'seed': SEED, 'pause_s': PAUSE_S, 'instrument': 'CC0 FreePats nylon guitar',
                        'tuning': '12-TET', 'vibrato': False, 'loudness': 'each file normalised to -20 dBFS active RMS',
                        'systems': system_specs, 'test_set_used': False},
           'prompts': []}
    blind = SHARE / '1_blind_model_comparison'
    for number, task in enumerate(tasks, 1):
        p = inputs['validation'][task['performance_id']]
        maqam = p['maqam']
        prompt = absolute_prompt(inputs, task)
        folder = blind / f'prompt_{number}_{maqam}'
        folder.mkdir(parents=True, exist_ok=True)
        letters = list('ABCDE'[:len(system_specs)])
        order = rng.permutation(len(system_specs))
        entry = {'prompt': number, 'maqam': maqam, 'task_id': task['task_id'], 'performance_id': task['performance_id'],
                 'dataset_group': p['dataset_group'], 'instrument': p.get('instrument'), 'versions': {}}
        prompt_notes = [dict(n) for n in prompt.notes]
        R.write_wav(folder / 'prompt_only.wav', render(prompt_notes, bank))
        for letter, idx in zip(letters, order):
            spec = system_specs[idx]
            tl, meta = continuation(inputs, runners[spec['name']], spec, task, SEED)
            notes, shift = join(prompt, tl)
            check_timeline(notes)
            R.write_wav(folder / f'{letter}.wav', render(notes, bank))
            write_midi(notes, folder / f'{letter}.mid', shift)
            entry['versions'][letter] = {'system': spec['name'], 'label': spec.get('label', spec['name']),
                                         'continuation_notes': len(tl.notes), 'continuation_s': round(tl.duration_s, 2),
                                         **(meta or {})}
        key['prompts'].append(entry)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    (PRIVATE / 'PRIVATE_answer_key.json').write_text(json.dumps(key, indent=1, default=float) + '\n', encoding='utf-8')
    blind_ids = {t['task_id'] for t in tasks}
    ab_key = build_tuning_ab(inputs, cache, recommended, blind_ids, bank)
    demo_key = build_demo(inputs, cache, recommended, bank, blind_ids)
    (PRIVATE / 'PRIVATE_tuning_ab_key.json').write_text(json.dumps(ab_key, indent=1, default=float) + '\n', encoding='utf-8')
    (PRIVATE / 'demo_selection.json').write_text(json.dumps(demo_key, indent=1, default=float) + '\n', encoding='utf-8')
    write_sheets(key, ab_key, len(system_specs))
    if isolation:
        iso = build_isolation(inputs, cache, isolation, bank, {t['task_id'] for t in tasks})
        (PRIVATE / 'isolation.json').write_text(json.dumps(iso, indent=1, default=float) + '\n', encoding='utf-8')
    return key


def build_isolation(inputs, cache, specs, bank, used_task_ids):
    """Optional, UNBLINDED: same prompt and seed; v1 / v1-pitch + v3-rhythm / v3. Uses prompts NOT in the blind set."""
    folder = SHARE / '4_optional_pitch_vs_rhythm'
    folder.mkdir(parents=True, exist_ok=True)
    pool = [t for t in choose_tasks(inputs['tasks'], inputs['validation'], per_cell=2) if t['task_id'] not in used_task_ids]
    out = []
    for maqam in ('Rast', 'Bayati'):
        task = next(t for t in pool if inputs['validation'][t['performance_id']]['maqam'] == maqam)
        prompt = absolute_prompt(inputs, task)
        for number, spec in enumerate(specs, 1):
            tl, meta = continuation(inputs, ST.make_runner(inputs, spec, cache), spec, task, SEED)
            notes, shift = join(prompt, tl)
            check_timeline(notes)
            stem = f"{maqam}_{number}_{spec['file_label']}"
            R.write_wav(folder / f'{stem}.wav', render(notes, bank))
            write_midi(notes, folder / f'{stem}.mid', shift)
            out.append({'maqam': maqam, 'task_id': task['task_id'], 'file': stem, 'system': spec['name']})
    (folder / 'README.txt').write_text(
        'OPTIONAL, UNBLINDED - why does v3 sound different from v1?\n\n'
        '1 = LSTM v1 alone (its pitches, its 8 duration classes, always legato)\n'
        '2 = pitches chosen by LSTM v1, but note lengths, rests and legato/detached articulation chosen by v3\n'
        '3 = LSTM v3 alone\n'
        'Same prompt, seed, instrument and 12-tone tuning. If 2 sounds closer to 3 than to 1, the difference is mostly\n'
        'rhythm and articulation; if 2 sounds closer to 1, it is mostly pitch choice. Prompts differ from folder 1.\n',
        encoding='utf-8')
    return out


def tuned_versions(joined, prompt_count, maqam, profile):
    tonic = V.TONIC_REFERENCE[maqam]
    static = [n['cents'] for n in MT.annotate(joined, maqam, tonic, MT.PROVISIONAL_DIARMAQAR)]
    cont = joined[prompt_count:]
    orn = X.plan(cont, profile, seed=X.seed_for(cont), static_cents=static[prompt_count:])
    bends = [[] for _ in range(prompt_count)] + [o['bend'] for o in orn]
    out = {}
    for name, use_t, use_v in (('12-TET', False, False), ('maqam tuning', True, False),
                               ('vibrato', False, True), ('maqam tuning + vibrato', True, True)):
        out[name] = ([{**n, 'cents': (c if use_t else 0.0), 'bend': (b if use_v else [])}
                      for n, c, b in zip(joined, static, bends)], use_t, use_v)
    return out, sum(bool(o['bend']) for o in orn), sum(abs(c) > 0 for c in static)


def build_tuning_ab(inputs, cache, recommended, blind_ids, bank):
    profile = X.load_profile()
    if profile is None:
        raise RuntimeError('vibrato profile missing (models/pitchbend_v1/expression_profile.json)')
    runner = ST.make_runner(inputs, recommended, cache)
    rng = np.random.default_rng(LETTER_SEED + 1)
    key = {'system': recommended, 'note': 'same notes in every condition; tuning = provisional DiArMaqAr offsets with '
                                          'context guard (studio toggle); vibrato = training-derived profile (studio toggle)',
           'selection': 'Fixed rule: among validation prompts NOT used in the blind comparison (3 per maqam x group), at the '
                        'original pace and 2x slower (v3 follows tempo), seed 42, keep the example where the layers '
                        'change the most notes (retuned + vibrato). Chosen so the effect is audible; not a model comparison.',
           'items': []}
    pool = [t for t in choose_tasks(inputs['tasks'], inputs['validation'], per_cell=3) if t['task_id'] not in blind_ids]
    for maqam in ('Rast', 'Bayati'):
        best = None
        for task in [t for t in pool if inputs['validation'][t['performance_id']]['maqam'] == maqam]:
            for stretch in (1.0, 2.0):
                prompt = absolute_prompt(inputs, task, stretch)
                tl, _ = continuation(inputs, runner, recommended, task, SEED, stretch=stretch)
                joined, shift = join(prompt, tl)
                versions, ornamented, tuned = tuned_versions(joined, len(prompt.notes), maqam, profile)
                score = tuned + ornamented
                if best is None or score > best[0]:
                    best = (score, task, stretch, prompt, tl, joined, shift, versions, ornamented, tuned)
        _, task, stretch, prompt, tl, joined, shift, versions, ornamented, tuned = best
        folder = SHARE / '2_tuning_vibrato_AB' / maqam
        folder.mkdir(parents=True, exist_ok=True)
        order = rng.permutation(4)
        names = list(versions)
        item = {'maqam': maqam, 'task_id': task['task_id'], 'prompt_speed': '2x slower' if stretch == 2.0 else 'original',
                'ornamented_notes': ornamented, 'retuned_notes': tuned,
                'continuation_notes': len(tl.notes), 'files': {}}
        for number, idx in enumerate(order, 1):
            notes, use_t, use_v = versions[names[idx]]
            R.write_wav(folder / f'{number}.wav', render(notes, bank, use_t, use_v))
            write_midi(notes, folder / f'{number}.mid', shift, use_cents=use_t or use_v)
            item['files'][str(number)] = names[idx]
        key['items'].append(item)
    (SHARE / '2_tuning_vibrato_AB' / 'README.txt').write_text(
        'Same notes, four playback conditions (12-tone, maqam tuning, vibrato, both), numbered in shuffled order.\n'
        'The examples were chosen by a fixed rule as the validation continuations where these layers change the most notes,\n'
        'so the effect is audible; some are at half the original pace (the model follows the tempo of the opening).\n'
        'Vibrato only applies to notes longer than one vibrato cycle (~0.23 s), so at the fast pace of most Taqasim it is rare.\n'
        + ''.join(f"{i['maqam']}: {i['prompt_speed']} pace, {i['retuned_notes']} notes retuned, {i['ornamented_notes']} with vibrato\n"
                  for i in key['items']), encoding='utf-8')
    return key


def demo_score(row):
    """Fixed rule for the curated folder (not a quality claim): reject loops/wandering, then most typical output."""
    if row['longest_pitch_loop'] > 4 or row['outside_prompt_register'] > 0.30 or row['repeated_pitch_4gram'] > 0.30:
        return None
    return abs(row['repeated_pitch_4gram'] - 0.15) + abs(row['outside_prompt_register'] - 0.25) + 0.1 * row['abs_register_drift']


def build_demo(inputs, cache, recommended, bank, blind_ids):
    profile = X.load_profile()
    runner = ST.make_runner(inputs, recommended, cache)
    tasks = [t for t in choose_tasks(inputs['tasks'], inputs['validation'], per_cell=3) if t['task_id'] not in blind_ids]
    folder = SHARE / '3_demo_curated'
    folder.mkdir(parents=True, exist_ok=True)
    chosen = []
    for task in tasks:
        p = inputs['validation'][task['performance_id']]
        maqam = p['maqam']
        prompt = absolute_prompt(inputs, task)
        prompt_pseudo = ST.pseudo_tokens(p['arrays'], task['prompt_start'], task['cut'])
        best = None
        for seed in DEMO_SEEDS:
            tl, meta = continuation(inputs, runner, recommended, task, seed)
            tokens = V.events_to_v1_like(meta['tokens']) if recommended['kind'] != 'v1' else meta['tokens']
            row = ST.S.row({}, 'demo', seed, LENGTH, prompt_pseudo, tokens, maqam, inputs['profiles'],
                           inputs['train_pitch'], 0.0)
            score = demo_score(row)
            if score is not None and (best is None or score < best[0]):
                best = (score, seed, tl)
        if best is None:
            continue
        score, seed, tl = best
        joined, shift = join(prompt, tl)
        check_timeline(joined)
        versions, _, _ = tuned_versions(joined, len(prompt.notes), maqam, profile)
        stem = f"{maqam}_{p['dataset_group']}_{task['task_id'].split(':')[1]}_{task['task_id'].split(':')[2]}_seed{seed}"
        for name, (notes, use_t, use_v) in versions.items():
            if name in ('12-TET', 'maqam tuning + vibrato'):
                tag = '12tet' if name == '12-TET' else 'tuned_vibrato'
                R.write_wav(folder / f'{stem}_{tag}.wav', render(notes, bank, use_t, use_v))
                write_midi(notes, folder / f'{stem}_{tag}.mid', shift, use_cents=use_t or use_v)
        chosen.append({'task_id': task['task_id'], 'maqam': maqam, 'seed': seed, 'score': score, 'stem': stem})
    (folder / 'README.txt').write_text(
        'CURATED DEMONSTRATION EXAMPLES - NOT AN UNBIASED EVALUATION\n\n'
        f"System: {recommended.get('label', recommended['name'])}. Validation prompts NOT used in folder 1.\n"
        f'For each prompt, {len(DEMO_SEEDS)} continuations (seeds {DEMO_SEEDS[0]}-{DEMO_SEEDS[-1]}, 48 events) were generated and\n'
        'ONE was kept by a fixed automatic rule: discard loops > 4 repeats, > 30% notes outside the prompt register or\n'
        '> 30% repeated 4-grams; then keep the output whose repetition and register use are closest to typical human\n'
        'values. Nobody listened before selecting. Each example is given in 12-TET and with the experimental maqam\n'
        'tuning + vibrato. Please listen and replace any example you find weak before presenting.\n', encoding='utf-8')
    return {'system': recommended, 'rule': demo_score.__doc__, 'chosen': chosen}


SHEET = """# MAQAM AI - listening session with Prof. Joseph Bakarji (3 December 2026)

About 10 minutes. Thank you!

## Part 1 - Blind comparison of continuations (folder 1_blind_model_comparison)

Each folder holds one human melody (prompt) from our validation data, then a 1-second pause, then a continuation.
`prompt_only.wav` is the opening alone. Versions {letters} use the **same opening, instrument, loudness and tuning (12-tone,
no vibrato)**; only the continuation differs. One version may be the musician's real continuation. Letters are shuffled
in every folder.

For each folder, please:
1. **Rank** the versions from most to least preferred (overall musical preference).
2. Optionally rate each 1-5 (5 = best):
   - **Melodic coherence**: continues the opening naturally and goes somewhere (not aimless, not just repetition)
   - **Maqam authenticity**: sounds idiomatic in Rast / Bayati
   - **Rhythmic naturalness**: natural note lengths, pace and phrasing
   - **Expressiveness**: articulation, contour, musical interest
   - **Overall preference**
3. A short comment (what works, what sounds wrong).

| Prompt | Ranking (best -> worst) | Comments |
|---|---|---|
| 1 Rast | | |
| 2 Rast | | |
| 3 Bayati | | |
| 4 Bayati | | |

Detailed ratings can go in `ratings_template.csv` (one row per prompt x version).

**Optional:** in each folder, which version (if any) do you think is the real musician?

## Part 2 - Tuning and vibrato (folder 2_tuning_vibrato_AB)

The SAME notes are played four ways (12-tone; maqam quarter-tone tuning; vibrato; tuning + vibrato), in shuffled order 1-4,
for one Rast and one Bayati example. These are playback layers only: they never change which notes are played.

| | Rast | Bayati |
|---|---|---|
| Most idiomatic version (1-4) | | |
| Least idiomatic version (1-4) | | |
| Are the half-flat notes (Rast E and B, Bayati E) placed well? too high / right / too low | | |
| Does the vibrato sound natural? too much / right / too little | | |

## Part 3 - Questions (open discussion)

1. Which version would you most want to use as a starting point when composing? Why?
2. Do any versions sound mechanical in rhythm? Is it the note lengths, the pace, or the phrasing?
3. In Bayati, do you hear the Hijaz/Saba colours of the opening carried into the continuation, or do they fade?
4. Should the demonstration use 12-tone playback, maqam tuning, or tuning + vibrato?
5. Anything that would make a musician distrust the system?
6. (If time) folder 4: does version 2 sound closer to version 1 or to version 3?

Your feedback will be recorded as one expert's informal opinion, not as a statistical result.
"""


def write_sheets(key, ab_key, n_versions):
    letters = ', '.join('ABCDE'[:n_versions])
    (SHARE / 'EVALUATION_SHEET.md').write_text(SHEET.replace('{letters}', letters), encoding='utf-8')
    with (SHARE / 'ratings_template.csv').open('w', newline='', encoding='utf-8') as h:
        w = csv.writer(h)
        w.writerow(['prompt', 'maqam', 'version', 'rank', 'melodic_coherence', 'maqam_authenticity', 'rhythmic_naturalness',
                    'expressiveness', 'overall_preference', 'is_human_guess', 'comment'])
        for e in key['prompts']:
            for letter in sorted(e['versions']):
                w.writerow([e['prompt'], e['maqam'], letter] + [''] * 8)
        for item in ab_key['items']:
            for number in sorted(item['files']):
                w.writerow([f"tuning_AB_{item['maqam']}", item['maqam'], number] + [''] * 8)
    (SHARE / 'README.txt').write_text(
        'MAQAM AI - material for Prof. Bakarji, 3 December 2026\n\n'
        '1_blind_model_comparison  blind; letters shuffled; answer key kept by the team\n'
        '2_tuning_vibrato_AB       same notes, 4 playback conditions, shuffled numbers\n'
        '3_demo_curated            UNBLINDED curated examples of the recommended system (not an evaluation)\n'
        '4_optional_pitch_vs_rhythm  UNBLINDED, only if time: is the v1/v3 difference pitch or rhythm?\n'
        'EVALUATION_SHEET.md       questions and ranking table; ratings_template.csv for detailed scores\n\n'
        'All prompts come from our validation performances (Taqasim dataset, Dr. Fadi Al-Ghawanmeh), never the test set.\n'
        'Instrument: CC0 nylon guitar samples (no licensed oud samples were available). MIDI files are included;\n'
        'tuned MIDI uses pitch bend (range +/-2 semitones).\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--systems', required=True, help='JSON: {"systems": [...], "recommended": {...}}')
    args = parser.parse_args()
    cfg = json.loads(Path(args.systems).read_text(encoding='utf-8'))
    key = build(cfg['systems'], cfg['recommended'], cfg.get('isolation'))
    print(json.dumps(key, indent=1, default=float)[:3000])
