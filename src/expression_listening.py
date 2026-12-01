"""Blinded A/B/C/D listening package for static tuning vs expressive vibrato (validation melodies only).

The SAME notes (a validation prompt followed by its LSTM v1 continuation, seed 42) are rendered four ways:
12-TET, static maqam tuning, vibrato only, tuning + vibrato. Audio uses an offline copy of the studio's
browser synth (triangle + 0.3 x sine an octave up, 8 ms attack, exponential decay), so the only difference
between versions is pitch. File names are random; the answer key is written separately and must not be
shared with listeners. No ratings exist yet: this only prepares the materials.

    python -m src.expression_listening   ->  dist/MAQAM_AI_expression_listening/ (share) + models/expression_listening_v1/PRIVATE_answer_key.json
"""

import csv
import json
from pathlib import Path
import wave

import numpy as np

from src import expression as X
from src import playback as R
from src.microtonal import maqam_tuning as MT

SHARE = Path('dist/MAQAM_AI_expression_listening')
PRIVATE = Path('models/expression_listening_v1')
SR = 44100
RELEASE = 0.12
CONDITIONS = (('12-TET', False, False), ('static tuning', True, False), ('vibrato', False, True), ('tuning + vibrato', True, True))


def synth(notes, cents, bends):
    end = max(n['offset'] for n in notes) + RELEASE + 0.2
    audio = np.zeros(int(end * SR))
    for n, c, b in zip(notes, cents, bends):
        t0, t1 = n['onset'], max(n['offset'], n['onset'] + 0.03)
        t = np.arange(int((t1 - t0 + RELEASE) * SR)) / SR
        knots_t = [0.0] + [p[0] for p in b if p[0] < t1 - t0] + [t1 - t0]
        knots_c = [c] + [c + p[1] for p in b if p[0] < t1 - t0] + [c]
        detune = np.interp(t, knots_t, knots_c)
        freq = 440 * 2 ** ((n['pitch'] - 69 + detune / 100) / 12)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        tri = 2 / np.pi * np.arcsin(np.sin(phase))
        tone = tri + 0.3 * np.sin(2 * phase)
        level = 0.22 * n['velocity'] / 127
        env = np.where(t < 0.008, level * t / 0.008,
                       np.where(t < t1 - t0, level * (0.35 ** ((t - 0.008) / max(0.012, t1 - t0 - 0.008))),
                                level * 0.35 * (0.0001 / (level * 0.35)) ** ((t - (t1 - t0)) / RELEASE)))
        start = int(t0 * SR)
        seg = (tone * env)[:len(audio) - start]
        audio[start:start + len(seg)] += seg
    return audio / (np.abs(audio).max() + 1e-9) * 0.89


def write_wav(path, audio):
    with wave.open(str(path), 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((audio * 32767).astype('<i2').tobytes())


def run():
    from src.duration_decoder import DurationDecoder
    from src import taqasim as T
    from src import taqasim_preprocessing as P
    if (PRIVATE / 'PRIVATE_answer_key.json').exists():
        raise RuntimeError('Package already built; not overwriting')
    vocabulary = json.loads((P.OUTPUT_DIR / 'vocabulary.json').read_text(encoding='utf-8'))
    decoder = DurationDecoder.load(Path('models/playback_duration_v1/decoder_profile.json'), T.sha256((P.OUTPUT_DIR / 'vocabulary.json').read_bytes()))
    profile = X.load_profile()
    perfs = {p['performance_id']: p for p in (json.loads(l) for l in (P.OUTPUT_DIR / 'performances.jsonl').read_text(encoding='utf-8').splitlines())}
    tasks = {t['task_id']: t for t in json.loads((Path(P.CONFIG_DIR) / P.TASK_FREEZE).read_text(encoding='utf-8'))['tasks'] if t['split'] == 'validation'}
    records = [json.loads(l) for l in Path('models/motion_ngram_v1/generation/records.jsonl').open(encoding='utf-8')]
    rng = np.random.default_rng(490)
    chosen = []
    for maqam in ('Rast', 'Bayati'):
        # the first task (sorted) whose continuation actually receives vibrato, so the comparison is not empty
        for r in sorted((r for r in records if r['model'] == 'lstm_v1' and r['seed'] == 42 and r['length'] == 32 and r['maqam'] == maqam),
                        key=lambda r: r['task_id']):
            task, perf = tasks[r['task_id']], perfs[r['performance_id']]
            prompt = perf['tokens'][task['prompt_start']:task['cut']]
            timeline = R.token_timeline(prompt + r['tokens'], maqam, vocabulary['duration_edges_s'], duration_decoder=decoder)
            notes = list(timeline.notes)
            n_prompt = len(R.token_timeline(prompt, maqam, vocabulary['duration_edges_s'], duration_decoder=decoder).notes)
            orn = [{'type': 'none', 'bend': []}] * n_prompt + X.plan(notes[n_prompt:], profile, seed=X.seed_for(notes[n_prompt:]))
            if sum(bool(o['bend']) for o in orn) >= 2:
                chosen.append((maqam, r['task_id'], notes, orn))
                break
    SHARE.mkdir(parents=True, exist_ok=True)
    PRIVATE.mkdir(parents=True, exist_ok=True)
    key, items = [], []
    for maqam, task_id, notes, orn in chosen:
        tonic = vocabulary['tonic_reference_midi'][maqam]
        static = [n['cents'] for n in MT.annotate(notes, maqam, tonic, MT.PROVISIONAL_DIARMAQAR)]
        order = rng.permutation(len(CONDITIONS))
        for slot, ci in enumerate(order):
            name, tuned, vib = CONDITIONS[ci]
            code = f"{maqam[0]}{slot + 1}-{rng.integers(1000, 9999)}"
            write_wav(SHARE / f'{code}.wav', synth(notes, static if tuned else [0.0] * len(notes),
                                                [o['bend'] if vib else [] for o in orn]))
            key.append({'file': f'{code}.wav', 'maqam': maqam, 'task_id': task_id, 'condition': name,
                        'ornamented_notes': sum(bool(o['bend']) for o in orn) if vib else 0})
            items.append({'file': f'{code}.wav', 'melody': maqam})
    (PRIVATE / 'PRIVATE_answer_key.json').write_text(json.dumps(key, indent=2) + '\n', encoding='utf-8')
    with (SHARE / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as h:
        w = csv.writer(h)
        w.writerow(['rater_id', 'arabic_music_experience (none/student/performer/expert)', 'file', 'melody',
                    'naturalness_1to5', 'expressiveness_1to5', 'maqam_intonation_1to5', 'preference_rank_within_melody_1to4', 'comment'])
        for it in items:
            w.writerow(['', '', it['file'], it['melody'], '', '', '', '', ''])
    (SHARE / 'INSTRUCTIONS.md').write_text(
        '# MAQAM AI — playback comparison (about 5 minutes)\n\n'
        'Each melody (one in maqam Rast, one in Bayati) is played four times with the SAME notes and rhythm by a simple synth '
        '(not an oud). The versions differ only in fine pitch: tuning of some notes and small pitch movements inside long notes.\n\n'
        'For every file, please rate from 1 (low) to 5 (high): how natural it sounds, how expressive it sounds, and how well the '
        'intonation fits the maqam. Then rank the four versions of each melody (1 = best). Comments are very welcome.\n\n'
        'There are no right answers, and the versions are in random order. Please do not try to measure the files.\n', encoding='utf-8')
    return key


if __name__ == '__main__':
    print(json.dumps(run(), indent=1))
