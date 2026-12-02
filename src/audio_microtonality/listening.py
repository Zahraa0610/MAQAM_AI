"""Blinded A/B/C tuning listening set (identical notes, timing, timbre and gain; only static cents differ).

    python -m src.audio_microtonality.listening

Melodies: the two existing studio A/B examples (validation prompts + LSTM v1 continuation), read from
models/microtonal_prototype/studio_ab/<name>/12tet.mid. Conditions:
  A  12-TET (no tuning)
  B  existing rule layer (PROVISIONAL_DIARMAQAR: Rast III -46, VII -50, Bayati II -50)
  C  data-driven: Cairo 1932 group medians (Rast III -47.0, Bayati II -46.9; Rast VII -30.5 is
     EXPLORATORY because that degree failed reliability gate G5)
  (D/E are not rendered: neither beat C on held-out artists; see the experiment report.)
Same context guard for B and C. Never both B and C at once. No vibrato (kept independent).
Renders through the verified CC0 guitar path (src.microtonal.render) and re-measures every tuned note.
Writes models/audio_microtonality/listening/ (share/ = blinded files, PRIVATE_answer_key.json kept back).
"""

import json
import random

import numpy as np

from src import playback as PB
from src.audio_microtonality import sources as S
from src.microtonal import maqam_tuning as MT
from src.microtonal import render as MX

OUT = S.OUT / 'listening'
SRC = S.ROOT / 'models' / 'microtonal_prototype' / 'studio_ab'
MELODIES = [('rast', 'Rast', 60), ('bayati', 'Bayati', 62)]

DATA_PROFILE = MT.ContextProfile(
    name='Cairo 1932 measured medians (EXPERIMENTAL)',
    cents={'Rast': {4: -47.0, 11: -30.5}, 'Bayati': {2: -46.9}},
    source='Group medians of tonic-aligned pitch histograms, Cairo Congress 1932 (MaqamNet derived f0, annotated '
           'tonics), docs/AUDIO_MICROTONALITY_EXPERIMENT.md. Rast VII failed gate G5 (exploratory).')


def notes_from(path):
    import mido
    from src import taqasim as T
    return [{'onset': n['onset'], 'offset': n['offset'], 'pitch': n['pitch'], 'velocity': 80}
            for n in T.extract_notes(mido.MidiFile(path))]


def write_shared_gain(paths_audio, target_active_dbfs=-20.0):
    n = max(len(a) for _, a in paths_audio)
    padded = [(p, np.pad(a, (0, n - len(a)))) for p, a in paths_audio]
    ref = padded[0][1]
    peak = max(np.max(np.abs(a)) for _, a in padded)
    active = np.abs(ref) > peak * 0.001
    gain = min(10 ** (target_active_dbfs / 20) / float(np.sqrt(np.mean(ref[active] ** 2))), 10 ** (-1 / 20) / peak)
    for p, a in padded:
        MX._write_raw(p, a * gain)
    return gain


def main(seed=2026):
    if not (SRC / 'rast' / '12tet.mid').exists():
        raise SystemExit('Missing studio A/B melodies; rebuild with `python -m src.microtonal.studio_ab`.')
    bank = PB.SampleBank(MX.GUITAR_SFZ, release_s=0.03)
    rng = random.Random(seed)
    share = OUT / 'share'
    share.mkdir(parents=True, exist_ok=True)
    key, checks = {}, {}
    for name, maqam, tonic in MELODIES:
        notes = notes_from(SRC / name / '12tet.mid')
        cond = {'A_12tet': [{**n, 'cents': 0.0} for n in notes],
                'B_rule': MT.annotate(notes, maqam, tonic, MT.PROVISIONAL_DIARMAQAR),
                'C_data': MT.annotate(notes, maqam, tonic, DATA_PROFILE)}
        audio = {c: MX.render_guitar(v, use_cents=True, bank=bank) for c, v in cond.items()}
        codes = rng.sample(range(100, 1000), len(cond))
        order = list(cond)
        rng.shuffle(order)
        paths = []
        for code, c in zip(codes, order):
            fname = f'{name}_{code}.wav'
            paths.append((share / fname, audio[c]))
            key[fname] = {'melody': name, 'condition': c}
        write_shared_gain(paths)
        for c in ('B_rule', 'C_data'):
            chk = MX.audible_check(cond[c], audio['A_12tet'], audio[c])
            checks[f'{name}:{c}'] = {'notes_checked': chk['measured_notes'],
                                     'retuned': sum(r['expected_cents'] != 0 for r in chk['rows']),
                                     'max_error_cents': chk['max_abs_error_cents']}
        MX.write_microtonal_midi(cond['C_data'], OUT / 'midi' / f'{name}_C_data_pitchbend.mid')
        checks[f'{name}:midi_C'] = MX.verify_midi(OUT / 'midi' / f'{name}_C_data_pitchbend.mid', cond['C_data'])
    (OUT / 'PRIVATE_answer_key.json').write_text(json.dumps(key, indent=1), encoding='utf-8')
    (OUT / 'verification.json').write_text(json.dumps(checks, indent=1, default=str), encoding='utf-8')
    (share / 'INSTRUCTIONS.txt').write_text(
        'Each melody is rendered three times with identical notes, rhythm and instrument (CC0 nylon guitar, not an oud).\n'
        'Only the tuning of some notes differs. For each melody, rate every file 1-5 for "sounds like idiomatic maqam '
        'intonation", then rank the three. Listen on headphones; replay as often as you like.\n'
        'Note: two of the versions differ by only a few cents on most notes; "no audible difference" is a valid answer.\n',
        encoding='utf-8')
    print(json.dumps(checks, indent=1, default=str))


if __name__ == '__main__':
    main()
