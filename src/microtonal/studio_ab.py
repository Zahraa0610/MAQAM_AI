"""A/B listening set produced through the INTEGRATED studio path (src.inference.ContinuationService).

    app/backend/.venv/Scripts/python.exe -m src.microtonal.studio_ab

For each prompt, one generation (studio default model and preset, fixed seed) is exported twice
from the SAME API response: the default 12-TET files and the optional experimental-tuning files.
Notes, timing, instrument (CC0 FreePats nylon guitar) and gain are identical; only cents differ.
Prompts are excerpts of frozen VALIDATION performances (never the test split).
Writes only models/microtonal_prototype/studio_ab/.
"""

import base64
import io
import json
from pathlib import Path

import mido

from src import playback as R
from src.microtonal import render as MX

OUT = Path('models/microtonal_prototype/studio_ab')
PROMPTS = [('rast', 'Rast', 'taqasim:0202:cut00036'), ('bayati', 'Bayati', 'taqasim:0073:cut00270')]


def prompt_midi(task_id):
    tasks = {t['task_id']: t for t in json.loads(Path('configs/taqasim_v1/continuation_tasks.json')
                                                 .read_text(encoding='utf-8'))['tasks']}
    task = tasks[task_id]
    if task['split'] != 'validation':
        raise RuntimeError('A/B prompts must come from the validation split')
    for line in Path('data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines():
        p = json.loads(line)
        if p['performance_id'] == task['performance_id']:
            break
    ev = p['events']
    ref = p['tonic_reference_midi']
    notes = [{'onset': ev['onset_s'][i], 'offset': ev['offset_s'][i], 'pitch': ref + ev['pitch_offset'][i], 'velocity': 80}
             for i in range(max(0, task['cut'] - 64), task['cut']) if ev['kind'][i] == 'note']
    t0 = notes[0]['onset']
    notes = [{**n, 'onset': n['onset'] - t0, 'offset': n['offset'] - t0} for n in notes]
    return MX.microtonal_midi_bytes(notes, use_cents=False), task


def main(seed=42, length=32):
    from app.backend.service import InferenceService
    engine = InferenceService().engine()
    bank = R.SampleBank(MX.GUITAR_SFZ, release_s=0.03)
    summary = {}
    for name, maqam, task_id in PROMPTS:
        data, task = prompt_midi(task_id)
        body = engine.continue_midi(data, maqam, length=length, candidates=1, seed=seed)
        cand, tuning = body['candidates'][0], body['candidates'][0]['maqam_tuning']
        start = body['prompt']['duration_s']
        notes = ([{**n, 'cents': c} for n, c in zip(body['prompt']['notes'], tuning['prompt_cents'])]
                 + [{**n, 'onset': n['onset'] + start, 'offset': n['offset'] + start, 'cents': c}
                    for n, c in zip(cand['notes'], tuning['cents'])])
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        plain_midi = base64.b64decode(cand['combined_midi_base64'])
        tuned_midi = base64.b64decode(tuning['combined_midi_base64'])
        (folder / '12tet.mid').write_bytes(plain_midi)
        (folder / 'maqam_tuning.mid').write_bytes(tuned_midi)
        check = MX.verify_midi(tuned_midi, notes)
        if not check['ok'] or any(m.type == 'pitchwheel' for m in mido.MidiFile(file=io.BytesIO(plain_midi))):
            raise RuntimeError(f'MIDI verification failed for {name}: {check}')
        a, b = MX.render_guitar(notes, False, bank), MX.render_guitar(notes, True, bank)
        loud = MX.write_pair(folder / 'guitar_12tet.wav', folder / 'guitar_maqam_tuning.wav', a, b)
        MX.write_ab(folder / 'guitar_AB_12tet_then_maqam.wav', a, b)
        audible = MX.audible_check([{**n, 'degree': ''} for n in notes], a, b)
        summary[name] = {'maqam': maqam, 'validation_task': task_id, 'model': body['model'], 'preset': body['preset'],
                         'seed': seed, 'prompt_notes': len(body['prompt']['notes']), 'continuation_notes': len(cand['notes']),
                         'retuned_total': tuning['retuned'], 'retuned_in_continuation': sum(c != 0 for c in tuning['cents']),
                         'guarded': tuning['guarded'], 'continuation_starts_s': round(start, 2),
                         'ab_maqam_version_starts_s': round(len(a) / R.SAMPLE_RATE + 1.5, 2),
                         'midi_check': check, 'loudness_active_rms_dbfs': loud['active_rms_dbfs'],
                         'measured_shift_max_error_cents': audible['max_abs_error_cents'],
                         'profile': body['maqam_tuning_profile']['name'], 'expert_reviewed': False}
        print(name, {k: summary[name][k] for k in ('retuned_total', 'retuned_in_continuation', 'guarded',
                                                    'measured_shift_max_error_cents', 'loudness_active_rms_dbfs')})
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
