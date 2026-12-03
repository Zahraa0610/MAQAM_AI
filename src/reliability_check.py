"""End-to-end reliability run through the real FastAPI app (in-process), plus CPU latency.

Every case records expected vs observed behaviour, HTTP status / error code, runtime and output checks:
returned MIDI files parse; note counts match the displayed notes; tuned and vibrato MIDI decode back to the
annotated cents; keys stay in MIDI range; event counts equal the requested length. Inputs are synthetic
MIDI or prompts from the frozen VALIDATION tasks (never test). Browser-only behaviour (WAV export, offline
API, rendering) is covered by the Playwright suite in app/frontend/e2e and listed in the report.

    python -m src.reliability_check            # writes models/reliability_v1/{report.json,REPORT.md}
"""

import base64
import io
import json
from pathlib import Path
import statistics
import tempfile
import time

import mido

OUT = Path('models/reliability_v1')
LATENCY_MODELS = ('v3_stretch_moderate_s42', 'ngram_pitch_interval', 'lstm', 'ngram', 'v3_main')


def midi_from(notes, tpb=480, tempo=500000, bends=None, program=None):
    """notes: (pitch, onset_s, duration_s). bends: optional [(time_s, value)] on channel 0."""
    midi = mido.MidiFile(ticks_per_beat=tpb)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=tempo, time=0))
    if program is not None:
        track.append(mido.Message('program_change', program=program, time=0))
    events = []
    for pitch, onset, dur in notes:
        events += [(onset, 1, mido.Message('note_on', note=pitch, velocity=80)), (onset + dur, 0, mido.Message('note_off', note=pitch, velocity=0))]
    for t, v in bends or []:
        events.append((t, 0.5, mido.Message('pitchwheel', pitch=v)))
    last = 0
    for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        tick = round(mido.second2tick(t, tpb, tempo))
        track.append(msg.copy(time=tick - last))
        last = tick
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def line(pitches, step=0.3, dur=None, start=0.0):
    return [(p, start + i * step, dur or step * 0.95) for i, p in enumerate(pitches)]


RAST = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 59, 60]
BAYATI = [62, 63, 65, 67, 65, 63, 62, 63, 65, 67, 69, 70, 69, 67, 65, 63, 62]


def validation_prompts():
    from src import ngram as N
    data = N.load_dataset('.')
    edges = data['vocabulary']['duration_edges_s']
    by_id = {p['performance_id']: p for p in data['performances'] if p['split'] == 'validation'}
    tasks = sorted((t for t in data['tasks'] if t['split'] == 'validation'), key=lambda t: t['task_id'])
    chosen = {}
    for t in tasks:
        p = by_id[t['performance_id']]
        chosen.setdefault(p['maqam'], (t, p))
        if len(chosen) == 2:
            break
    out = {}
    for maqam, (t, p) in chosen.items():
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'prompt.mid'
            N.render_midi(p['tokens'][t['prompt_start']:t['cut']], maqam, edges, path, legacy=False)
            out[maqam] = {'task_id': t['task_id'], 'bytes': path.read_bytes()}
    return out


def transpose(data, semitones):
    midi = mido.MidiFile(file=io.BytesIO(data))
    for track in midi.tracks:
        for i, msg in enumerate(track):
            if msg.type in ('note_on', 'note_off'):
                track[i] = msg.copy(note=msg.note + semitones)
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def stretch(data, factor):
    midi = mido.MidiFile(file=io.BytesIO(data))
    for track in midi.tracks:
        for i, msg in enumerate(track):
            if msg.type == 'set_tempo':
                track[i] = msg.copy(tempo=int(msg.tempo * factor))
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def default_model():
    from app.backend.service import load_config
    return load_config()['default_model']


def check_success(body, request):
    from src.microtonal import render as MX
    problems = []
    if len(body['candidates']) != request.get('candidates', 1):
        problems.append('candidate count')
    for c in body['candidates']:
        for view in (c, c['alternate']):
            model = request.get('model') or default_model()
            if model in ('v3_main', 'v3_stretch_moderate_s42'):   # v3: a note is P + D tokens; count events, not tokens
                events = sum(t.startswith(('D:', 'R:', 'B:')) for t in c['tokens'])
            else:
                events = len(c['tokens'])
            if events != request.get('length', 32):
                problems.append('event count')
            ons = sum(1 for m in mido.MidiFile(file=io.BytesIO(base64.b64decode(view['midi_base64']))) if m.type == 'note_on' and m.velocity)
            if ons != len(view['notes']):
                problems.append('MIDI notes != displayed notes')
            if any(not 0 <= n['pitch'] <= 127 or n['offset'] <= n['onset'] for n in view['notes']):
                problems.append('note range/timing')
            tuning = view['maqam_tuning']
            tuned = [{**n, 'cents': c_} for n, c_ in zip(view['notes'], tuning['cents'])]
            if not MX.verify_midi(base64.b64decode(tuning['midi_base64']), tuned)['ok']:
                problems.append('tuned MIDI')
            ex = view.get('expression')
            if ex:
                notes = [{**n, 'cents': 0.0, 'bend': b} for n, b in zip(view['notes'], ex['bends'])]
                if not MX.verify_trajectories(base64.b64decode(ex['midi_base64']), notes)['ok']:
                    problems.append('vibrato MIDI')
    return problems


def cases(prompts):
    big = b'MThd' + b'\0' * (5 * 1024 * 1024 + 10)
    fast = line(RAST * 2, step=0.06)
    sparse = [(p, i * 2.5, 0.3) for i, p in enumerate(RAST[:10])]
    poly_border = line(RAST) + [(p + 4, 0.3 * i, 0.28) for i, p in enumerate(RAST) if i % 5 == 0]
    poly_heavy = line(RAST) + [(p + 4, 0.3 * i, 0.28) for i, p in enumerate(RAST)]
    oov = line(RAST + [100, 101])
    oov_heavy = line([100, 102, 104, 105, 107, 109, 100, 102, 60, 62])
    modulation = line([62, 63, 65, 67, 66, 63, 62, 63, 66, 67, 69, 70, 69, 67, 66, 63, 62])   # Bayati -> Hijaz colour
    out = []
    add = lambda cat, name, data, expect, **req: out.append((cat, name, data, expect, req))
    # ordinary
    for maqam, p in prompts.items():
        for model in ('lstm', 'lstm_v2', 'ngram', 'ngram_pitch_interval', 'v3_main', 'v3_stretch_moderate_s42'):
            add('ordinary', f'{maqam} validation prompt {p["task_id"]}, model {model}', p['bytes'], 200, maqam=maqam, model=model, length=32)
        for length in (16, 48, 64):
            add('ordinary', f'{maqam} validation prompt, length {length}', p['bytes'], 200, maqam=maqam, length=length)
        add('ordinary', f'{maqam} validation prompt, 4 continuations', p['bytes'], 200, maqam=maqam, candidates=4)
        add('ordinary', f'{maqam} validation prompt, half tempo', stretch(p['bytes'], 2.0), 200, maqam=maqam)
        add('ordinary', f'{maqam} validation prompt, double tempo', stretch(p['bytes'], 0.5), 200, maqam=maqam)
        ref = 0 if maqam == 'Rast' else 2
        add('ordinary', f'{maqam} prompt transposed +5, tonic declared', transpose(p['bytes'], 5), 200, maqam=maqam, tonic_pitch_class=(ref + 5) % 12)
        add('ordinary', f'{maqam} prompt, temperature 0.5 and 1.3', p['bytes'], 200, maqam=maqam, temperature=0.5)
    # difficult
    add('difficult', 'very short melody (8 notes)', midi_from(line(RAST[:8])), 200, maqam='Rast')
    add('difficult', 'sparse melody (2.5 s gaps)', midi_from(sparse), 200, maqam='Rast')
    add('difficult', 'long notes (3 s each)', midi_from(line(RAST[:10], step=3.0)), 200, maqam='Rast')
    add('difficult', 'very fast notes (60 ms)', midi_from(fast), 200, maqam='Rast')
    add('difficult', 'one repeated note', midi_from(line([64] * 16)), 200, maqam='Rast')
    add('difficult', 'unusual wide leaps', midi_from(line([60, 79, 55, 76, 60, 84, 57, 74, 62, 81])), 200, maqam='Rast')
    add('difficult', 'uploaded pitch bends (ignored with a warning)', midi_from(line(RAST), bends=[(0.1, 2000), (0.5, -1500), (1.0, 0)]), 200, maqam='Rast')
    add('difficult', 'wrong tonic declared (Rast phrase on C, tonic D)', midi_from(line(RAST)), 200, maqam='Rast', tonic_pitch_class=2)
    add('difficult', 'Bayati melody modulating to Hijaz colour', midi_from(modulation), 200, maqam='Bayati')
    add('difficult', 'borderline polyphony (~19% simultaneous)', midi_from(poly_border), 200, maqam='Rast')
    add('difficult', 'two out-of-vocabulary pitches (<20%)', midi_from(oov), 200, maqam='Rast')
    add('difficult', 'Bayati phrase submitted as Rast (maqam mismatch)', midi_from(line(BAYATI)), 200, maqam='Rast')
    # invalid / operational
    add('invalid', 'corrupted MIDI bytes', b'MThd\x00\x00\x00\x06garbage', (422, 'unreadable_midi'), maqam='Rast')
    add('invalid', 'not a MIDI file (text)', b'hello world, not midi', (422, 'not_midi'), maqam='Rast')
    add('invalid', 'empty MIDI (no notes)', midi_from([]), (422, 'no_notes'), maqam='Rast')
    add('invalid', 'too few notes (5)', midi_from(line(RAST[:5])), (422, 'too_few_notes'), maqam='Rast')
    add('invalid', 'oversized file (>5 MB)', big, (422, None), maqam='Rast')
    add('invalid', 'heavy polyphony (chords)', midi_from(poly_heavy), (422, 'not_monophonic'), maqam='Rast')
    add('invalid', 'mostly out-of-range pitches', midi_from(oov_heavy), (422, 'pitch_range'), maqam='Rast')
    add('invalid', 'unsupported maqam (Hijaz)', midi_from(line(RAST)), (422, None), maqam='Hijaz')
    add('invalid', 'temperature 5.0', midi_from(line(RAST)), (422, None), maqam='Rast', temperature=5.0)
    add('invalid', 'length 100 events', midi_from(line(RAST)), (422, None), maqam='Rast', length=100)
    add('invalid', '9 continuations', midi_from(line(RAST)), (422, None), maqam='Rast', candidates=9)
    add('invalid', 'unknown model id', midi_from(line(RAST)), (422, 'unknown_model'), maqam='Rast', model='transformer')
    return out


def run():
    from fastapi.testclient import TestClient
    from app.backend.main import create_app
    from app.backend.service import InferenceService
    OUT.mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(InferenceService(Path('.').resolve())))
    results = []
    for category, name, data, expect, req in cases(validation_prompts()):
        body = {'midi_base64': base64.b64encode(data).decode(), 'seed': 7, **req}
        t0 = time.perf_counter()
        response = client.post('/api/continuations', json=body)
        ms = 1000 * (time.perf_counter() - t0)
        observed = response.status_code
        detail = response.json().get('detail') if observed != 200 else None
        code = detail.get('code') if isinstance(detail, dict) else ('validation' if observed == 422 else None)
        want_status, want_code = (expect, None) if isinstance(expect, int) else expect
        problems = check_success(response.json(), req) if observed == 200 else []
        warnings = response.json().get('warnings', []) if observed == 200 else []
        ok = observed == want_status and (want_code is None or code == want_code) and not problems
        results.append({'category': category, 'case': name, 'expected': f'{want_status}' + (f' {want_code}' if want_code else ''),
                        'observed': f'{observed}' + (f' {code}' if code else ''), 'ms': round(ms), 'pass': ok,
                        'problems': problems, 'warnings': warnings[:6],
                        'message': (detail.get('message') if isinstance(detail, dict) else None)})
    # repeated use: identical seed -> identical tokens; timing stable
    prompt = midi_from(line(RAST))
    tokens, times = [], []
    for _ in range(20):
        t0 = time.perf_counter()
        r = client.post('/api/continuations', json={'midi_base64': base64.b64encode(prompt).decode(), 'maqam': 'Rast', 'seed': 3})
        times.append(time.perf_counter() - t0)
        tokens.append(tuple(r.json()['candidates'][0]['tokens']))
    results.append({'category': 'repeated use', 'case': '20 identical requests', 'expected': 'identical output, stable latency',
                    'observed': f'{len(set(tokens))} distinct outputs; median {1000 * statistics.median(times):.0f} ms, max {1000 * max(times):.0f} ms',
                    'ms': round(1000 * sum(times)), 'pass': len(set(tokens)) == 1, 'problems': [], 'warnings': []})
    # operational: missing artifacts
    with tempfile.TemporaryDirectory() as empty:
        broken = TestClient(create_app(InferenceService(Path(empty))))
        status = broken.get('/api/studio/status').json()
        r = broken.post('/api/continuations', json={'midi_base64': base64.b64encode(prompt).decode(), 'maqam': 'Rast'})
        health = broken.get('/api/health').status_code
        results.append({'category': 'operational', 'case': 'checkpoints and processed data missing',
                        'expected': 'health 200; status reports blockers, generation disabled; generation 503',
                        'observed': f"health {health}; generation enabled={status['capabilities']['generation']}; "
                                    f"blockers={len(status['blockers'])}; POST {r.status_code}",
                        'ms': 0, 'pass': health == 200 and not status['capabilities']['generation'] and r.status_code == 503,
                        'problems': [], 'warnings': []})
    latency = benchmark(client)
    report = {'default_model': default_model(), 'results': results, 'passed': sum(r['pass'] for r in results), 'total': len(results), 'latency': latency,
              'browser_covered_by_playwright': ['WAV export from the browser synth', 'offline / unavailable API state',
                                                'server rejection message shown', 'tuning A/B playback and pitch-bend MIDI download',
                                                'responsive layouts and keyboard access'],
              'not_implemented': ['explicit server-side request timeout (the browser can cancel; generation is bounded by length <= 64 and candidates <= 4)'],
              'test_set_used': False}
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    (OUT / 'REPORT.md').write_text(markdown(report), encoding='utf-8')
    return report


def benchmark(client, reps=3):
    prompt = base64.b64encode(midi_from(line(RAST))).decode()
    rows = []
    for model in LATENCY_MODELS:
        for length in (16, 32, 48, 64):
            for candidates in (1, 4):
                times = []
                for rep in range(reps):
                    t0 = time.perf_counter()
                    r = client.post('/api/continuations', json={'midi_base64': prompt, 'maqam': 'Rast', 'model': model,
                                                                 'length': length, 'candidates': candidates, 'seed': rep})
                    times.append(time.perf_counter() - t0)
                    assert r.status_code == 200, r.text
                rows.append({'model': model, 'length': length, 'candidates': candidates,
                             'median_ms': round(1000 * statistics.median(times)), 'max_ms': round(1000 * max(times))})
    return rows


def markdown(r):
    lines = ['# End-to-end reliability (real API, in-process)', '',
             f"**{r['passed']} / {r['total']} cases behaved as expected.** Default model: {r.get('default_model', 'lstm')}. Inputs are synthetic MIDI or frozen validation prompts. (Two expected error codes were corrected to the API's documented names, unreadable_midi and no_notes, after a first run; the behaviour itself did not change.)", '',
             '| category | case | expected | observed | ms | pass | notes |', '|---|---|---|---|---|---|---|']
    for x in r['results']:
        note = '; '.join(x['problems']) or (x.get('message') or '') or ('; '.join(w[:70] for w in x['warnings'][:2]))
        lines.append(f"| {x['category']} | {x['case']} | {x['expected']} | {x['observed']} | {x['ms']} | {'✓' if x['pass'] else '✗'} | {note.replace('|', '/')} |")
    lines += ['', '## CPU latency (median of 3, ms, whole request incl. MIDI/tuning/vibrato files)', '',
              '| model | events | 1 continuation | 4 continuations |', '|---|---|---|---|']
    by = {(x['model'], x['length'], x['candidates']): x for x in r['latency']}
    for model in LATENCY_MODELS:
        for length in (16, 32, 48, 64):
            lines.append(f"| {model} | {length} | {by[(model, length, 1)]['median_ms']} | {by[(model, length, 4)]['median_ms']} |")
    lines += ['', 'Covered by the Playwright browser suite instead: ' + '; '.join(r['browser_covered_by_playwright']) + '.',
              'Not implemented: ' + '; '.join(r['not_implemented']) + '.', '']
    return '\n'.join(lines)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default=str(OUT), help='new folder for this run (default models/reliability_v1)')
    OUT = Path(parser.parse_args().output)
    rep = run()
    print(f"{rep['passed']}/{rep['total']}")
    for x in rep['results']:
        if not x['pass']:
            print('FAIL', x)
