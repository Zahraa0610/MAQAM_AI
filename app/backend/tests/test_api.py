"""Application checks; research tests remain in the root tests folder."""
import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import mido
from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.service import PROJECT_ROOT, InferenceService

REAL_ARTIFACTS = all((PROJECT_ROOT / p).is_file() for p in (
    'data/processed/taqasim_v1/vocabulary.json', 'models/lstm_v1/best.pt',
    'models/ngram_v1/rast_order4.json.gz', 'models/playback_duration_v1/decoder_profile.json'))


def midi_bytes(pitches, step=0.3, chord=False, program=None):
    """A small Standard MIDI File: one note per step (optionally a third above each note)."""
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=500000, time=0))
    ticks = round(mido.second2tick(step, 480, 500000))
    for pitch in pitches:
        track.append(mido.Message('note_on', note=pitch, velocity=80, time=0))
        if chord:
            track.append(mido.Message('note_on', note=pitch + 4, velocity=80, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=0, time=ticks))
        if chord:
            track.append(mido.Message('note_off', note=pitch + 4, velocity=0, time=0))
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


RAST_PHRASE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 60]
# Bayati on D as the dataset writes it: the half-flat second is the E key (64).
BAYATI_PHRASE = [62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 62, 62]
NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']


def _note_ons(midi):
    now = 0.0
    for message in midi:
        now += message.time
        if message.type == 'note_on' and message.velocity > 0:
            yield now, message


def encoded(data):
    return base64.b64encode(data).decode()


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        config = {'models': [{'id': 'lstm', 'label': 'LSTM', 'kind': 'lstm', 'path': 'models/lstm_v1/best.pt'},
                             {'id': 'ngram', 'label': 'n-gram', 'kind': 'ngram'}],
                  'default_model': 'lstm', 'presets': {'baseline': {}}, 'default_preset': 'baseline'}
        self.client = TestClient(create_app(InferenceService(self.root, config=config)))
        self.addCleanup(self.client.close)

    def write(self, relative, content):
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)

    def populate(self):
        content = json.dumps({'token_to_id': {str(i): i for i in range(374)}}).encode()
        self.write('data/processed/taqasim_v1/vocabulary.json', content)
        metadata = json.dumps({'vocabulary_sha256': hashlib.sha256(content).hexdigest()}).encode()
        self.write('models/lstm_v1/report.json', metadata)
        self.write('models/ngram_v1/metadata.json', metadata)
        self.write('models/playback_duration_v1/decoder_profile.json', b'{}')
        # Sentinel bytes: availability checks must not deserialize model files.
        for path in ['models/lstm_v1/best.pt', 'models/ngram_v1/rast_order4.json.gz',
                     'models/ngram_v1/bayati_order4.json.gz']:
            self.write(path, b'not-a-deserializable-model')

    def test_health_does_not_require_models(self):
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'status': 'ok', 'service': 'maqam-studio', 'phase': 2})

    def test_missing_artifacts_disable_every_capability(self):
        status = self.client.get('/api/studio/status').json()
        self.assertEqual(status['dataset'], 'taqasim_v1')
        self.assertIsNone(status['vocabulary_size'])
        self.assertFalse(any(status['capabilities'].values()))
        self.assertTrue(all(not m['artifacts_available'] and not m['inference_enabled'] for m in status['models']))
        self.assertNotIn(str(self.root), json.dumps(status))

    def test_status_is_read_only_and_never_deserializes_models(self):
        self.populate()
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        status = self.client.get('/api/studio/status').json()
        self.assertEqual(status['vocabulary_size'], 374)
        self.assertTrue(all(m['artifacts_available'] for m in status['models']))
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_mismatched_vocabulary_metadata_is_not_available(self):
        self.populate()
        self.write('models/lstm_v1/report.json', b'{"vocabulary_sha256":"wrong"}')
        models = self.client.get('/api/studio/status').json()['models']
        self.assertFalse(models[0]['artifacts_available'])
        self.assertTrue(models[1]['artifacts_available'])

    def test_corrupt_or_empty_artifacts_do_not_crash_status(self):
        self.populate()
        self.write('data/processed/taqasim_v1/vocabulary.json', b'broken JSON')
        self.write('models/lstm_v1/best.pt', b'')
        response = self.client.get('/api/studio/status')
        self.assertEqual(response.status_code, 200)
        self.assertFalse(any(m['artifacts_available'] for m in response.json()['models']))


class FailurePathTests(unittest.TestCase):
    def client(self, factory):
        client = TestClient(create_app(InferenceService(PROJECT_ROOT, engine_factory=factory)))
        self.addCleanup(client.close)
        return client

    def test_engine_start_failure_is_503(self):
        def broken():
            raise RuntimeError('checkpoint missing')
        response = self.client(broken).post('/api/continuations', json={'midi_base64': encoded(b'MThd'), 'maqam': 'Rast'})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['detail']['code'], 'inference_not_enabled')

    def test_invalid_base64_is_rejected_before_the_engine(self):
        response = self.client(lambda: None).post('/api/continuations', json={'midi_base64': '%%%', 'maqam': 'Rast'})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()['detail']['code'], 'invalid_encoding')

    def test_maqam_is_required_and_validated(self):
        client = self.client(lambda: None)
        self.assertEqual(client.post('/api/continuations', json={'midi_base64': encoded(b'x')}).status_code, 422)
        self.assertEqual(client.post('/api/continuations', json={'midi_base64': encoded(b'x'), 'maqam': 'Hijaz'}).status_code, 422)

    def test_out_of_range_settings_are_rejected(self):
        client = self.client(lambda: None)
        for field, value in (('temperature', 5), ('length', 500), ('candidates', 9), ('tonic_pitch_class', 12)):
            response = client.post('/api/continuations', json={'midi_base64': encoded(b'x'), 'maqam': 'Rast', field: value})
            self.assertEqual(response.status_code, 422, field)


@unittest.skipUnless(REAL_ARTIFACTS, 'Real model artifacts are not present')
class RealInferenceTests(unittest.TestCase):
    """End-to-end through the real checkpoint, vocabulary and decoder (no mocks)."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(InferenceService(PROJECT_ROOT)))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def post(self, data, **settings):
        return self.client.post('/api/continuations', json={'midi_base64': encoded(data), 'maqam': 'Rast', **settings})

    def test_real_continuation_returns_notes_tokens_and_playable_midi(self):
        # v1 tokens (hidden fallback model); the v3 default is checked in test_default_v3_tokens_and_midi.
        response = self.post(midi_bytes(RAST_PHRASE), model='lstm', length=16, candidates=2, seed=7)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(len(body['candidates']), 2)
        for candidate in body['candidates']:
            self.assertEqual(len(candidate['tokens']), 16)
            self.assertTrue(all(t.startswith(('N:', 'R:', '<BREAK>')) for t in candidate['tokens']))
            self.assertTrue(all(n['offset'] > n['onset'] >= 0 for n in candidate['notes']))
            midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(candidate['midi_base64'])))
            ons = [m for m in midi if m.type == 'note_on' and m.velocity]
            self.assertEqual(len(ons), len(candidate['notes']))
            combined = mido.MidiFile(file=io.BytesIO(base64.b64decode(candidate['combined_midi_base64'])))
            self.assertEqual(sum(m.type == 'note_on' and m.velocity > 0 for m in combined),
                             len(candidate['notes']) + len(body['prompt']['notes']))
        self.assertTrue(any('12-tone' in w for w in body['warnings']))
        self.assertEqual(body['prompt']['facts']['kept_notes'], len(RAST_PHRASE))

    def test_default_v3_tokens_and_midi(self):
        response = self.post(midi_bytes(RAST_PHRASE), length=16, candidates=2, seed=7)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body['model'], 'v3_stretch_moderate_s42')
        for candidate in body['candidates']:
            events = [t for t in candidate['tokens'] if t.startswith(('D:', 'R:', 'B:'))]
            self.assertEqual(len(events), 16)
            self.assertEqual(sum(t.startswith('P:') for t in candidate['tokens']), sum(t.startswith('D:') for t in events))
            midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(candidate['midi_base64'])))
            self.assertEqual(sum(m.type == 'note_on' and m.velocity > 0 for m in midi), len(candidate['notes']))

    def test_same_seed_is_deterministic_and_different_seeds_vary(self):
        a = self.post(midi_bytes(RAST_PHRASE), length=24, seed=3).json()['candidates'][0]['tokens']
        b = self.post(midi_bytes(RAST_PHRASE), length=24, seed=3).json()['candidates'][0]['tokens']
        c = self.post(midi_bytes(RAST_PHRASE), length=24, seed=4).json()['candidates'][0]['tokens']
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_ngram_model_is_served(self):
        response = self.post(midi_bytes(RAST_PHRASE), model='ngram', length=8)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['model'], 'ngram')

    def test_pitch_interval_ngram_is_served_deterministic_and_reported_available(self):
        status = self.client.get('/api/studio/status').json()
        entry = next(m for m in status['models'] if m['id'] == 'ngram_pitch_interval')
        self.assertTrue(entry['inference_enabled'], entry)
        for maqam in ('Rast', 'Bayati'):
            body = {'midi_base64': encoded(midi_bytes(RAST_PHRASE)), 'maqam': maqam, 'model': 'ngram_pitch_interval',
                    'length': 16, 'seed': 5}
            a = self.client.post('/api/continuations', json=body)
            b = self.client.post('/api/continuations', json=body)
            self.assertEqual(a.status_code, 200, a.text)
            self.assertEqual(a.json()['model'], 'ngram_pitch_interval')
            self.assertEqual(a.json()['candidates'][0]['tokens'], b.json()['candidates'][0]['tokens'])
            self.assertEqual(len(a.json()['candidates'][0]['tokens']), 16)

    def test_expressive_vibrato_is_optional_deterministic_and_round_trips(self):
        from src.microtonal import render as MX
        long_phrase = midi_bytes(RAST_PHRASE, step=0.6)
        a = self.post(long_phrase, length=24, seed=11).json()['candidates'][0]
        b = self.post(long_phrase, length=24, seed=11).json()['candidates'][0]
        expression = a['expression']
        if expression is None:
            self.skipTest('expression profile (models/pitchbend_v1) not present')
        self.assertEqual(expression, b['expression'])
        self.assertEqual(len(expression['bends']), len(a['notes']))
        self.assertEqual(expression['status'], 'experimental')
        for points in expression['bends']:
            self.assertTrue(all(0 < t and abs(c) < 200 for t, c in points))
        notes = [{**n, 'cents': 0.0, 'bend': bend} for n, bend in zip(a['notes'], expression['bends'])]
        check = MX.verify_trajectories(base64.b64decode(expression['midi_base64']), notes)
        self.assertTrue(check['ok'] and check['keys_identical'], check)
        tuned = [{**n, 'cents': c} for n, c in zip(notes, a['maqam_tuning']['cents'])]
        self.assertTrue(MX.verify_trajectories(base64.b64decode(expression['tuned_midi_base64']), tuned)['ok'])
        # the default 12-TET file is untouched by the optional layer
        plain = mido.MidiFile(file=io.BytesIO(base64.b64decode(a['midi_base64'])))
        self.assertFalse(any(m.type == 'pitchwheel' for m in plain))

    def test_tonic_transposition_round_trips_into_the_input_key(self):
        # The same phrase on D, declared as tonic D: model sees it on C, output returns to D.
        response = self.post(midi_bytes([p + 2 for p in RAST_PHRASE]), length=8, tonic_pitch_class=2)
        body = response.json()
        self.assertEqual(body['prompt']['facts']['transposition_semitones'], 2)
        self.assertTrue(any('transposed' in w for w in body['warnings']))

    def test_rejections_carry_clear_codes(self):
        cases = [(b'not a midi file', 'not_midi'), (midi_bytes(RAST_PHRASE[:5]), 'too_few_notes'),
                 (midi_bytes(RAST_PHRASE, chord=True), 'not_monophonic'),
                 (midi_bytes([p + 48 for p in RAST_PHRASE]), 'pitch_range'),
                 (b'MThd' + b'\x00' * 20, 'unreadable_midi')]
        for data, code in cases:
            response = self.post(data)
            self.assertEqual(response.status_code, 422, code)
            self.assertEqual(response.json()['detail']['code'], code)
        self.assertEqual(self.post(midi_bytes(RAST_PHRASE), model='transformer').json()['detail']['code'], 'unknown_model')

    def test_every_configured_model_generates(self):
        for model in [m['id'] for m in self.client.get('/api/studio/options').json()['models']]:
            response = self.post(midi_bytes(RAST_PHRASE), model=model, length=8, seed=1)
            self.assertEqual(response.status_code, 200, f'{model}: {response.text}')

    def test_rhythm_match_toggle_returns_both_timings_for_the_same_notes(self):
        slow = midi_bytes(RAST_PHRASE, step=0.5)
        on = self.post(slow, model='lstm', length=16, seed=5, rhythm_match=True).json()
        off = self.post(slow, model='lstm', length=16, seed=5, rhythm_match=False).json()
        self.assertTrue(on['rhythm_match']['enabled'])
        self.assertFalse(off['rhythm_match']['enabled'])
        a, b = on['candidates'][0], off['candidates'][0]
        self.assertEqual((a['timing'], b['timing']), ('matched', 'original'))
        self.assertEqual(a['tokens'], b['tokens'])
        self.assertEqual(a['alternate']['notes'], b['notes'])
        self.assertGreater(a['duration_s'], b['duration_s'])
        self.assertAlmostEqual(on['prompt']['facts']['notes_per_s'], 2.0, places=1)

    # ------------------------------------------------ optional experimental maqam tuning

    def tuned_check(self, body, timing_view):
        """Decode the pitch-bend MIDI independently and compare with the returned notes and cents."""
        from src.microtonal import render as MX
        tuning = timing_view['maqam_tuning']
        prompt, cont = body['prompt']['notes'], timing_view['notes']
        self.assertEqual(len(tuning['prompt_cents']), len(prompt))
        self.assertEqual(len(tuning['cents']), len(cont))
        combined = base64.b64decode(tuning['combined_midi_base64'])
        start = body['prompt']['duration_s']   # continuation onsets are relative to its own start
        expected = ([{**n, 'cents': c} for n, c in zip(prompt, tuning['prompt_cents'])]
                    + [{**n, 'onset': n['onset'] + start, 'cents': c} for n, c in zip(cont, tuning['cents'])])
        result = MX.verify_midi(combined, expected)       # raises if any channel lacks an explicit RPN 0 range
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['bent_notes'], sum(c != 0 for c in tuning['prompt_cents'] + tuning['cents']))
        alone = MX.verify_midi(base64.b64decode(tuning['midi_base64']), [{**n, 'cents': c} for n, c in zip(cont, tuning['cents'])])
        self.assertTrue(alone['ok'], alone)
        rpn = [(m.channel, m.value) for m in mido.MidiFile(file=io.BytesIO(combined)) if m.type == 'control_change' and m.control == 6]
        self.assertTrue(rpn and all(value == 2 for _, value in rpn))
        # Same notes and timing as the 12-TET file, which itself carries no pitch bends.
        plain = mido.MidiFile(file=io.BytesIO(base64.b64decode(timing_view['combined_midi_base64'])))
        self.assertFalse(any(m.type == 'pitchwheel' for m in plain))
        on = lambda f: [(round(t, 4), m.note) for t, m in _note_ons(f)]
        self.assertEqual(on(plain), on(mido.MidiFile(file=io.BytesIO(combined))))
        return tuning

    def test_maqam_tuning_is_optional_and_round_trips_through_midi(self):
        body = self.post(midi_bytes(RAST_PHRASE), length=16, candidates=2, seed=11).json()
        self.assertEqual(body['tuning'], '12-TET (as encoded in the MIDI)')
        profile = body['maqam_tuning_profile']
        self.assertEqual((profile['status'], profile['reviewed_by_expert'], profile['tonic']), ('experimental', False, 'C'))
        self.assertEqual(profile['cents'], {'4': -46.0, '11': -50.0})
        for candidate in body['candidates']:
            for view in (candidate, candidate['alternate']):
                tuning = self.tuned_check(body, view)
        # Prompt: every E (64) is lowered -46 (no modulation accidentals nearby); other keys unchanged.
        cents = dict(zip([n['pitch'] for n in body['prompt']['notes']], tuning['prompt_cents']))
        self.assertEqual(cents[64], -46.0)
        self.assertTrue(all(cents[p] == 0 for p in (60, 62, 65, 67, 69)))

    def test_bayati_and_transposed_tonics_use_the_reference_degrees(self):
        bayati = [62, 64, 65, 67, 69, 67, 65, 64, 62, 64, 65, 67, 69, 70, 69, 67, 65, 64, 62, 62]
        body = self.client.post('/api/continuations', json={'midi_base64': encoded(midi_bytes(bayati)), 'maqam': 'Bayati',
                                                              'length': 8, 'seed': 2}).json()
        prompt = dict(zip([n['pitch'] for n in body['prompt']['notes']], body['candidates'][0]['maqam_tuning']['prompt_cents']))
        self.assertEqual((prompt[64], prompt[65], prompt[70]), (-50.0, 0.0, 0.0))
        self.assertEqual(body['maqam_tuning_profile']['tonic'], 'D')
        self.tuned_check(body, body['candidates'][0])
        # Rast on D: the half-flat third is F-sharp (66), not E.
        on_d = self.post(midi_bytes([p + 2 for p in RAST_PHRASE]), length=8, tonic_pitch_class=2, seed=2).json()
        prompt = dict(zip([n['pitch'] for n in on_d['prompt']['notes']], on_d['candidates'][0]['maqam_tuning']['prompt_cents']))
        self.assertEqual((prompt[66], prompt[64]), (-46.0, 0.0))
        self.tuned_check(on_d, on_d['candidates'][0])

    def test_tuning_never_changes_generated_notes(self):
        a = self.post(midi_bytes(RAST_PHRASE), length=16, seed=9).json()['candidates'][0]
        self.assertTrue(all(isinstance(n['pitch'], int) for n in a['notes']))
        self.assertTrue(all(set(n) == {'onset', 'offset', 'pitch', 'velocity'} for n in a['notes']))

    # ------------------------------------------------------------ tonic suggestion (studio tonic menu)

    def tonic(self, pitches, maqam='Rast'):
        response = self.client.post('/api/tonic', json={'midi_base64': encoded(midi_bytes(pitches)), 'maqam': maqam})
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        return body, {c['name']: c['status'] for c in body['candidates']}

    def test_tonic_correct_reference_is_supported_and_kept(self):
        for maqam, pitches, name in (('Rast', RAST_PHRASE, 'C'), ('Bayati', BAYATI_PHRASE, 'D')):
            body, status = self.tonic(pitches, maqam)
            self.assertEqual((body['recommended_tonic'], body['changed_from_reference'], body['cues']),
                             (body['reference_tonic'], False, 'agree'), maqam)
            self.assertEqual(status[name], 'supported')
            # Fourth/fifth relatives stay "uncertain", never silently confirmed or ruled out.
            self.assertEqual({k for k, v in status.items() if v == 'uncertain'},
                             {'F', 'G'} if maqam == 'Rast' else {'G', 'A'})

    def test_tonic_transposed_melody_is_preselected_only_when_both_cues_agree(self):
        body, status = self.tonic([p + 4 for p in RAST_PHRASE])                 # Rast on E
        self.assertEqual((body['recommended_tonic'], body['changed_from_reference']), (4, True))
        self.assertEqual((status['E'], status['C']), ('supported', 'conflict'))
        body, status = self.tonic([p + 2 for p in BAYATI_PHRASE], 'Bayati')   # Bayati on E
        self.assertEqual((body['recommended_tonic'], status['E'], status['D']), (4, 'supported', 'conflict'))

    def test_tonic_fourth_fifth_ambiguity_keeps_reference_and_is_uncertain(self):
        for maqam, pitches in (('Rast', RAST_PHRASE[:-2] + [65, 67]), ('Bayati', BAYATI_PHRASE[:-2] + [67, 69])):
            body, status = self.tonic(pitches, maqam)
            self.assertEqual((body['cues'], body['changed_from_reference']), ('fourth_fifth', False), maqam)
            self.assertNotIn('supported', status.values())
            self.assertEqual(status[NAMES[body['reference_tonic']]], 'uncertain')
            self.assertEqual(status[NAMES[body['final_tonic']]], 'uncertain')
            # Generation with the reference tonic warns about the ambiguity instead of treating it as confirmed.
            gen = self.client.post('/api/continuations', json={'midi_base64': encoded(midi_bytes(pitches)), 'maqam': maqam,
                                                                'length': 4, 'seed': 1}).json()
            self.assertEqual(gen['prompt']['facts']['tonic_status'], 'uncertain')
            self.assertTrue(any(w.startswith('Tonic uncertain') and 'fourth/fifth' in w for w in gen['warnings']))

    def test_tonic_step_away_is_a_conflict_with_an_explained_warning(self):
        body, status = self.tonic(RAST_PHRASE)
        self.assertEqual(status['D'], 'conflict')
        gen = self.post(midi_bytes(RAST_PHRASE), length=4, tonic_pitch_class=2, seed=1).json()
        warning = next(w for w in gen['warnings'] if w.startswith('Tonic check'))
        self.assertIn('point to Rast on C', warning)
        self.assertIn('maqam tuning', warning)          # explains both effects: generation and tuning
        self.assertIn('not a certainty', warning)
        self.assertEqual(gen['prompt']['facts']['tonic_status'], 'conflict')

    def test_manual_override_is_honoured_for_generation_and_tuning(self):
        # The user overrides the supported C with D: the server must still use D, transpose, and tune D's degrees.
        gen = self.post(midi_bytes(RAST_PHRASE), length=8, tonic_pitch_class=2, seed=3).json()
        self.assertEqual((gen['prompt']['facts']['tonic'], gen['prompt']['facts']['transposition_semitones']), ('D', 2))
        self.assertEqual(gen['maqam_tuning_profile']['tonic'], 'D')
        prompt = dict(zip([n['pitch'] for n in gen['prompt']['notes']], gen['candidates'][0]['maqam_tuning']['prompt_cents']))
        self.assertEqual(prompt[64], 0.0)               # E is not a half-flat degree of Rast on D

    def test_tuning_after_transposition_follows_the_suggested_tonic(self):
        melody = [p + 2 for p in BAYATI_PHRASE]         # Bayati on E
        body, _ = self.tonic(melody, 'Bayati')
        gen = self.client.post('/api/continuations', json={'midi_base64': encoded(midi_bytes(melody)), 'maqam': 'Bayati',
                                                            'length': 8, 'seed': 4,
                                                            'tonic_pitch_class': body['recommended_tonic']}).json()
        self.assertEqual((gen['prompt']['facts']['tonic_status'], gen['prompt']['facts']['transposition_semitones']), ('supported', 2))
        self.assertFalse(any(w.startswith('Tonic') for w in gen['warnings']))
        prompt = dict(zip([n['pitch'] for n in gen['prompt']['notes']], gen['candidates'][0]['maqam_tuning']['prompt_cents']))
        self.assertEqual((prompt[66], prompt[64], prompt[67]), (-50.0, 0.0, 0.0))   # F-sharp is the half-flat second on E
        self.tuned_check(gen, gen['candidates'][0])

    def test_tonic_analysis_rejects_like_generation(self):
        response = self.client.post('/api/tonic', json={'midi_base64': encoded(midi_bytes(RAST_PHRASE[:4])), 'maqam': 'Rast'})
        self.assertEqual((response.status_code, response.json()['detail']['code']), (422, 'too_few_notes'))
        response = self.client.post('/api/tonic', json={'midi_base64': encoded(midi_bytes(RAST_PHRASE)), 'maqam': 'Hijaz'})
        self.assertEqual(response.status_code, 422)

    def test_options_describe_models_and_presets(self):
        options = self.client.get('/api/studio/options').json()
        visible = [m['id'] for m in options['models']]
        self.assertEqual(visible, ['v3_stretch_moderate_s42', 'ngram_pitch_interval'])   # final demonstration menu
        self.assertEqual(options['default_model'], 'v3_stretch_moderate_s42')
        self.assertTrue(all(m.get('description') for m in options['models']))
        self.assertIn(options['default_preset'], options['presets'])
        status_ids = [m['id'] for m in self.client.get('/api/studio/status').json()['models']]
        self.assertEqual(status_ids, visible)

    def test_per_model_pace_default_applies_to_api_requests(self):
        v3 = self.post(midi_bytes(RAST_PHRASE), length=16).json()
        ngram = self.post(midi_bytes(RAST_PHRASE), model='ngram_pitch_interval', length=16).json()
        self.assertFalse(v3['rhythm_match']['enabled'])
        self.assertTrue(ngram['rhythm_match']['enabled'])
        explicit = self.post(midi_bytes(RAST_PHRASE), length=16, rhythm_match=True).json()
        self.assertTrue(explicit['rhythm_match']['enabled'])

    def test_hidden_v1_fallback_is_still_served(self):
        response = self.post(midi_bytes(RAST_PHRASE), model='lstm', length=8)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['model'], 'lstm')

    def test_default_v3_generates_for_both_maqams(self):
        for maqam in ('Rast', 'Bayati'):
            body = {'midi_base64': encoded(midi_bytes(RAST_PHRASE)), 'maqam': maqam, 'length': 32, 'candidates': 3, 'seed': 9}
            r = self.client.post('/api/continuations', json=body)
            self.assertEqual(r.status_code, 200, r.text)
            data = r.json()
            self.assertEqual(data['model'], 'v3_stretch_moderate_s42')
            self.assertEqual(len(data['candidates']), 3)
            for c in data['candidates']:
                notes = sorted(c['notes'], key=lambda n: n['onset'])
                self.assertTrue(all(n['offset'] > n['onset'] for n in notes))
                self.assertTrue(all(b['onset'] >= a['offset'] - 1e-9 for a, b in zip(notes, notes[1:])))


if __name__ == '__main__':
    unittest.main()
