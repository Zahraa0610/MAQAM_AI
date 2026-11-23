"""Serving a v3 checkpoint through the website's inference service (plumbing only).

The checkpoint here is a tiny UNTRAINED model: these tests check conversion, grammar,
timing, pace matching, exports and safeguards, never musical quality.
"""

import base64
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import mido
import torch

from src import rhythm as H
from src.v3.model import V3Config, V3LSTM, save

ROOT = Path(__file__).resolve().parents[1]
V3_VOCAB = ROOT / 'data/processed/taqasim_v3/v3_vocabulary.json'
READY = V3_VOCAB.is_file() and (ROOT / 'models/lstm_v1/best.pt').is_file()


def midi_bytes(pitches, step):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    ticks = round(mido.second2tick(step, 480, 500000))
    for pitch in pitches:
        track.append(mido.Message('note_on', note=pitch, velocity=80, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=0, time=ticks))
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


PHRASE = [62, 64, 65, 67, 65, 64, 62, 65, 67, 69, 67, 65, 64, 62, 62, 64, 65, 67, 70, 69]


def tiny_checkpoint(folder, vocabulary_sha256=None):
    vocab = json.loads(V3_VOCAB.read_text(encoding='utf-8'))['token_to_id']
    torch.manual_seed(0)
    model = V3LSTM(V3Config(vocab_size=len(vocab), token_dim=8, condition_dim=4, hidden_dim=16, layers=1, dropout=0.0))
    sha = vocabulary_sha256 or hashlib.sha256(V3_VOCAB.read_bytes()).hexdigest()
    path = Path(folder) / 'best.pt'
    save(model, path, {'vocabulary_sha256': sha, 'test_set_used': False})
    (Path(folder) / 'report.json').write_text(json.dumps({'vocabulary_sha256': sha}), encoding='utf-8')
    return path


class TimelineScalingTests(unittest.TestCase):
    def test_slot_scaling_keeps_breaks_and_detached_gates(self):
        from src.playback import Timeline
        timeline = Timeline(({'onset': 0.0, 'offset': 0.05, 'pitch': 60, 'velocity': 80},
                             {'onset': 0.1, 'offset': 0.2, 'pitch': 62, 'velocity': 80},
                             {'onset': 1.7, 'offset': 1.8, 'pitch': 64, 'velocity': 80}), 1.8,
                            ({'kind': 'break', 'onset': 0.2, 'duration_s': 1.5},))
        scaled = H.scale_timeline_slots(timeline, 2.0)
        self.assertAlmostEqual(scaled.notes[0]['offset'] - scaled.notes[0]['onset'], 0.1)  # gate ratio 0.5 kept
        self.assertAlmostEqual(scaled.notes[1]['onset'], 0.2)
        self.assertAlmostEqual(scaled.silences[0]['duration_s'], 1.5)                       # break unchanged
        self.assertAlmostEqual(scaled.duration_s, 0.2 * 2 + 1.5 + 0.1 * 2)
        with self.assertRaises(ValueError):
            H.scale_timeline_slots(timeline, 0)


@unittest.skipUnless(READY, 'v3 data package or v1 checkpoint missing')
class V3ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src import generation as G
        from src import inference as I
        cls.I, cls.G = I, G
        cls.tmp = tempfile.TemporaryDirectory()
        cls.checkpoint = tiny_checkpoint(cls.tmp.name)
        cls.service = I.ContinuationService(ROOT, [I.ModelSpec('lstm', 'LSTM v1', 'lstm', 'models/lstm_v1/best.pt'),
                                                   I.ModelSpec('lstm_v3', 'LSTM v3', 'lstm_v3', str(cls.checkpoint))],
                                            'lstm', {'balanced': G.DecodingConfig(register_margin=12)}, 'balanced')

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_v3_continuation_has_valid_grammar_timing_and_exports(self):
        result = self.service.continue_midi(midi_bytes(PHRASE, 0.3), 'Bayati', model_id='lstm_v3', length=16,
                                            candidates=2, seed=3)
        for c in result['candidates']:
            tokens = c['tokens']
            self.assertEqual(sum(not t.startswith('P:') for t in tokens), 16)       # 16 events
            for a, b in zip(tokens, tokens[1:]):
                if a.startswith('P:'):
                    self.assertTrue(b.startswith('D:'))
            for timing in (c, c['alternate']):
                notes = timing['notes']
                self.assertTrue(all(n['offset'] > n['onset'] for n in notes))
                self.assertTrue(all(b['onset'] >= a['offset'] - 1e-9 for a, b in zip(notes, notes[1:])))
                midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(timing['midi_base64'])))
                self.assertEqual([m.note for m in midi if m.type == 'note_on' and m.velocity], [n['pitch'] for n in notes])
            self.assertEqual([n['pitch'] for n in c['notes']], [n['pitch'] for n in c['alternate']['notes']])
            prompt_offsets = [p - 62 for p in PHRASE]
            pitches = [n['pitch'] - 62 for n in c['notes']]
            self.assertTrue(all(min(prompt_offsets) - 12 <= p <= max(prompt_offsets) + 12 for p in pitches))
            self.assertIn('rare_pitch_class_fraction', c['statistics'])

    def test_v3_is_deterministic_and_transposes_back(self):
        data = midi_bytes([p + 3 for p in PHRASE], 0.3)
        a = self.service.continue_midi(data, 'Bayati', model_id='lstm_v3', length=12, seed=8, tonic_pitch_class=5)
        b = self.service.continue_midi(data, 'Bayati', model_id='lstm_v3', length=12, seed=8, tonic_pitch_class=5)
        self.assertEqual(a['candidates'][0]['tokens'], b['candidates'][0]['tokens'])
        offsets = [int(t[2:]) for t in a['candidates'][0]['tokens'] if t.startswith('P:')]
        self.assertEqual([n['pitch'] for n in a['candidates'][0]['notes']], [62 + 3 + o for o in offsets])

    def test_v1_results_are_unchanged_by_the_v3_path(self):
        data = midi_bytes(PHRASE, 0.3)
        one = self.service.continue_midi(data, 'Bayati', model_id='lstm', length=12, seed=2)
        two = self.service.continue_midi(data, 'Bayati', model_id='lstm', length=12, seed=2)
        self.assertEqual(one['candidates'][0]['tokens'], two['candidates'][0]['tokens'])
        self.assertTrue(all(t.startswith(('N:', 'R:', '<BREAK>')) for t in one['candidates'][0]['tokens']))

    def test_a_checkpoint_with_another_vocabulary_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = tiny_checkpoint(folder, vocabulary_sha256='0' * 64)
            service = self.I.ContinuationService(ROOT, [self.I.ModelSpec('v3', 'v3', 'lstm_v3', str(path))], 'v3',
                                                 {'b': self.G.DecodingConfig()}, 'b')
            with self.assertRaises(ValueError):
                service.continue_midi(midi_bytes(PHRASE, 0.3), 'Rast', length=8)

    def test_backend_status_and_generation_with_a_v3_entry(self):
        try:
            from fastapi.testclient import TestClient
        except ImportError:
            self.skipTest('FastAPI is installed only in app/backend/.venv')
        from app.backend.main import create_app
        from app.backend.service import InferenceService
        config = {'models': [{'id': 'lstm', 'label': 'LSTM v1', 'kind': 'lstm', 'path': 'models/lstm_v1/best.pt'},
                             {'id': 'lstm_v3', 'label': 'LSTM v3', 'kind': 'lstm_v3', 'path': str(self.checkpoint)}],
                  'default_model': 'lstm', 'presets': {'balanced': {'register_margin': 12}}, 'default_preset': 'balanced'}
        with TestClient(create_app(InferenceService(ROOT, config=config))) as client:
            status = {m['id']: m for m in client.get('/api/studio/status').json()['models']}
            self.assertTrue(status['lstm_v3']['artifacts_available'], status['lstm_v3'])
            body = client.post('/api/continuations', json={'midi_base64': base64.b64encode(midi_bytes(PHRASE, 0.3)).decode(),
                                                           'maqam': 'Rast', 'model': 'lstm_v3', 'length': 8}).json()
            self.assertEqual(body['model'], 'lstm_v3')
            self.assertEqual(len(body['candidates']), 1)


if __name__ == '__main__':
    unittest.main()
