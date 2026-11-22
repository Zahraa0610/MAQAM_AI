import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from app.backend.main import create_app
from app.backend.service import InferenceService


class StudioApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.client = TestClient(create_app(InferenceService(self.root)))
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
        # Sentinel bytes: availability checks must not deserialize model files.
        for path in ['models/lstm_v1/best.pt', 'models/ngram_v1/rast_order4.json.gz',
                     'models/ngram_v1/bayati_order4.json.gz']:
            self.write(path, b'not-a-deserializable-model')

    def test_health_does_not_require_models(self):
        response = self.client.get('/api/health')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'status': 'ok', 'service': 'maqam-studio', 'phase': 1})

    def test_missing_artifacts_are_reported_without_enabling_features(self):
        response = self.client.get('/api/studio/status')
        self.assertEqual(response.status_code, 200)
        status = response.json()
        self.assertEqual(status['dataset'], 'taqasim_v1')
        self.assertIsNone(status['vocabulary_size'])
        self.assertFalse(any(status['capabilities'].values()))
        self.assertTrue(all(not model['artifacts_available'] for model in status['models']))
        self.assertNotIn(str(self.root), response.text)

    def test_present_artifacts_are_read_only_and_do_not_enable_inference(self):
        self.populate()
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        status = self.client.get('/api/studio/status').json()
        self.assertEqual(status['vocabulary_size'], 374)
        self.assertTrue(all(model['artifacts_available'] for model in status['models']))
        self.assertTrue(all(not model['inference_enabled'] for model in status['models']))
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

    def test_generation_returns_explicit_503_even_when_artifacts_exist(self):
        self.populate()
        response = self.client.post('/api/continuations')
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()['detail']['code'], 'inference_not_enabled')
        self.assertNotIn('continuations', response.json())


if __name__ == '__main__':
    unittest.main()
