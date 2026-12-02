"""Final demonstration config, the preserved research config and the MAQAM_INFERENCE_CONFIG override."""
import importlib
import json
import os
from pathlib import Path
import unittest

BACKEND = Path(__file__).resolve().parents[1]
ROOT = BACKEND.parents[1]
PRODUCTION = BACKEND / 'inference_config.json'
RESEARCH = BACKEND / 'inference_config.research_all_models.json'


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class ConfigTests(unittest.TestCase):
    def test_demo_menu_has_two_visible_models_and_v3_default(self):
        cfg = load(PRODUCTION)
        visible = [m for m in cfg['models'] if not m.get('hidden')]
        self.assertEqual([m['id'] for m in visible], ['v3_stretch_moderate_s42', 'ngram_pitch_interval'])
        self.assertEqual(cfg['default_model'], 'v3_stretch_moderate_s42')
        self.assertEqual(visible[0]['kind'], 'lstm_v3')

    def test_no_model_was_removed(self):
        prod = {m['id']: m for m in load(PRODUCTION)['models']}
        research = {m['id']: m for m in load(RESEARCH)['models']}
        self.assertEqual(set(prod), set(research))
        for mid, spec in research.items():
            self.assertEqual(prod[mid]['kind'], spec['kind'])
            self.assertEqual(prod[mid].get('path'), spec.get('path'))
        self.assertTrue(prod['lstm'].get('hidden'))   # internal fallback

    def test_research_config_keeps_the_previous_default(self):
        self.assertEqual(load(RESEARCH)['default_model'], 'lstm')

    def test_environment_override_selects_the_file(self):
        from app.backend import service
        try:
            os.environ['MAQAM_INFERENCE_CONFIG'] = RESEARCH.name
            reloaded = importlib.reload(service)
            self.assertEqual(reloaded.CONFIG_PATH, RESEARCH)
            self.assertEqual(reloaded.load_config()['default_model'], 'lstm')
        finally:
            os.environ.pop('MAQAM_INFERENCE_CONFIG', None)
            reloaded = importlib.reload(service)
        self.assertEqual(reloaded.CONFIG_PATH, PRODUCTION)


if __name__ == '__main__':
    unittest.main()
