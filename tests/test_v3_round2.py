"""Round-2 tooling: safe import of Colab exports, round-2 listening criteria, notebook/config integrity."""

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ROUND2 = ['v3_main_s43', 'v3_modulation_s42', 'v3_modulation_s43', 'v3_stretch_moderate_s42', 'v3_stretch_moderate_s43']

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False
try:
    import scipy  # noqa: F401
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False


def tiny_checkpoint(path, name, vocabulary_sha, test_set_used=False):
    from src.v3.model import V3Config, V3LSTM, save
    model = V3LSTM(V3Config(token_dim=4, condition_dim=2, hidden_dim=8, layers=1, dropout=0.0))
    save(model, path, {'vocabulary_sha256': vocabulary_sha, 'test_set_used': test_set_used, 'epoch': 3,
                       'train_config': {'name': name},
                       'validation': {'all': {'bits_per_event': 9.0, 'pitch_bits_per_note': 4.0}}})


@unittest.skipUnless(HAVE_TORCH, 'needs torch')
class ImportRunsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.configs = self.tmp / 'configs'
        self.configs.mkdir()
        self.vocab_sha = 'ab' * 32
        self.data_manifest = self.tmp / 'v3_manifest.json'
        self.data_manifest.write_text(json.dumps({'files': {'v3_vocabulary.json': self.vocab_sha}}))

    def export(self, runs, tamper=None, extra=None, manifest_vocab=None, config_override=None, trained_as=None):
        files = {}
        for run in runs:
            config = json.dumps({'train': {'name': run}}).encode()
            (self.configs / f'{run}.json').write_bytes(config)
            ckpt = self.tmp / f'{run}.pt'
            tiny_checkpoint(ckpt, trained_as or run, self.vocab_sha)
            files[f'{run}/best.pt'] = ckpt.read_bytes()
            files[f'{run}/config.json'] = config_override or config
            files[f'{run}/report.json'] = b'{}'
        manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        if tamper:
            files[tamper] = files[tamper] + b'x'
        if extra:
            files[extra] = b'x'
            manifest[extra] = hashlib.sha256(b'x').hexdigest()
        path = self.tmp / 'export.zip'
        with zipfile.ZipFile(path, 'w') as z:
            for name, data in files.items():
                z.writestr(name, data)
            z.writestr('EXPORT_MANIFEST.json', json.dumps({'files': manifest, 'test_set_used': False,
                                                           'vocabulary_sha256': manifest_vocab or self.vocab_sha}))
        return path

    def run_import(self, path, dest=None, dry_run=False):
        from src.v3.import_runs import import_runs
        return import_runs(path, dest or self.tmp / 'models', dry_run, self.configs, self.data_manifest)

    def test_imports_new_runs_and_never_overwrites(self):
        path = self.export(['v3_modulation_s42', 'v3_main_s43'])
        self.assertEqual(sorted(self.run_import(path, dry_run=True)), ['v3_main_s43', 'v3_modulation_s42'])
        self.assertFalse((self.tmp / 'models' / 'v3_main_s43').exists())
        summary = self.run_import(path)
        self.assertEqual(summary['v3_main_s43']['best_epoch'], 3)
        self.assertTrue((self.tmp / 'models' / 'v3_main_s43' / 'best.pt').is_file())
        before = (self.tmp / 'models' / 'v3_main_s43' / 'best.pt').read_bytes()
        with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
            self.run_import(path)
        self.assertEqual((self.tmp / 'models' / 'v3_main_s43' / 'best.pt').read_bytes(), before)

    def test_refusals(self):
        cases = {'round-1 run': dict(runs=['v3_main']),
                 'SHA-256 mismatch': dict(runs=['v3_main_s43'], tamper='v3_main_s43/best.pt'),
                 'unexpected path': dict(runs=['v3_main_s43'], extra='v3_main_s43/last.pt'),
                 'different v3 vocabulary': dict(runs=['v3_main_s43'], manifest_vocab='cd' * 32),
                 'config differs': dict(runs=['v3_main_s43'], config_override=b'{"train": {"seed": 1}}'),
                 'trained as': dict(runs=['v3_main_s43'], trained_as='v3_main')}
        for message, kwargs in cases.items():
            with self.subTest(message):
                path = self.export(**kwargs)
                with self.assertRaisesRegex(ValueError, message):
                    self.run_import(path)
                self.assertFalse(any((self.tmp / 'models').glob('v3_*')) if (self.tmp / 'models').exists() else False)


class Round2ListeningTests(unittest.TestCase):
    def test_guide_and_sheet_pass_the_blinding_filter(self):
        from src.v3 import share_listening as S
        from src.v3.round2_listening import CRITERIA, CRITERIA_HELP, PRIMARY
        self.assertEqual(PRIMARY, 'overall_preference')
        self.assertEqual(set(CRITERIA_HELP), set(CRITERIA))
        guide = S.guide_for(CRITERIA, CRITERIA_HELP, 5, 8, 4, 4)
        self.assertIsNone(S.FORBIDDEN.search(guide))
        self.assertIsNone(S.FORBIDDEN.search(','.join(CRITERIA)))
        for name in ('human_reference', 'lstm_v1', 'v3_main reference', 'baseline'):
            self.assertIsNotNone(S.FORBIDDEN.search(name))

    @unittest.skipUnless(HAVE_SCIPY, 'listening analysis runs in the research environment (needs scipy)')
    def test_analysis_uses_criteria_from_the_answer_key(self):
        from src.v3 import listening_analysis as LA
        from src.v3.round2_listening import CRITERIA
        tmp = Path(tempfile.mkdtemp())
        systems = ['human_reference', 'lstm_v1', 'v3_main', 'v3_modulation_s42', 'v3_stretch_moderate_s43']
        stimuli = [{'task': t, 'label': 'ABCDE'[i], 'system': s, 'maqam': 'Bayati' if t <= 2 else 'Rast'}
                   for t in (1, 2, 3, 4) for i, s in enumerate(systems)]
        key = tmp / 'key.json'
        key.write_text(json.dumps({'stimuli': stimuli, 'criteria': list(CRITERIA), 'primary': 'overall_preference'}))
        paths = []
        for r, background in enumerate(['expert', 'musician', 'listener']):
            path = tmp / f'rater{r}.csv'
            with path.open('w', newline='', encoding='utf-8') as h:
                w = csv.DictWriter(h, fieldnames=['rater', 'listener_background', 'excerpt', 'maqam', 'version', *CRITERIA, 'comments'])
                w.writeheader()
                for j, s in enumerate(stimuli):
                    better = s['system'] == 'v3_modulation_s42'
                    w.writerow({'rater': f'r{r}', 'listener_background': background if j == 0 else '', 'excerpt': s['task'],
                                'maqam': s['maqam'], 'version': s['label'], 'comments': '',
                                **{c: '4' if better else '3' for c in CRITERIA}})
            paths.append(path)
        report = LA.run(key, paths, 'v3_modulation_s42', 'v3_main', tmp / 'out')
        self.assertEqual(report['primary'], 'overall_preference')
        self.assertEqual(report['backgrounds'], {'expert': 1, 'musician': 1, 'listener': 1})
        self.assertIn('background:expert', report['summary'])
        self.assertEqual(report['summary']['background:expert']['v3_modulation_s42']['creativity_usefulness'], 4.0)
        self.assertTrue(report['decision']['selectable'])
        self.assertEqual(report['paired']['all']['pairs'], 12)


class NotebookAndConfigTests(unittest.TestCase):
    def test_round2_configs_change_one_thing_each(self):
        base = json.loads((ROOT / 'configs/taqasim_v3/experiments/v3_main.json').read_text(encoding='utf-8'))
        expected = {'v3_main': set(), 'v3_modulation': {'modulation_oversample', 'modulation_candidates', 'rare_class_threshold'},
                    'v3_stretch_moderate': {'stretch_probability', 'stretch_range'}}
        for name in ROUND2:
            config = json.loads((ROOT / f'configs/taqasim_v3/experiments/{name}.json').read_text(encoding='utf-8'))
            self.assertEqual(config['train']['name'], name)
            self.assertEqual(config['train']['seed'], int(name[-2:]))
            self.assertEqual(config['model'], base['model'])
            changed = {k for k in set(config['train']) | set(base['train'])
                       if config['train'].get(k) != base['train'].get(k)} - {'name', 'seed'}
            self.assertEqual(changed, expected[name.rsplit('_s', 1)[0]], name)

    def test_notebook_runs_round2_only_and_protects_round1(self):
        nb = json.loads((ROOT / 'notebooks/07_colab_training.ipynb').read_text(encoding='utf-8'))
        code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
        step6 = next(c for c in code if c.startswith('# STEP 6.'))
        step8 = next(c for c in code if c.startswith('# STEP 8.'))
        for name in ROUND2:
            self.assertIn(f"'{name}':", step6)
            self.assertIn(f"'{name}'", step8)
        self.assertIn("PROTECTED = {'v3_main', 'v3_no_tempo', 'v3_no_stretch'}", step6)
        self.assertNotIn("'v3_main'", step8.split('ROUND2_NAMES = ')[1].split(']')[0].replace("'v3_main_s43'", ''))
        self.assertIn('SimulatedDisconnect', next(c for c in code if c.startswith('# STEP 5.')))
        appendix = next(c for c in code if c.startswith('# APPENDIX.'))
        self.assertIn('RUN_ROUND1 = False', appendix)


if __name__ == '__main__':
    unittest.main()
