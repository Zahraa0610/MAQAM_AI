"""Scheduled-sampling fine-tuning: grammar, causality, control matching, resume, export/import and evaluation helpers."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np
import torch

from src.v3 import drift as DR
from src.v3 import finetune as F
from src.v3 import finetune_evaluate as E
from src.v3 import representation as V
from src.v3.model import V3Config, V3LSTM, load

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'data/processed/taqasim_v3'
CONFIGS = ROOT / 'configs/taqasim_v3/finetune'
BASE = ROOT / 'models/v3/v3_stretch_moderate_s42/best.pt'
HAS_REAL = (PACKAGE / 'v3_manifest.json').is_file() and BASE.is_file()


class Recorder(torch.nn.Module):
    """Wraps a model and records every token/tempo input it receives."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.tokens, self.tempo = inner, [], []

    def forward(self, tokens, tempo, maqam, state=None):
        self.tokens.append(tokens.clone())
        self.tempo.append(tempo.clone())
        return self.inner(tokens, tempo, maqam, state)


def toy_batch(vocab, rows=3, events=30, seed=0):
    """Grammatical ground-truth windows: notes (P, D), rests and breaks; never two silences in a row."""
    rng = np.random.default_rng(seed)
    pitches = [i for t, i in vocab.items() if t.startswith('P:') and t != 'P:UNK']
    durations = [i for t, i in vocab.items() if t.startswith('D:')]
    silences = [i for t, i in vocab.items() if t.startswith(('R:', 'B:'))]
    out = []
    for _ in range(rows):
        ids, previous_silence = [vocab[V.BOS]], True
        for _ in range(events):
            if not previous_silence and rng.random() < 0.15:
                ids.append(int(rng.choice(silences)))
                previous_silence = True
            else:
                ids += [int(rng.choice(pitches)), int(rng.choice(durations))]
                previous_silence = False
        out.append(ids)
    width = min(len(r) for r in out)
    x = torch.tensor([r[:width] for r in out])
    tempo = torch.tensor(rng.integers(0, V.TEMPO_BUCKETS + 1, x.shape))
    return x, tempo


class ScheduledSamplingCoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab = V.build_vocabulary(list(range(-15, 34)))
        self.model = V3LSTM(V3Config(vocab_size=len(self.vocab), token_dim=8, condition_dim=4, hidden_dim=16, layers=2,
                                     dropout=0.0)).eval()
        self.tensors = F.vocabulary_tensors(self.vocab, torch.device('cpu'))
        self.x, self.tempo = toy_batch(self.vocab)
        self.maqam = torch.tensor([0, 1, 0])
        self.kinds = V.token_kinds(self.vocab)

    def run_ss(self, x, probability, seed=5, prefix=4, model=None):
        g = torch.Generator().manual_seed(seed)
        return F.scheduled_forward(model or self.model, x, self.tempo, self.maqam, probability, self.tensors, g, prefix)

    def test_zero_probability_equals_the_parallel_teacher_forced_pass(self):
        logits, substituted, _ = self.run_ss(self.x, 0.0)
        reference, _ = self.model(self.x, self.tempo, self.maqam)
        torch.testing.assert_close(logits, reference)
        self.assertFalse(substituted.any())

    def test_only_pitch_inputs_after_the_prefix_are_replaced_by_pitches_and_grammar_holds(self):
        recorder = Recorder(self.model)
        _, substituted, changed = self.run_ss(self.x, 0.9, model=recorder)
        mixed = torch.cat(recorder.tokens, dim=1)
        self.assertTrue(substituted.any() and changed.any())
        np.testing.assert_array_equal(self.kinds[mixed.numpy()], self.kinds[self.x.numpy()])   # same event structure
        self.assertFalse((mixed == self.vocab['P:UNK'])[substituted].any())
        eligible = F.eligible_positions(self.x, self.tensors, 4)
        self.assertFalse((substituted & ~eligible).any())
        self.assertTrue(torch.equal(mixed[~substituted], self.x[~substituted]))
        torch.testing.assert_close(torch.cat(recorder.tempo, dim=1), self.tempo)                  # tempo never altered
        id_to_token = {i: t for t, i in self.vocab.items()}
        for row in mixed.tolist():
            tokens = [id_to_token[i] for i in row]
            for a, b in zip(tokens, tokens[1:]):
                if a.startswith('P:'):
                    self.assertTrue(b.startswith('D:'))
                if a.startswith(('R:', 'B:')):
                    self.assertFalse(b.startswith(('R:', 'B:', 'D:')))

    def test_prefix_events_are_never_substituted(self):
        eligible = F.eligible_positions(self.x, self.tensors, 10)
        ends = self.tensors['event_end'][self.x].long()
        completed = torch.cumsum(ends, 1) - ends
        self.assertFalse((eligible & (completed < 10)).any())
        self.assertTrue(eligible.any())

    def test_no_future_information(self):
        """Logits at positions < j are unchanged when inputs at positions >= j change."""
        base, _, _ = self.run_ss(self.x, 0.6)
        for j in (9, 20, self.x.shape[1] - 1):
            perturbed = self.x.clone()
            pitch_after = self.tensors['is_pitch'][perturbed] & (torch.arange(perturbed.shape[1]) >= j)
            perturbed[pitch_after] = self.vocab['P:+0']
            logits, _, _ = self.run_ss(perturbed, 0.6)
            torch.testing.assert_close(logits[:, :j], base[:, :j])

    def test_substituted_duration_targets_are_masked(self):
        y = torch.arange(12).reshape(2, 6) + 3
        substituted = torch.zeros_like(y, dtype=torch.bool)
        substituted[0, 2] = True
        masked = F.masked_targets(y, substituted, 0)
        self.assertEqual(int(masked[0, 2]), 0)
        self.assertTrue(torch.equal(masked[~substituted], y[~substituted]))
        self.assertTrue(torch.equal(F.masked_targets(y, substituted, 0, enabled=False), y))


class ConfigTests(unittest.TestCase):
    def test_schedule_and_learning_rate(self):
        c = F.FinetuneConfig(mode='scheduled_sampling', steps_per_epoch=10)
        self.assertEqual([F.substitution_probability(c, s) for s in (0, 9, 10, 25, 49, 500)], [0.0, 0.0, 0.05, 0.10, 0.20, 0.20])
        self.assertEqual(F.substitution_probability(replace(c, mode='teacher_forcing'), 30), 0.0)
        self.assertAlmostEqual(F.learning_rate(c, 0, 50), c.learning_rate / c.warmup_steps)
        self.assertAlmostEqual(F.learning_rate(c, 50, 500), c.learning_rate)
        self.assertAlmostEqual(F.learning_rate(c, 500, 500), c.learning_rate * c.min_lr_ratio)

    def test_invalid_configs_are_refused(self):
        for bad in (dict(mode='x'), dict(ss_schedule=[0.1]), dict(mode='teacher_forcing', ss_schedule=[0, 0.1, 0, 0, 0]),
                    dict(mode='scheduled_sampling', ss_schedule=[0, 0, 0, 0, 1.0])):
            with self.assertRaises(ValueError):
                F.validate(F.FinetuneConfig(**bad))

    def test_treatment_and_control_differ_only_in_mode_and_schedule(self):
        c = {n: F.read_config(CONFIGS / f'{n}.json') for n in ('v3_finetune_teacher_forcing', 'v3_finetune_scheduled_sampling',
                                                              'v3_finetune_teacher_forcing_s43', 'v3_finetune_scheduled_sampling_s43')}
        self.assertEqual(F.matched_fields(c['v3_finetune_teacher_forcing'], c['v3_finetune_scheduled_sampling']),
                         {'name', 'mode', 'ss_schedule'})
        self.assertEqual(F.matched_fields(c['v3_finetune_teacher_forcing_s43'], c['v3_finetune_scheduled_sampling_s43']),
                         {'name', 'mode', 'ss_schedule'})
        self.assertEqual(F.matched_fields(c['v3_finetune_teacher_forcing'], c['v3_finetune_teacher_forcing_s43']), {'name', 'seed'})
        for config in c.values():
            self.assertEqual(config.learning_rate, 1e-4)
            self.assertEqual(config.base_checkpoint, 'models/v3/v3_stretch_moderate_s42/best.pt')
        self.assertEqual(c['v3_finetune_scheduled_sampling'].ss_schedule, [0.0, 0.05, 0.10, 0.15, 0.20])

    @unittest.skipUnless(BASE.is_file(), 'base checkpoint not present')
    def test_pinned_base_hash_matches_the_local_checkpoint(self):
        config = F.read_config(CONFIGS / 'v3_finetune_scheduled_sampling.json')
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(), config.base_checkpoint_sha256)


class DriftMeasureTests(unittest.TestCase):
    def test_events_and_measures(self):
        tokens = ['P:+0', 'D:03l', 'P:+1', 'D:03l', 'R:1', 'P:+13', 'D:03l', 'P:+1', 'D:03l', 'B:2', 'P:+4']   # last is incomplete
        ev = DR.events(tokens)
        self.assertEqual(ev, [('note', 0), ('note', 1), ('rest',), ('note', 13), ('note', 1), ('break',)])
        self.assertEqual(E.prefix_tokens(tokens, 3), tokens[:5])
        prompt = [('note', 0), ('note', 2), ('note', 3)]
        profile = np.full(12, 1 / 12)
        row = DR.continuation_measures(prompt, ev, {1, 4}, profile)
        self.assertAlmostEqual(row['characteristic_share'], 3 / 4)
        self.assertEqual(row['boundary_jump'], 3)
        self.assertAlmostEqual(row['large_leap_fraction'], 2 / 4)          # 3->0, 0->1, 1->13, 13->1
        self.assertAlmostEqual(row['outside_prompt_register'], 1 / 4)
        self.assertEqual(row['characteristic_share_1_8'], row['characteristic_share'])
        self.assertEqual(DR.longest_loop([1, 2, 1, 2, 1, 2]), 3)
        self.assertAlmostEqual(DR.repeated_share([1, 2, 3, 4, 1, 2, 3, 4]), 1 - 4 / 5)

    def test_paired_difference_is_by_performance(self):
        a = [{'performance_id': p, 'm': v} for p, v in (('x', 1.0), ('x', 3.0), ('y', 2.0))]
        b = [{'performance_id': p, 'm': v} for p, v in (('x', 1.0), ('y', 1.0))]
        d = E.paired_difference(a, b, 'm', resamples=200)
        self.assertAlmostEqual(d['mean'], 1.0)
        self.assertEqual(d['performances'], 2)
        self.assertIsNone(E.checks([], [], {}))


@unittest.skipUnless(HAS_REAL, 'needs data/processed/taqasim_v3 and models/v3/v3_stretch_moderate_s42/best.pt')
class FinetuneLoopTests(unittest.TestCase):
    def smoke(self, **changes):
        return replace(F.read_config(CONFIGS / 'v3_finetune_smoke.json'), probe_tasks=0, **changes)

    def train(self, config, out, **kw):
        return F.finetune(PACKAGE, config, out, device='cpu', log=lambda *_: None, root=ROOT, **kw)

    def test_control_and_treatment_share_data_and_are_identical_while_p_is_zero(self):
        ss = self.smoke()
        tf = replace(ss, name='tf', mode='teacher_forcing', ss_schedule=[0.0, 0.0])
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.train(tf, a)
            self.train(ss, b)
            wa = torch.load(Path(a) / 'epoch_1.pt', weights_only=True)['state_dict']
            wb = torch.load(Path(b) / 'epoch_1.pt', weights_only=True)['state_dict']
            for k in wa:
                self.assertTrue(torch.equal(wa[k], wb[k]), k)
            fa = torch.load(Path(a) / 'final.pt', weights_only=True)['state_dict']
            fb = torch.load(Path(b) / 'final.pt', weights_only=True)['state_dict']
            self.assertFalse(all(torch.equal(fa[k], fb[k]) for k in fa))
            history = json.loads((Path(b) / 'history.json').read_text(encoding='utf-8'))
            self.assertEqual([h['epoch'] for h in history], [0, 1, 2])
            self.assertGreater(history[-1]['changed_rate'], 0)
            _, meta = load(Path(b) / 'final.pt')
            self.assertFalse(meta['test_set_used'])
            self.assertEqual(meta['base_checkpoint_sha256'], ss.base_checkpoint_sha256)

    def test_interrupted_run_resumes_to_identical_weights(self):
        config = self.smoke()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self.train(config, a)

            class Disconnect(Exception):
                pass

            def drop(message):
                if message.startswith('epoch   1'):
                    raise Disconnect
            with self.assertRaises(Disconnect):
                F.finetune(PACKAGE, config, b, device='cpu', log=drop, root=ROOT)
            self.train(config, b)
            wa = torch.load(Path(a) / 'final.pt', weights_only=True)['state_dict']
            wb = torch.load(Path(b) / 'final.pt', weights_only=True)['state_dict']
            for k in wa:
                self.assertTrue(torch.equal(wa[k], wb[k]), k)
            with self.assertRaises(RuntimeError):   # a different config never resumes into the same folder
                self.train(replace(config, seed=99), b)

    def test_base_checkpoint_is_protected_and_pinned(self):
        before = hashlib.sha256(BASE.read_bytes()).hexdigest()
        with self.assertRaises(RuntimeError):
            self.train(self.smoke(), BASE.parent)
        with self.assertRaises(RuntimeError):
            self.train(self.smoke(base_checkpoint_sha256='0' * 64), tempfile.mkdtemp())
        self.assertEqual(hashlib.sha256(BASE.read_bytes()).hexdigest(), before)

    def test_export_imports_safely(self):
        from src.v3 import import_runs as I
        config = self.smoke()
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / 'runs'
            self.train(config, runs / config.name)
            result = F.export_runs(runs, [config.name, 'missing_run'], Path(tmp) / 'export.zip', CONFIGS)
            self.assertEqual((result['exported'], result['skipped']), ([config.name], ['missing_run']))
            with zipfile.ZipFile(result['zip']) as archive:
                self.assertNotIn(f'{config.name}/last.pt', archive.namelist())
            summary = I.import_runs(result['zip'], Path(tmp) / 'dest', configs=CONFIGS,
                                    data_manifest=PACKAGE / 'v3_manifest.json')
            self.assertIn(config.name, summary)
            self.assertTrue((Path(tmp) / 'dest' / config.name / 'final.pt').is_file())
            with self.assertRaises(ValueError):   # never overwrites
                I.import_runs(result['zip'], Path(tmp) / 'dest', configs=CONFIGS, data_manifest=PACKAGE / 'v3_manifest.json')

    def test_colab_bundle_holds_no_test_data_and_verifies(self):
        from src.v3 import package_finetune as PF
        freeze = json.loads((ROOT / 'configs/taqasim_v1/split_freeze.json').read_text(encoding='utf-8'))
        test_ids = [p['performance_id'] for p in freeze['test']]
        with tempfile.TemporaryDirectory() as tmp:
            result = PF.run(ROOT, output=Path(tmp) / 'bundle.zip')
            with zipfile.ZipFile(result['bundle']) as archive:
                manifest = json.loads(archive.read('BUNDLE_MANIFEST.json'))
                self.assertEqual(manifest['test_performances_included'], 0)
                self.assertIn('models/v3/v3_stretch_moderate_s42/best.pt', manifest['files'])
                for name, digest in manifest['files'].items():
                    data = archive.read(name)
                    self.assertEqual(hashlib.sha256(data).hexdigest(), digest)
                    if name.endswith('.jsonl'):
                        self.assertFalse(any(t in data.decode('utf-8') for t in test_ids), name)

    def test_listening_excerpts_match_the_earlier_rounds(self):
        from src.listening_package import choose_tasks as original
        from src.v3.finetune_listening import choose_tasks
        from src.v3.train import load_package
        package = load_package(PACKAGE)
        tasks = json.loads((PACKAGE / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
        by_id = {p['performance_id']: p for p in package['validation']}
        cells = {pid: {'maqam': p['maqam'], 'dataset_group': p['dataset_group']} for pid, p in by_id.items()}
        self.assertEqual(choose_tasks(tasks, by_id), original(tasks, cells))


if __name__ == '__main__':
    unittest.main()
