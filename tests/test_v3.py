"""taqasim_v3 representation, data package, model, sampling, training loop and resume."""

import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from src.v3 import representation as V
from src.v3.model import V3Config, V3LSTM, generate, load
from src.v3 import train as TR

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'data/processed/taqasim_v3'
HAS_PACKAGE = (PACKAGE / 'v3_manifest.json').is_file()


def fake_performance(split='train', maqam='Bayati', group='Rami'):
    """note(0.1, legato) note(0.1 ioi, sounding .02 -> detached) rest(.3) note(.5) break(1.5) note(2.5) x repeated."""
    kinds, pitch, seconds, onset, offset, basis = [], [], [], [], [], []
    now = 0.0
    pattern = [('note', 0, 0.1, 0.1, 'ioi'), ('note', 2, 0.1, 0.02, 'ioi'), ('note', 3, 0.2, 0.2, 'sounding'),
               ('rest', None, 0.3, None, 'silence'), ('note', 5, 0.5, 0.5, 'sounding'), ('break', None, 1.5, None, 'silence'),
               ('note', 7, 2.5, 2.5, 'ioi')]
    for _ in range(6):
        for kind, p, dur, sound, b in pattern:
            kinds.append(kind)
            pitch.append(p)
            seconds.append(dur)
            onset.append(now)
            offset.append(now + sound if sound is not None else None)
            basis.append(b)
            now += dur
    return {'performance_id': f'fake:{split}:{maqam}:{group}', 'maqam': maqam, 'dataset_group': group, 'split': split,
            'instrument': 'oud', 'events': {'kind': kinds, 'pitch_offset': pitch, 'duration_s': seconds, 'onset_s': onset,
                                             'offset_s': offset, 'duration_basis': basis}}


class RepresentationTests(unittest.TestCase):
    def setUp(self):
        self.train = [fake_performance(), fake_performance(maqam='Rast', group='Johnny')]
        self.vocab = V.build_vocabulary(list(range(-15, 34)))
        self.stats = V.fit(self.train)

    def test_vocabulary_layout(self):
        self.assertEqual(len(self.vocab), 3 + 50 + 32 + 3 + 3)
        self.assertEqual(sorted(self.vocab.values()), list(range(len(self.vocab))))
        self.assertEqual(self.vocab[V.PAD], 0)

    def test_fit_refuses_held_out_performances(self):
        with self.assertRaises(ValueError):
            V.fit([fake_performance(split='validation')])

    def test_encoding_follows_the_event_grammar_and_order(self):
        arrays = V.performance_arrays(self.train[0])
        ids, tempo = V.encode(arrays, self.vocab, self.stats, bos=True, eos=True)
        id_to_token = {i: t for t, i in self.vocab.items()}
        tokens = [id_to_token[i] for i in ids]
        self.assertEqual(tokens[0], V.BOS)
        self.assertEqual(tokens[-1], V.EOS)
        self.assertEqual(len(ids), len(tempo))
        body = tokens[1:-1]
        for a, b in zip(body, body[1:]):
            if a.startswith('P:'):
                self.assertTrue(b.startswith('D:'))
        self.assertEqual(body[:2], ['P:+0', body[1]])
        self.assertTrue(body[1].endswith('l'))           # legato
        self.assertTrue(body[3].endswith('s'))           # detached: 0.08 s silent gap merged in v1
        self.assertTrue(body[6].startswith('R:'))
        self.assertTrue(body[9].startswith('B:'))
        self.assertEqual(V.events_to_v1_like(body)[:4], ['N:+0:d0', 'N:+2:d0', 'N:+3:d0', 'R:r1'])

    def test_long_notes_get_their_own_bins(self):
        edges = self.stats['note_edges_s']
        self.assertEqual(int(V.note_bin(np.array([edges[-1] * 2]), edges)[0]), V.NOTE_BINS)
        self.assertLess(int(V.note_bin(np.array([edges[0]]), edges)[0]), V.NOTE_BINS)

    def test_tempo_is_causal_and_resets_after_breaks(self):
        arrays = V.performance_arrays(self.train[0])
        tempo = arrays['tempo_s']
        self.assertTrue(np.isnan(tempo[:V.TEMPO_MIN_NOTES]).all())
        first_break = int(np.where(arrays['kind'] == 2)[0][0])
        self.assertTrue(np.isnan(tempo[first_break + 1]))   # history cleared by the phrase break
        changed = dict(self.train[0])
        changed['events'] = {k: list(v) for k, v in self.train[0]['events'].items()}
        changed['events']['duration_s'][-1] = 99.0          # a future duration must not change past tempo
        np.testing.assert_array_equal(np.nan_to_num(V.performance_arrays(changed)['tempo_s'][:-1]), np.nan_to_num(tempo[:-1]))

    def test_stretching_slows_durations_and_tempo_but_keeps_pitches_and_kinds(self):
        arrays = V.performance_arrays(self.train[0])
        base, base_t = V.encode(arrays, self.vocab, self.stats, 1.0)
        slow, slow_t = V.encode(arrays, self.vocab, self.stats, 2.0)
        kinds = V.token_kinds(self.vocab)
        self.assertEqual(len(base), len(slow))
        np.testing.assert_array_equal(base[kinds[base] == 1], slow[kinds[slow] == 1])
        np.testing.assert_array_equal(kinds[base], kinds[slow])
        known = (base_t > 0) & (slow_t > 0)
        self.assertTrue(np.all(slow_t[known] >= base_t[known]))

    def test_decode_produces_monophonic_positive_timing(self):
        arrays = V.performance_arrays(self.train[0])
        ids, _ = V.encode(arrays, self.vocab, self.stats)
        id_to_token = {i: t for t, i in self.vocab.items()}
        notes, silences, total = V.decode([id_to_token[i] for i in ids], self.stats, 'Bayati')
        self.assertEqual(len(notes), int(np.sum(arrays['kind'] == 0)))
        self.assertTrue(all(n['offset'] > n['onset'] for n in notes))
        self.assertTrue(all(b['onset'] >= a['offset'] - 1e-12 for a, b in zip(notes, notes[1:])))
        self.assertGreater(total, notes[-1]['onset'])
        self.assertEqual(notes[0]['pitch'], 62)


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.vocab = V.build_vocabulary(list(range(-15, 34)))
        self.stats = V.fit([fake_performance(), fake_performance(maqam='Rast')])
        torch.manual_seed(0)
        self.model = V3LSTM(V3Config(vocab_size=len(self.vocab), token_dim=8, condition_dim=4, hidden_dim=16, layers=2)).eval()

    def test_forward_shapes_and_never_predicts_pad_or_bos(self):
        x = torch.randint(3, len(self.vocab), (2, 7))
        logits, state = self.model(x, torch.zeros_like(x), torch.tensor([0, 1]))
        self.assertEqual(tuple(logits.shape), (2, 7, len(self.vocab)))
        self.assertTrue(torch.all(logits[..., :2] <= -1e3))

    def test_state_carry_equals_full_sequence(self):
        x = torch.randint(3, len(self.vocab), (1, 12))
        t = torch.zeros_like(x)
        m = torch.tensor([1])
        full, _ = self.model(x, t, m)
        a, state = self.model(x[:, :5], t[:, :5], m)
        b, _ = self.model(x[:, 5:], t[:, 5:], m, state)
        torch.testing.assert_close(torch.cat([a, b], 1), full)

    def test_generation_respects_grammar_register_and_length(self):
        arrays = V.performance_arrays(fake_performance())
        ids, tempo = V.encode(arrays, self.vocab, self.stats, end=10, bos=True)
        for mode in ('lock', 'dynamic'):
            g = generate(self.model, ids, tempo, 'Bayati', self.vocab, 20, np.random.default_rng(3), tempo_mode=mode,
                         stats=self.stats, register=(-2, 9))
            tokens = g['tokens']
            events = [t for t in tokens if not t.startswith('P:')]
            self.assertEqual(len(events), 20)
            for a, b in zip(tokens, tokens[1:]):
                if a.startswith('P:'):
                    self.assertTrue(b.startswith('D:'))
                if a.startswith(('R:', 'B:')):
                    self.assertFalse(b.startswith(('R:', 'B:', 'D:')))
            self.assertTrue(all(-2 <= int(t[2:]) <= 9 for t in tokens if t.startswith('P:')))
            self.assertNotIn('P:UNK', tokens)

    def test_generation_is_deterministic_for_a_seed(self):
        arrays = V.performance_arrays(fake_performance())
        ids, tempo = V.encode(arrays, self.vocab, self.stats, end=10)
        a = generate(self.model, ids, tempo, 'Rast', self.vocab, 12, np.random.default_rng(5))
        b = generate(self.model, ids, tempo, 'Rast', self.vocab, 12, np.random.default_rng(5))
        self.assertEqual(a, b)


class SamplingTests(unittest.TestCase):
    def test_maqam_group_balance_gives_each_cell_equal_mass(self):
        perfs = [fake_performance(maqam=m, group=g) for m, g in
                 (('Bayati', 'Rami'), ('Bayati', 'Rami'), ('Bayati', 'Johnny'), ('Rast', 'Rami'))]
        for p in perfs:
            p['arrays'] = V.performance_arrays(p)
        w = TR.sampling_weights(perfs, 'maqam_group')
        self.assertAlmostEqual(w[0] + w[1], w[2])
        self.assertAlmostEqual(w[2], w[3])
        with self.assertRaises(ValueError):
            TR.sampling_weights(perfs, 'unknown')



class ModulationSamplingTests(unittest.TestCase):
    def setUp(self):
        self.perfs = [fake_performance(maqam=m, group=g) for m, g in (('Bayati', 'Rami'), ('Bayati', 'Johnny'), ('Rast', 'Rami'))]
        # Make the Johnny file modulation-rich: every 6th note becomes +11, about 8% of Bayati notes here.
        offsets = self.perfs[1]['events']['pitch_offset']
        note_positions = [i for i, o in enumerate(offsets) if o is not None]
        for k, i in enumerate(note_positions):
            if k % 6 == 0:
                offsets[i] = 11
        for p in self.perfs:
            p['arrays'] = V.performance_arrays(p)
        self.vocab = V.build_vocabulary(list(range(-15, 34)))
        self.stats = V.fit([{k: v for k, v in p.items() if k != 'arrays'} for p in self.perfs])

    def legacy_batch(self, sampler):
        """The pre-modulation sampling code, verbatim, for an exact draw-for-draw comparison."""
        c, out = sampler.config, []
        for _ in range(c.batch_size):
            p = sampler.performances[sampler.rng.choice(len(sampler.performances), p=sampler.weights)]
            n = len(p['arrays']['kind'])
            start = int(sampler.rng.integers(0, max(1, n - c.window // 2)))
            out.append((p['performance_id'], start, sampler.stretch()))
        return out

    def test_off_by_default_and_identical_to_the_previous_sampler(self):
        config = TR.TrainConfig(batch_size=6, window=10)
        a = TR.WindowSampler(self.perfs, self.vocab, self.stats, config, np.random.default_rng(9))
        b = TR.WindowSampler(self.perfs, self.vocab, self.stats, config, np.random.default_rng(9))
        new = []
        for _ in range(config.batch_size):
            p, start, _ = a.choose_window()
            new.append((p['performance_id'], start, a.stretch()))
        self.assertEqual(new, self.legacy_batch(b))

    def test_oversampling_prefers_modulation_rich_windows(self):
        def johnny_share(alpha):
            config = TR.TrainConfig(window=10, modulation_oversample=alpha, rare_class_threshold=0.1, balance='performance')
            sampler = TR.WindowSampler(self.perfs, self.vocab, self.stats, config, np.random.default_rng(1))
            return np.mean([sampler.choose_window()[0]['dataset_group'] == 'Johnny' for _ in range(600)])
        self.assertGreater(johnny_share(20.0), johnny_share(0.0) + 0.1)

    def test_rare_classes_come_from_training_notes_per_maqam(self):
        rare = TR.rare_classes(self.perfs, 0.1)
        self.assertNotIn(0, rare['Bayati'])         # the tonic is common
        self.assertIn(11, rare['Bayati'])           # the modulation note is rare in Bayati
        self.assertIn(11, rare['Rast'])             # and absent from Rast
        with self.assertRaises(ValueError):
            TR.WindowSampler(self.perfs, self.vocab, self.stats, TR.TrainConfig(modulation_oversample=-1), np.random.default_rng(0))

    def test_resume_signature_ignores_new_fields_at_their_defaults(self):
        base = TR.resume_signature(TR.TrainConfig())
        self.assertNotIn('modulation_oversample', base)
        self.assertIn('modulation_oversample', TR.resume_signature(TR.TrainConfig(modulation_oversample=10.0)))

    def test_prepared_experiments_differ_from_v3_main_only_where_documented(self):
        main, _ = TR.read_config(ROOT / 'configs/taqasim_v3/experiments/v3_main.json')
        expected = {'v3_main_s43': {'seed'}, 'v3_modulation_s42': {'modulation_oversample', 'rare_class_threshold'},
                    'v3_modulation_s43': {'seed', 'modulation_oversample', 'rare_class_threshold'},
                    'v3_stretch_moderate_s42': {'stretch_probability', 'stretch_range'},
                    'v3_stretch_moderate_s43': {'seed', 'stretch_probability', 'stretch_range'}}
        for name, keys in expected.items():
            tc, mc = TR.read_config(ROOT / f'configs/taqasim_v3/experiments/{name}.json')
            changed = {k for k, v in tc.__dict__.items() if v != main.__dict__[k]} - {'name'}
            self.assertEqual(changed, keys, name)

@unittest.skipUnless(HAS_PACKAGE, 'Build data/processed/taqasim_v3 first (python -m src.v3.build)')
class PackageAndTrainingTests(unittest.TestCase):
    def test_package_integrity_and_no_test_performances(self):
        package = TR.load_package(PACKAGE)
        freeze = json.loads((ROOT / 'configs/taqasim_v1/split_freeze.json').read_text(encoding='utf-8'))
        test_ids = {p['performance_id'] for p in freeze['test']}
        self.assertFalse(test_ids & {p['performance_id'] for p in package['train'] + package['validation']})
        self.assertEqual(len(package['validation']), 20)
        excluded = set(json.loads((ROOT / 'configs/taqasim_v3/data_filter.json').read_text(encoding='utf-8'))['exclude_from_training'])
        self.assertFalse(excluded & {p['performance_id'] for p in package['train']})
        self.assertEqual(len(package['vocabulary']['token_to_id']), 87)

    def test_tampered_package_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in PACKAGE.iterdir():
                shutil.copy(f, tmp)
            with open(Path(tmp) / 'v3_validation.jsonl', 'a', encoding='utf-8') as handle:
                handle.write('\n')
            with self.assertRaises(RuntimeError):
                TR.load_package(tmp)

    def test_events_align_with_frozen_v1_tasks(self):
        package = TR.load_package(PACKAGE)
        v1 = {json.loads(l)['performance_id']: json.loads(l) for l in
              (ROOT / 'data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines()}
        for p in package['validation']:
            self.assertEqual(p['events']['kind'], v1[p['performance_id']]['events']['kind'])

    def test_smoke_training_checkpoint_resume_and_cpu_export(self):
        tc = TR.TrainConfig(name='t', seed=3, batch_size=2, window=24, steps_per_epoch=2, max_epochs=2, warmup_steps=1,
                            save_every_steps=1, max_validation_performances=2, patience=5)
        mc = V3Config(token_dim=8, condition_dim=4, hidden_dim=16, layers=1, dropout=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            report = TR.train(PACKAGE, tc, mc, tmp, device='cpu', log=lambda *_: None)
            self.assertEqual(report['steps'], 4)
            self.assertFalse(report['test_set_used'])
            history = json.loads((Path(tmp) / 'history.json').read_text(encoding='utf-8'))
            self.assertEqual(len(history), 2)
            self.assertTrue(math.isfinite(history[-1]['validation']['all']['bits_per_event']))
            model, metadata = load(Path(tmp) / 'best.pt', expected_vocabulary_sha256=report['vocabulary_sha256'])
            self.assertEqual(next(model.parameters()).device.type, 'cpu')
            again = TR.train(PACKAGE, tc, mc, tmp, device='cpu', log=lambda *_: None)  # resume: nothing left to do
            self.assertEqual(again['steps'], 4)
            with self.assertRaises(RuntimeError):  # a different config must not resume into the same folder
                TR.train(PACKAGE, TR.TrainConfig(**{**tc.__dict__, 'seed': 4}), mc, tmp, device='cpu', log=lambda *_: None)

    def test_interrupted_run_resumes_to_the_same_weights(self):
        tc = TR.TrainConfig(name='r', seed=5, batch_size=2, window=24, steps_per_epoch=3, max_epochs=2, warmup_steps=1,
                            save_every_steps=1, max_validation_performances=2, patience=5)
        mc = V3Config(token_dim=8, condition_dim=4, hidden_dim=16, layers=1, dropout=0.0)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            TR.train(PACKAGE, tc, mc, a, device='cpu', log=lambda *_: None)

            class Disconnect(Exception):
                pass

            def drop(*_):
                raise Disconnect()  # fires at the first epoch boundary, before that epoch's checkpoint
            with self.assertRaises(Disconnect):
                TR.train(PACKAGE, tc, mc, b, device='cpu', log=drop)
            self.assertEqual(torch.load(Path(b) / 'last.pt', weights_only=False)['step'], 2)
            TR.train(PACKAGE, tc, mc, b, device='cpu', log=lambda *_: None)
            full = torch.load(Path(a) / 'last.pt', weights_only=False)['model']
            resumed = torch.load(Path(b) / 'last.pt', weights_only=False)['model']
            for key in full:
                torch.testing.assert_close(full[key], resumed[key])


    def test_a_gpu_checkpoint_resumes_on_cpu(self):
        """Colab can fall back to a CPU runtime: a mixed-precision scaler state must not block resuming."""
        tc = TR.TrainConfig(name='g', seed=6, batch_size=2, window=24, steps_per_epoch=3, max_epochs=2, warmup_steps=1,
                            save_every_steps=1, max_validation_performances=2, patience=5)
        mc = V3Config(token_dim=8, condition_dim=4, hidden_dim=16, layers=1, dropout=0.0)
        with tempfile.TemporaryDirectory() as tmp:
            class Disconnect(Exception):
                pass

            def drop(*_):
                raise Disconnect()
            with self.assertRaises(Disconnect):
                TR.train(PACKAGE, tc, mc, tmp, device='cpu', log=drop)
            state = torch.load(Path(tmp) / 'last.pt', weights_only=False)
            state['scaler'] = {'scale': 65536.0, 'growth_factor': 2.0, 'backoff_factor': 0.5, 'growth_interval': 2000,
                               '_growth_tracker': 0}
            torch.save(state, Path(tmp) / 'last.pt')
            messages = []
            report = TR.train(PACKAGE, tc, mc, tmp, device='cpu', log=messages.append)
            self.assertEqual(report['steps'], 6)
            self.assertTrue(any('float32' in m for m in messages))

if __name__ == '__main__':
    unittest.main()
