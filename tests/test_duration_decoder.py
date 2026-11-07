"""Train-only fitting, held-out guards, deterministic playback and preserved benchmarks."""

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src import duration_decoder as C
from src import duration_playback_diagnostics as D
from src import playback as R
from src import taqasim_preprocessing as P

EDGES = [.02, .03, .05, .08, .12, .2, .35, .6, 1.]


def performance(pid='a', split='train', maqam='Rast'):
    return {'performance_id': pid, 'split': split, 'maqam': maqam,
            'tokens': ['N:+0:d8'] * 3 + ['R:r1', P.BREAK],
            'events': {'duration_s': [.9, 1.2, 6., .3, 2.],
                       'kind': ['note'] * 3 + ['rest', 'break']}}


class DurationDecoderTests(unittest.TestCase):
    def test_median_and_mean_are_training_class_statistics(self):
        p = performance()
        original = copy.deepcopy(p)
        median = C.fit_decoder([p], {'a'}, EDGES)
        mean = C.fit_decoder([p], {'a'}, EDGES, method='mean')
        self.assertEqual(median('N:+0:d8', 'Rast'), 1.2)
        self.assertEqual(median('N:+12:d8', 'Rast'), 1.2)
        self.assertAlmostEqual(mean('N:+0:d8', 'Rast'), 2.7)
        self.assertEqual(median('R:r1', 'Rast'), .3)
        self.assertEqual(median(P.BREAK, 'Rast'), 2.)
        self.assertEqual(p, original)

    def test_held_out_and_wrong_membership_fail_closed(self):
        for split in ('validation', 'test'):
            with self.assertRaisesRegex(ValueError, 'training'):
                C.fit_decoder([performance(split=split)], {'a'}, EDGES)
        with self.assertRaisesRegex(ValueError, 'membership'):
            C.fit_decoder([performance()], {'other'}, EDGES)

    def test_training_only_method_selection_is_deterministic(self):
        ps = []
        for i in range(8):
            p = performance(str(i), maqam='Rast' if i < 4 else 'Bayati')
            p['tokens'] = ['N:+0:d8'] * 64
            p['events'] = {'duration_s': [1 + .1 * i] * 64, 'kind': ['note'] * 64}
            ps.append(p)
        first = C.training_cross_validation(ps, {str(i) for i in range(8)}, EDGES, folds=2)
        second = C.training_cross_validation(ps[::-1], {str(i) for i in range(8)}, EDGES, folds=2)
        self.assertEqual(first['scores_seconds'], second['scores_seconds'])
        self.assertEqual(first['folds'], second['folds'])
        self.assertFalse(first['validation_used_for_selection'])

    def test_save_load_order_independence_and_vocab_guard(self):
        ps = [performance('a'), performance('b', maqam='Bayati')]
        a = C.fit_decoder(ps, {'a', 'b'}, EDGES, vocabulary_sha256='known')
        b = C.fit_decoder(ps[::-1], {'a', 'b'}, EDGES, vocabulary_sha256='known')
        self.assertEqual(a, b)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'profile.json'
            a.save(path)
            self.assertEqual(C.DurationDecoder.load(path, 'known'), a)
            with self.assertRaisesRegex(ValueError, 'vocabulary'):
                C.DurationDecoder.load(path, 'different')

    def test_fallback_and_invalid_tokens(self):
        decoder = C.fit_decoder([performance()], {'a'}, EDGES)
        self.assertEqual(decoder('N:+2:d4', 'Rast'), P.decode_duration('N:+2:d4', EDGES))
        for token in (P.PAD, P.BOS, P.EOS, 'N:+0:d9'):
            with self.assertRaises(ValueError):
                decoder(token, 'Rast')

    def test_opt_in_rendering_keeps_pitches_and_legacy_default(self):
        decoder = C.fit_decoder([performance()], {'a'}, EDGES)
        tokens = ['N:+0:d8', 'R:r1', 'N:+2:d4']
        old = R.token_timeline(tokens, 'Rast', EDGES)
        new = R.token_timeline(tokens, 'Rast', EDGES, duration_decoder=decoder)
        self.assertEqual([n['pitch'] for n in old.notes], [n['pitch'] for n in new.notes])
        self.assertEqual(R.token_timeline(tokens, 'Rast', EDGES), old)
        self.assertEqual(new.notes[0]['offset'], 1.2)

    def test_invalid_source_seconds_and_invalid_callback(self):
        p = performance()
        p['events']['duration_s'][0] = float('nan')
        with self.assertRaises(ValueError):
            C.fit_decoder([p], {'a'}, EDGES)
        with self.assertRaises(ValueError):
            R.token_timeline(['N:+0:d4'], 'Rast', EDGES, duration_decoder=lambda *args: -1)

    def test_validation_gold_changes_errors_not_predictions(self):
        decoder = C.fit_decoder([performance()], {'a'}, EDGES)
        p = performance('v', split='validation')
        p['tokens'] = ['N:+0:d8'] * 64
        p['events'] = {'duration_s': [2.] * 64, 'kind': ['note'] * 64}
        tasks = [{'performance_id': 'v', 'task_id': 'v:cut32', 'maqam': 'Rast',
                  'split': 'validation', 'cut': 32, 'end_16': 48, 'end_32': 64}]
        first = C.validation_metrics([p], tasks, EDGES, decoder)
        p['events']['duration_s'] = [3.] * 64
        second = C.validation_metrics([p], tasks, EDGES, decoder)
        self.assertEqual(first['per_task'][0]['proposed_s'], second['per_task'][0]['proposed_s'])
        self.assertNotEqual(first['per_task'][0]['actual_s'], second['per_task'][0]['actual_s'])
        p['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'test'):
            C.validation_metrics([p], tasks, EDGES, decoder)

    def test_long_release_contains_full_tail(self):
        from test_playback import synthetic_bank
        with tempfile.TemporaryDirectory() as directory:
            bank = synthetic_bank(directory)
            bank = R.SampleBank(bank.path, release_s=1.5)
            timeline = R.Timeline(({'onset': 0., 'offset': .2, 'pitch': 69, 'velocity': 80},), .2)
            audio = bank.synthesize(timeline)
            self.assertEqual(len(audio), round(1.7 * R.SAMPLE_RATE))
            self.assertGreater(np.max(abs(audio[round(.3 * R.SAMPLE_RATE):])), 0)
            with self.assertRaises(ValueError):
                bank.synthesize(timeline, tail_s=.1)

    def test_fitting_and_validation_preserve_all_original_files(self):
        root = Path(__file__).resolve().parents[1]
        before = D.protected_hashes(root)
        _, vocab, training, validation, tasks, authorized = D.load_inputs(root)
        decoder = C.fit_decoder(training, authorized, vocab['duration_edges_s'])
        metrics = C.validation_metrics(validation, tasks, vocab['duration_edges_s'], decoder)
        self.assertEqual(len(decoder.training_ids), 139)
        self.assertEqual(len(metrics['per_task']), 212)
        self.assertEqual(before, D.protected_hashes(root))


if __name__ == '__main__':
    unittest.main()
