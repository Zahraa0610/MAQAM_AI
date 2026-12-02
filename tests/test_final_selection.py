"""Tests for the final model-selection study (src/final_selection). Uses local private data; skipped if absent."""

import unittest
from pathlib import Path

import numpy as np

from src.final_selection import systems as SY

DATA = Path('data/processed/taqasim_v3/v3_manifest.json')


class CombineTests(unittest.TestCase):
    def test_combine_endpoints_and_normalisation(self):
        q = np.array([0.7, 0.2, 0.1])
        a = np.array([0.1, 0.3, 0.6])
        np.testing.assert_allclose(SY.combine(q, a, 0.0, 'poe'), q)
        np.testing.assert_allclose(SY.combine(q, a, 1.0, 'poe'), a)
        np.testing.assert_allclose(SY.combine(q, a, 1.0, 'mix'), a)
        for mode in ('poe', 'mix'):
            self.assertAlmostEqual(SY.combine(q, a, 0.5, mode).sum(), 1.0)
        np.testing.assert_allclose(SY.combine(q, a, 0.5, 'mix'), (q + a) / 2)

    def test_poe_survives_zero_probability(self):
        q = np.array([0.5, 0.5, 0.0])
        a = np.array([0.0, 0.5, 0.5])
        np.testing.assert_allclose(SY.combine(q, a, 0.5, 'poe'), [0.0, 1.0, 0.0])


@unittest.skipUnless(DATA.exists(), 'private v3 data not available')
class GuidedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from src.final_selection import study as ST
        torch.set_num_threads(1)
        cls.ST = ST
        cls.inputs = ST.load_inputs()
        cls.v3 = ST.load_v3(cls.inputs, 'v3_stretch_moderate_s42')
        cls.v1 = ST.load_v1(cls.inputs)

    def _task(self, maqam):
        return next(t for t in self.inputs['tasks'] if t['maqam'] == maqam)

    def test_only_validation_tasks(self):
        self.assertTrue(all(t['split'] == 'validation' for t in self.inputs['tasks']))
        self.assertEqual(len(self.inputs['tasks']), 106)

    def test_w0_reproduces_served_v3_sampler(self):
        from src.v3 import representation as V
        from src.v3.model import generate
        for maqam in ('Rast', 'Bayati'):
            task = self._task(maqam)
            p = self.inputs['validation'][task['performance_id']]
            a = p['arrays']
            ids, tempo = V.encode(a, self.inputs['vocab'], self.inputs['stats'], 1.0, task['prompt_start'], task['cut'],
                                  bos=task['prompt_start'] == 0)
            served = generate(self.v3, ids, tempo, maqam, self.inputs['vocab'], 40, np.random.default_rng(7),
                              tempo_mode='lock', stats=self.inputs['stats'], register=(-20, 20))['tokens']
            aux = self.ST.aux_factory(self.inputs, 'lstm_v1', self.v1)(maqam)
            hist = self.inputs['v1_val'][task['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
            guided = SY.generate_guided(self.v3, ids, tempo, maqam, self.inputs['vocab'], 40, np.random.default_rng(7),
                                        aux=aux, aux_history=hist, v1_vocab=self.inputs['v1_vocab'],
                                        v1_edges=self.inputs['v1_edges'], stats=self.inputs['stats'], w=0.0,
                                        register=(-20, 20))['tokens']
            self.assertEqual(served, guided)

    def test_hybrid_is_grammatical_and_in_register(self):
        from src.v3 import representation as V
        task = self._task('Bayati')
        p = self.inputs['validation'][task['performance_id']]
        a = p['arrays']
        ids, tempo = V.encode(a, self.inputs['vocab'], self.inputs['stats'], 1.0, task['prompt_start'], task['cut'],
                              bos=task['prompt_start'] == 0)
        aux = self.ST.aux_factory(self.inputs, 'lstm_v1', self.v1)(p['maqam'])
        hist = self.inputs['v1_val'][task['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
        tokens = SY.generate_guided(self.v3, ids, tempo, p['maqam'], self.inputs['vocab'], 48, np.random.default_rng(1),
                                    aux=aux, aux_history=hist, v1_vocab=self.inputs['v1_vocab'],
                                    v1_edges=self.inputs['v1_edges'], stats=self.inputs['stats'], w=1.0,
                                    register=(-5, 7))['tokens']
        events = sum(t.startswith(('D:', 'R:', 'B:')) for t in tokens)
        self.assertEqual(events, 48)
        for prev, t in zip(tokens, tokens[1:]):
            if prev.startswith('P:'):
                self.assertTrue(t.startswith('D:'))
            if prev.startswith(('R:', 'B:')):
                self.assertTrue(t.startswith('P:'))
        for t in tokens:
            if t.startswith('P:'):
                self.assertNotEqual(t, 'P:UNK')
                self.assertTrue(-5 <= int(t[2:]) <= 7)
        tl = SY.v3_timeline(tokens, self.inputs['stats'], p['maqam'])
        row = self.ST.rhythm_row(tl, None)
        self.assertEqual(row['overlaps'], 0)
        self.assertEqual(row['nonpositive'], 0)

    def test_v3_to_v1_event_mapping(self):
        stats, edges = self.inputs['stats'], self.inputs['v1_edges']
        self.assertEqual(SY.v1_token_for('B:2', None, stats, edges), '<BREAK>')
        self.assertIn(SY.v1_token_for('R:1', None, stats, edges), ('R:r1', 'R:r2'))
        tok = SY.v1_token_for('D:16l', 3, stats, edges)
        self.assertEqual(tok, 'N:+3:d8')  # longest v3 bin (~3.2 s) -> v1's top bin
        self.assertIn(tok, self.inputs['v1_vocab'])


if __name__ == '__main__':
    unittest.main()
