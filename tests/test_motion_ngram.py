"""Direction / interval n-grams (src/motion_ngram.py): representation, normalisation, equivalence."""

import math
from pathlib import Path
import unittest

import numpy as np

from src import generation as G
from src import motion_ngram as MN
from src import ngram as N
from src import taqasim_preprocessing as P

ROOT = Path(__file__).resolve().parents[1]
HAVE_DATA = (ROOT / P.OUTPUT_DIR / 'performances.jsonl').exists()
TINY_VOCAB = {'token_to_id': {t: i for i, t in enumerate(
    [P.BOS, P.BREAK, P.EOS, P.PAD] + [f'N:{p}:d{d}' for p in ('+0', '+2', '+4', 'UNK') for d in (1, 2)] + ['R:r1', 'R:r2'])},
    'pitch_offsets': [0, 2, 4]}


class EncodingTests(unittest.TestCase):
    def test_direction_encoding_matches_the_professor_example(self):
        space = MN.MotionSpace('direction', TINY_VOCAB, emissions={})
        # C -> D -> E -> D -> D  becomes START UP UP DOWN SAME (durations kept)
        tokens = ['N:+0:d1', 'N:+2:d1', 'N:+4:d2', 'N:+2:d1', 'N:+2:d2']
        out, prev = space.encode(tokens)
        self.assertEqual([t.split(':')[1] for t in out], ['START', 'UP', 'UP', 'DOWN', 'SAME'])
        self.assertEqual([t.split(':')[2] for t in out], ['d1', 'd1', 'd2', 'd1', 'd2'])
        self.assertEqual(prev, 2)

    def test_break_and_unk_reset_the_chain_but_rests_do_not(self):
        space = MN.MotionSpace('interval', TINY_VOCAB, intervals=[-2, 0, 2], emissions={})
        out, _ = space.encode(['N:+0:d1', 'R:r1', 'N:+2:d1', P.BREAK, 'N:+4:d1', 'N:UNK:d1', 'N:+2:d1'])
        self.assertEqual(out, ['M:START:d1', 'R:r1', 'M:+2:d1', P.BREAK, 'M:START:d1', 'M:UNK:d1', 'M:START:d1'])

    def test_unseen_interval_becomes_oov(self):
        space = MN.MotionSpace('interval', TINY_VOCAB, intervals=[2], emissions={})
        out, _ = space.encode(['N:+0:d1', 'N:+4:d1'])
        self.assertEqual(out[1], 'M:OOV:d1')


@unittest.skipUnless(HAVE_DATA, 'frozen taqasim_v1 export not available')
class FittedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = N.load_dataset(ROOT)
        cls.train = [p for p in cls.data['performances'] if p['split'] == 'train']
        cls.validation = [p for p in cls.data['performances'] if p['split'] == 'validation']
        cls.vocab = cls.data['vocabulary']['token_to_id']
        cls.spaces = {rep: MN.build_space(rep, cls.data['vocabulary'], cls.train) for rep in MN.REPRESENTATIONS}
        cls.models = {rep: MN.fit_models(cls.spaces[rep], cls.train, 3) for rep in MN.REPRESENTATIONS}

    def test_fitting_refuses_held_out_performances(self):
        with self.assertRaises(ValueError):
            MN.build_space('direction', self.data['vocabulary'], self.validation[:1])

    def test_pitch_representation_reproduces_the_original_ngram(self):
        original = N.fit(self.train, 3, self.vocab, maqam='Rast')
        scorer = MN.MotionScorer(self.spaces['pitch'], self.models['pitch']['Rast'], 'Rast')
        perf = next(p for p in self.validation if p['maqam'] == 'Rast')
        history = [self.vocab[P.BOS]] + perf['token_ids'][:20]
        self.assertTrue(np.allclose(np.exp(scorer(history)), original.distribution(history), atol=1e-12))

    def test_every_representation_is_a_proper_distribution_over_the_374_events(self):
        perf = next(p for p in self.validation if p['maqam'] == 'Bayati')
        for rep in MN.REPRESENTATIONS:
            scorer = MN.MotionScorer(self.spaces[rep], self.models[rep]['Bayati'], 'Bayati')
            for cut in (1, 5, 33):
                p = np.exp(scorer([self.vocab[P.BOS]] + perf['token_ids'][:cut]))
                self.assertEqual(len(p), 374)
                self.assertAlmostEqual(float(p.sum()), 1.0, places=9)
                self.assertTrue(np.all(p >= 0))
                self.assertGreater(p[perf['token_ids'][cut]], 0, f'{rep} gives zero mass to a real event')

    def test_direction_emissions_are_normalised_and_respect_direction(self):
        space = self.spaces['direction']
        E = space.emission(7, 'Rast')
        rows = E.sum(axis=1)
        for move, total in zip(space.moves, rows):
            self.assertTrue(math.isclose(total, 1.0, abs_tol=1e-9) or total == 0, move)
        offs = np.array(space.offsets)
        self.assertEqual(E[space.moves.index('START')].sum(), 0)       # START impossible inside a chain
        self.assertTrue(np.all(E[space.moves.index('UP'), :-1][offs <= 7] == 0))
        self.assertTrue(np.all(E[space.moves.index('DOWN'), :-1][offs >= 7] == 0))
        self.assertEqual(E[space.moves.index('SAME'), space.pitch_index[7]], 1.0)
        start = space.emission(None, 'Rast')
        self.assertAlmostEqual(start[space.moves.index('START')].sum(), 1.0)
        self.assertEqual(start[space.moves.index('UP')].sum(), 0)      # no direction without a previous note

    def test_product_scorer_is_normalised_and_generation_is_deterministic(self):
        scorer = MN.ProductScorer([MN.MotionScorer(self.spaces[r], self.models[r]['Rast'], 'Rast')
                                   for r in ('pitch', 'interval')])
        perf = next(p for p in self.validation if p['maqam'] == 'Rast')
        prompt = perf['token_ids'][:32]
        self.assertAlmostEqual(float(np.exp(scorer(prompt)).sum()), 1.0, places=9)
        config = G.DecodingConfig(temperature=1.0, register_margin=12)
        a = G.generate(scorer, prompt, 16, self.vocab, N.task_rng(42, 'x'), config)['ids']
        b = G.generate(scorer, prompt, 16, self.vocab, N.task_rng(42, 'x'), config)['ids']
        self.assertEqual(a, b)
        self.assertEqual(len(a), 16)

    def test_save_and_load_round_trip(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            MN.save(self.spaces['interval'], self.models['interval'], folder)
            space, models = MN.load(folder, 'interval', self.data['vocabulary'])
            history = [self.vocab[P.BOS]] + self.validation[0]['token_ids'][:10]
            m = self.validation[0]['maqam']
            a = MN.MotionScorer(self.spaces['interval'], self.models['interval'][m], m)(history)
            b = MN.MotionScorer(space, models[m], m)(history)
            self.assertTrue(np.allclose(a, b))


if __name__ == '__main__':
    unittest.main()
