"""Chunked generate-and-rerank (src.rerank, src.rerank_study): critic, chunking, controls, metrics."""

import json
import math
from pathlib import Path
import unittest

import numpy as np

from src import generation as G
from src import rerank as RR
from src import taqasim_preprocessing as P

V1 = Path('models/lstm_v1/best.pt')
V3 = Path('models/v3/v3_stretch_moderate_s42/best.pt')
DATA = Path(P.OUTPUT_DIR) / 'performances.jsonl'


def perf(offsets, maqam='Bayati', split='train'):
    tokens = [P.BREAK if o is None else f'N:{o:+d}:d3' for o in offsets]
    return {'split': split, 'maqam': maqam, 'tokens': tokens}


class CriticTests(unittest.TestCase):
    def setUp(self):
        # Mostly core notes; the rare class +1 only ever appears after +2 then +1 (a "modulation" move).
        core = [0, 2, 3, 5, 7, 5, 3, 2, 0, None] * 40
        modulation = [0, 2, 1, 2, 1, 0, None] * 4
        self.critic = RR.MaqamCritic.fit([perf(core + modulation), perf([0, 4, 7, 4, 0, None] * 20, 'Rast')])

    def test_training_split_only(self):
        with self.assertRaises(ValueError):
            RR.MaqamCritic.fit([perf([0, 2, 3], split='validation')])

    def test_rare_note_that_fits_its_context_is_not_penalised_for_rarity(self):
        fitting = self.critic.note_score('Bayati', [0, 2], 1)      # the trained modulation move
        out_of_place = self.critic.note_score('Bayati', [5, 7], 1)  # same rare note, unseen context
        common = self.critic.note_score('Bayati', [0, 2], 3)        # common note after the same context
        self.assertGreater(fitting, out_of_place)
        self.assertGreater(fitting, common - 1.0)  # PMI: rarity alone does not sink a well-placed rare note

    def test_scores_reset_at_phrase_breaks_and_ignore_silences(self):
        a = self.critic.score('Bayati', ['N:+0:d0', 'N:+2:d0'], ['N:+1:d0'])
        b = self.critic.score('Bayati', ['N:+0:d0', 'N:+2:d0'], ['R:r1', 'N:+1:d0'])
        c = self.critic.score('Bayati', ['N:+0:d0', 'N:+2:d0', P.BREAK], ['N:+1:d0'])
        self.assertAlmostEqual(a, b)
        self.assertNotAlmostEqual(a, c)
        self.assertEqual(self.critic.score('Bayati', [], ['R:r1']), -math.inf)

    def test_pseudo_conversion_keeps_pitches_and_silences(self):
        self.assertEqual(RR.pseudo_from_v1(['N:+3:d5', 'R:r2', P.BREAK, 'N:UNK:d1']),
                         ['N:+3:d0', 'R:r1', P.BREAK, 'N:UNK:d0'])


class FakeBackend:
    """Deterministic stand-in: each sample is the stream's first integers as note offsets."""

    def sample(self, history, events, rng):
        return [int(v) for v in rng.integers(0, 12, size=events)]

    def loglik(self, history, chunk):
        return -float(np.mean(chunk))  # prefers low offsets

    def pseudo(self, ids):
        return [f'N:{i:+d}:d0' for i in ids]


class ChunkingTests(unittest.TestCase):
    def test_every_chosen_chunk_is_an_unedited_candidate_and_rules_differ_only_in_choice(self):
        critic = RR.MaqamCritic.fit([perf([0, 2, 3, 5, 7, 5, 3, 2, 0, None] * 10), perf([0, 4, 7, None] * 5, 'Rast')])
        backend = FakeBackend()
        for rule in RR.RULES:
            ids, info = RR.chunked(backend, critic, 'Bayati', ['N:+0:d0'], 20, rule, 42, 7)
            self.assertEqual(len(ids), 20)
            self.assertEqual(info['events_sampled'], 20 * RR.CANDIDATES)
            history = []
            for index, choice in enumerate(info['choices']):
                n = min(RR.CHUNK, 20 - index * RR.CHUNK)
                pool = [backend.sample(history, n, RR.candidate_rng(42, 7, index, k)) for k in range(RR.CANDIDATES)]
                self.assertEqual(ids[index * RR.CHUNK:index * RR.CHUNK + n], pool[choice])
                history += pool[choice]
        _, likely = RR.chunked(backend, critic, 'Bayati', [], 8, 'likelihood', 42, 7)
        pool = [backend.sample([], 8, RR.candidate_rng(42, 7, 0, k)) for k in range(RR.CANDIDATES)]
        self.assertEqual(likely['choices'][0], int(np.argmax([backend.loglik([], c) for c in pool])))

    def test_unknown_rule_is_rejected(self):
        with self.assertRaises(ValueError):
            RR.chunked(FakeBackend(), None, 'Bayati', [], 8, 'scale_filter', 1, 1)


@unittest.skipUnless(V1.is_file() and DATA.is_file(), 'LSTM v1 artifacts not present')
class V1BackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.lstm_model import load_checkpoint
        vocabulary = json.loads((Path(P.OUTPUT_DIR) / 'vocabulary.json').read_text(encoding='utf-8'))
        cls.vocab = vocabulary['token_to_id']
        cls.model, _ = load_checkpoint(V1)
        p = next(json.loads(line) for line in DATA.read_text(encoding='utf-8').splitlines()
                 if json.loads(line)['split'] == 'validation')
        cls.prompt, cls.maqam = p['token_ids'][:32], p['maqam']

    def test_default_generation_is_unchanged_by_the_new_option(self):
        config = G.DecodingConfig(register_margin=12)
        scorer = G.LSTMScorer(self.model, self.maqam)
        a = G.generate(scorer, self.prompt, 16, self.vocab, np.random.default_rng(5), config)
        b = G.generate(scorer, self.prompt, 16, self.vocab, np.random.default_rng(5), config, register_reference_ids=self.prompt)
        self.assertEqual(a, b)

    def test_plain_matches_the_studio_decoder_and_chunks_keep_the_original_register(self):
        backend = RR.V1Backend(self.model, self.vocab, self.maqam, self.prompt)
        studio = G.generate(G.LSTMScorer(self.model, self.maqam), self.prompt, 24, self.vocab,
                            np.random.default_rng([42, 9]), G.DecodingConfig(register_margin=12))['ids']
        self.assertEqual(RR.plain(backend, 24, 42, 9), studio)
        ids, _ = RR.chunked(backend, None, self.maqam, [], 32, 'random', 42, 9)
        notes = [G.note_pitch(backend.id_to_token[i]) for i in self.prompt]
        low, high = min(n for n in notes if n is not None) - 12, max(n for n in notes if n is not None) + 12
        generated = [G.note_pitch(backend.id_to_token[i]) for i in ids]
        self.assertTrue(all(low <= n <= high for n in generated if n is not None))
        self.assertTrue(math.isfinite(backend.loglik([], ids[:8])))


@unittest.skipUnless(V3.is_file() and Path('data/processed/taqasim_v3/v3_vocabulary.json').is_file(), 'v3 artifacts not present')
class V3BackendTests(unittest.TestCase):
    def test_chunks_end_on_whole_events_and_respect_the_register(self):
        from src.rerank_study import backend_factory, load_inputs
        inputs = load_inputs()
        task = inputs['tasks'][0]
        backend, prompt_pseudo, maqam = backend_factory('v3_stretch_moderate_s42', inputs)(task)
        ids, info = RR.chunked(backend, inputs['critic'], maqam, prompt_pseudo, 16, 'maqam', 42, 3)
        tokens = [backend.id_to_token[i] for i in ids]
        for a, b in zip(tokens, tokens[1:]):
            if a.startswith('P:'):
                self.assertTrue(b.startswith('D:'))   # no chunk boundary splits a note
        self.assertEqual(len(backend.pseudo(ids)), 16)
        low, high = backend.register
        self.assertTrue(all(low <= int(t[2:]) <= high for t in tokens if t.startswith('P:') and t != 'P:UNK'))
        self.assertTrue(all(t['split'] == 'validation' for t in inputs['tasks']))


class StudyMetricTests(unittest.TestCase):
    def test_blocks_phrase_endings_and_tonic_counts(self):
        from src.rerank_study import metrics
        profiles = {'Bayati': {pc: (0.001 if pc == 1 else 0.999 / 11) for pc in range(12)}}
        critic = RR.MaqamCritic.fit([perf([0, 2, 1, 0, None] * 5), perf([0, 4, 7, None] * 5, 'Rast')])
        pseudo = ['N:+2:d0', 'N:+1:d0', 'N:+0:d0', P.BREAK] + ['N:+3:d0'] * 4 + ['N:+1:d0', 'N:+1:d0', 'N:+2:d0', 'N:+0:d0',
                                                                                P.BREAK, 'N:+5:d0', 'N:+7:d0', 'N:+0:d0']
        row = metrics(['N:+0:d0'], pseudo, 'Bayati', {'profiles': profiles, 'critic': critic}, 16)
        self.assertEqual(row['block_characteristic_share'], [1 / 7, 2 / 7])
        self.assertEqual(row['late_characteristic_share'], 2 / 7)
        self.assertEqual((row['phrase_ends'], row['phrase_end_tonic'], row['phrase_end_classes']), (2, 2, [0, 0]))


if __name__ == '__main__':
    unittest.main()
