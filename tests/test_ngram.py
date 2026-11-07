"""Run with python -m unittest discover -s tests -v. Synthetic sequences only; no dataset needed."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import mido
import numpy as np

from src import ngram as N
from src import taqasim_preprocessing as P

VOCAB = P.build_vocabulary({0, 2, 4})          # 6 specials + 4 pitch values x 8 bins = 38 tokens
ID = VOCAB
A, B, C =ID["N:+0:d3"], ID["N:+2:d3"], ID["N:+4:d3"]
REST, BREAK, EOS, BOS, PAD, UNK = ID["R:r1"], ID[P.BREAK], ID[P.EOS], ID[P.BOS], ID[P.PAD], ID["N:UNK:d3"]
TOKENS = {i: t for t, i in ID.items()}


def perf(pid, ids, maqam="Rast", split="train", group="Rami"):
    return {"performance_id": pid, "maqam": maqam, "split": split, "dataset_group": group,
            "token_ids": ids, "tokens": [TOKENS[i] for i in ids]}


TRAIN = [perf("r1", [A, B, C, A, B, C]), perf("r2", [A, B, A, B, REST, C]),
         perf("b1", [C, C, B, BREAK, A], maqam="Bayati")]


class CountTests(unittest.TestCase):
    def test_raw_and_continuation_counts(self):
        model = N.fit(TRAIN, 2, ID, "Rast")
        ids, counts, total, types = model.levels[1][(A,)]
        self.assertEqual(dict(zip(ids.tolist(), counts.tolist())), {B: 4.0})   # A->B twice in each sequence
        self.assertEqual((total, types), (4.0, 1))
        bos_entry = model.levels[1][(BOS,)]
        self.assertEqual(bos_entry[2], 2.0)                                       # both Rast sequences start
        unigram = dict(zip(model.levels[0][()][0].tolist(), model.levels[0][()][1].tolist()))
        self.assertEqual(unigram[B], 1.0)         # B only ever follows A: one distinct predecessor
        self.assertEqual(unigram[EOS], 1.0)       # EOS follows C in both Rast sequences
        self.assertEqual(model.top_count([A], B), 4)
        self.assertEqual(model.top_count([A], C), 0)

    def test_discount_formula(self):
        self.assertAlmostEqual(N._discount([1, 1, 2, 5]), 2 / (2 + 2 * 1))
        self.assertEqual(N._discount([3, 4]), 0.5)
        self.assertEqual(N._discount([1, 1, 1]), 0.5)    # n2 = 0 would otherwise give D = 1


class ProbabilityTests(unittest.TestCase):
    def test_every_order_normalizes_and_excludes_specials(self):
        for order in N.ORDERS:
            model = N.fit(TRAIN, order, ID, "Rast")
            for history in ([], [A], [A, B], [C, C, C, C, C], [UNK, PAD]):
                p = model.distribution(history)
                self.assertAlmostEqual(p.sum(), 1.0, places=12)
                self.assertTrue((p > 0).sum() == len(ID) - 2)
                self.assertEqual((p[PAD], p[BOS]), (0.0, 0.0))

    def test_smoothing_and_backoff(self):
        model = N.fit(TRAIN, 3, ID, "Rast")
        seen = model.distribution([A, B])
        self.assertEqual(int(np.argmax(seen)), C)                     # A B -> C seen most often
        self.assertGreater(seen[UNK], 0.0)                            # never-seen token keeps mass
        unseen = model.distribution([C, C])                           # trigram history never seen
        self.assertEqual(model.longest_seen_history([C, C]), 1)       # backs off to bigram history (C,)
        self.assertTrue(np.allclose(unseen, model.distribution([UNK, C])))   # same backed-off history
        self.assertFalse(np.allclose(unseen, model.distribution([B, C])))    # (B, C) was seen: no backoff
        self.assertEqual(model.longest_seen_history([UNK, UNK]), 0)   # backs off to the unigram level
        self.assertTrue(np.allclose(model.distribution([UNK, UNK]), model.distribution([PAD, UNK])))
        self.assertGreater(model.distribution([UNK, UNK])[A], 0.0)

    def test_evaluation_rows_and_metrics(self):
        model = N.fit(TRAIN, 2, ID, "Rast")
        held = [perf("v1", [A, B, C], split="validation")]
        rows = N.evaluate(model, held, ID)
        self.assertEqual([r["target"] for r in rows], ["N:+0:d3", "N:+2:d3", "N:+4:d3", P.EOS])
        self.assertTrue(rows[1]["correct"])                           # A -> B is the training argmax
        summary = N.summarize(rows)
        self.assertAlmostEqual(summary["perplexity"], math.exp(summary["cross_entropy_nats"]))
        self.assertAlmostEqual(summary["cross_entropy_bits"], summary["cross_entropy_nats"] / math.log(2))


class LeakageAndConditioningTests(unittest.TestCase):
    def test_held_out_performances_are_rejected(self):
        for split in ("validation", "test"):
            with self.assertRaises(ValueError):
                N.fit(TRAIN + [perf("x", [A], split=split)], 2, ID)

    def test_maqam_models_use_only_their_maqam(self):
        rast, bayati = N.fit(TRAIN, 2, ID, "Rast"), N.fit(TRAIN, 2, ID, "Bayati")
        self.assertEqual(rast.training_ids, ["r1", "r2"])
        self.assertEqual(bayati.training_ids, ["b1"])
        self.assertEqual(int(np.argmax(rast.distribution([A]))), B)
        self.assertEqual(int(np.argmax(bayati.distribution([C]))), C)  # C C only in Bayati
        self.assertEqual(int(np.argmax(bayati.distribution([A]))), EOS)   # A ends the Bayati sequence
        pooled = N.fit(TRAIN, 2, ID)
        self.assertEqual(pooled.training_ids, ["b1", "r1", "r2"])
        self.assertEqual(N.fit(TRAIN, 2, ID, "Rast", exclude=["r2"]).training_ids, ["r1"])


class GenerationTests(unittest.TestCase):
    model = N.fit(TRAIN, 3, ID, "Rast")

    def test_seeded_generation_is_deterministic(self):
        runs = [N.generate(self.model, [A, B], 32, ID, N.task_rng(42, "task-1"))["ids"] for _ in range(2)]
        self.assertEqual(runs[0], runs[1])
        other = N.generate(self.model, [A, B], 32, ID, N.task_rng(42, "task-2"))["ids"]
        self.assertNotEqual(runs[0], other)
        greedy = N.generate(self.model, [A, B], 5, ID, N.task_rng(0, "x"), temperature=0)["ids"]
        self.assertEqual(greedy[0], C)

    def test_specials_never_emitted_and_grammar_respected(self):
        for seed in range(30):
            out = N.generate(self.model, [A, B], 32, ID, N.task_rng(seed, "t"), temperature=2.0)
            self.assertEqual(len(out["ids"]), 32)
            self.assertFalse(out["ended_with_eos"])
            self.assertFalse({PAD, BOS, EOS, UNK} & set(out["ids"]))
            self.assertFalse(any(t.startswith("N:UNK") for t in (TOKENS[i] for i in out["ids"])))
            silence = {REST, BREAK, ID["R:r2"]}
            sequence = [B] + out["ids"]
            self.assertFalse(any(a in silence and b in silence for a, b in zip(sequence, sequence[1:])))
        after_break = N.generate(self.model, [A, BREAK], 1, ID, N.task_rng(1, "t"), temperature=5.0)["ids"]
        self.assertNotIn(after_break[0], {REST, BREAK, ID["R:r2"]})

    def test_termination_and_length(self):
        eos_heavy = N.fit([perf("e", [A])] * 5, 2, ID)               # after A the next token is always EOS
        fixed = N.generate(eos_heavy, [A], 16, ID, N.task_rng(3, "t"))
        self.assertEqual(len(fixed["ids"]), 16)
        self.assertGreater(fixed["mean_masked_eos_probability"], 0.0)
        stopped = [N.generate(eos_heavy, [A], 16, ID, N.task_rng(s, "t"), stop_at_eos=True) for s in range(20)]
        self.assertTrue(any(r["ended_with_eos"] and len(r["ids"]) < 16 for r in stopped))
        self.assertTrue(all(len(r["ids"]) <= 16 for r in stopped))
        with self.assertRaises(ValueError):
            N.generate(self.model, [A], 4, ID, N.task_rng(0, "t"))   # order 3 needs two prompt events


class StatisticsTests(unittest.TestCase):
    def test_sequence_statistics_and_distance(self):
        tokens = ["N:+0:d3", "N:+2:d4", "R:r1", "N:+0:d3", "N:+2:d4", "R:r1", "N:+0:d3", P.BREAK]
        stats = N.sequence_statistics(tokens)
        self.assertEqual((stats["notes"], stats["rests"], stats["breaks"], stats["distinct_pitches"]), (5, 2, 1, 2))
        self.assertAlmostEqual(stats["repeated_4gram_share"], 1 - 4 / 5)   # 5 windows, 4 distinct
        self.assertEqual(stats["pitch_offsets"], {"+0": 3, "+2": 2})
        self.assertEqual(N.total_variation({"a": 2}, {"a": 5}), 0.0)
        self.assertEqual(N.total_variation({"a": 1}, {"b": 1}), 1.0)
        self.assertAlmostEqual(N.total_variation({"a": 1, "b": 1}, {"a": 1}), 0.5)


class PersistenceTests(unittest.TestCase):
    def test_save_load_round_trip_and_midi(self):
        model = N.fit(TRAIN, 3, ID, "Rast")
        with tempfile.TemporaryDirectory() as directory:
            loaded = N.load(N.save(model, Path(directory) / "m.json.gz"))
            for history in ([], [A, B], [C, REST]):
                self.assertTrue(np.allclose(model.distribution(history), loaded.distribution(history)))
            self.assertEqual(loaded.training_ids, model.training_ids)
            edges = P.fit_duration_edges([0.05, 0.1, 0.2, 0.4])
            path = N.render_midi([TOKENS[i] for i in (A, REST, B, BREAK, C)], "Rast", edges,
                                 Path(directory) / "s.mid", cut=2)
            notes = [m.note for m in mido.MidiFile(path) if m.type == "note_on" and m.velocity]
            self.assertEqual(notes, [60, 62, 64])


if __name__ == "__main__":
    unittest.main()
