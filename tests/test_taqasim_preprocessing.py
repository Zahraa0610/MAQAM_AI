"""Run with python -m unittest discover -s tests -v. Synthetic notes and MIDI only; no dataset needed."""

import io
import json
import math
import random
import tempfile
import unittest
import zipfile
from pathlib import Path

import mido
import numpy as np

from src import taqasim_preprocessing as P


def note(onset, offset, pitch=60, velocity=80):
    return {"onset": onset, "offset": offset, "pitch": pitch, "velocity": velocity, "channel": 0, "onset_bend": 0}


def midi_bytes(pitches, step=240):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    for pitch in pitches:
        track.append(mido.Message("note_on", note=pitch, velocity=80, time=0))
        track.append(mido.Message("note_off", note=pitch, velocity=0, time=step))
    midi.tracks.append(track)
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


class MonophonicReductionTests(unittest.TestCase):
    def test_longest_note_wins_and_onsets_are_unchanged(self):
        notes = [note(0.000, 0.05, 62, 100), note(0.004, 0.40, 60, 60), note(0.30, 0.60, 64)]
        kept, audit = P.reduce_monophonic(notes)
        self.assertEqual([n["pitch"] for n in kept], [60, 64])
        self.assertEqual(kept[0]["onset"], 0.004)                      # winner keeps its own onset
        self.assertAlmostEqual(kept[0]["offset"], 0.30)                # legato overlap cut
        self.assertEqual(kept[0]["offset_original"], 0.40)
        self.assertEqual(audit[0], {"status": "dropped_cluster", "kept_as": 1, "truncated_by_s": 0.0})
        self.assertAlmostEqual(audit[1]["truncated_by_s"], 0.10)

    def test_ties_and_rules_are_deterministic(self):
        tie = [note(0.0, 0.2, 60, 80), note(0.002, 0.202, 67, 80)]
        self.assertEqual(P.reduce_monophonic(tie)[0][0]["pitch"], 67)  # equal length/velocity: higher pitch
        loud = [note(0.0, 0.5, 60, 50), note(0.001, 0.2, 59, 110), note(0.002, 0.1, 72, 70)]
        winners = {rule: P.reduce_monophonic(loud, rule=rule)[0][0]["pitch"] for rule in P.CLUSTER_RULES}
        self.assertEqual(winners, {"longest": 60, "loudest": 59, "highest": 72})
        shuffled = loud[::-1]
        self.assertEqual(P.reduce_monophonic(shuffled)[0][0]["pitch"], 60)

    def test_clusters_are_anchored_not_chained(self):
        notes = [note(0.0, 0.1, 60), note(0.008, 0.1, 62), note(0.016, 0.3, 64)]
        kept, audit = P.reduce_monophonic(notes)
        self.assertEqual(len(kept), 2)                                 # 0.016 is > 10 ms after 0.0
        self.assertEqual(sum(a["status"] == "dropped_cluster" for a in audit), 1)

    def test_zero_length_notes_dropped_and_durations_stay_positive(self):
        rng = random.Random(0)
        for _ in range(200):
            notes, now = [], 0.0
            for _ in range(rng.randint(1, 40)):
                now += rng.choice([0.0, 0.001, 0.005, 0.01, 0.0101, 0.05, 0.3])
                notes.append(note(now, now + rng.choice([0.0, 0.002, 0.08, 0.5, 2.0]), rng.randint(50, 80)))
            kept, audit = P.reduce_monophonic(notes)
            self.assertTrue(all(n["offset"] > n["onset"] for n in kept))
            self.assertTrue(all(b["onset"] > a["onset"] for a, b in zip(kept, kept[1:])))
            self.assertEqual(sum(a["status"] == "kept" for a in audit), len(kept))
            for i, a in enumerate(audit):
                if notes[i]["offset"] <= notes[i]["onset"]:
                    self.assertEqual(a["status"], "dropped_zero_length")


class EventTests(unittest.TestCase):
    def kept(self, spans):
        return P.reduce_monophonic([note(a, b, 60 + i) for i, (a, b) in enumerate(spans)])[0]

    def test_rest_and_break_thresholds(self):
        # gaps after each note: 0.19 (absorbed), 0.30 (r1), 0.60 (r2), 1.20 (break)
        spans = [(0.0, 0.1), (0.29, 0.4), (0.7, 0.8), (1.4, 1.5), (2.7, 2.8)]
        events = P.encode_events(self.kept(spans), "Rast")
        self.assertEqual([e["kind"] for e in events], ["note", "note", "rest", "note", "rest", "note", "break", "note"])
        self.assertEqual(events[0]["duration_basis"], "ioi")
        self.assertAlmostEqual(events[0]["duration_s"], 0.29)
        self.assertEqual(events[1]["duration_basis"], "sounding")
        self.assertEqual([P.rest_bin(events[i]["duration_s"]) for i in (2, 4)], [1, 2])
        self.assertEqual(events[0]["pitch_offset"], 0)
        self.assertEqual(P.encode_events(self.kept([(0, 1)]), "Bayati")[0]["pitch_offset"], -2)
        self.assertEqual(P.segments(events), [[0, 6], [7, 8]])

    def test_event_durations_sum_to_original_timeline(self):
        spans = [(0.0, 0.25), (0.2, 0.3), (0.8, 0.9), (3.0, 3.4)]
        kept = self.kept(spans)
        events = P.encode_events(kept, "Rast")
        self.assertAlmostEqual(sum(e["duration_s"] for e in events[:-1]), kept[-1]["onset"])


class DurationBinTests(unittest.TestCase):
    edges = P.fit_duration_edges(np.geomspace(0.02, 2.0, 1001))

    def test_edges_are_log_spaced_and_bins_clip(self):
        ratios = np.diff(np.log(self.edges))
        self.assertTrue(np.allclose(ratios, ratios[0]))
        self.assertEqual(len(self.edges), P.NOTE_BINS + 1)
        self.assertEqual(P.duration_bin(1e-4, self.edges), 1)
        self.assertEqual(P.duration_bin(100.0, self.edges), P.NOTE_BINS)
        self.assertEqual(P.duration_bin(self.edges[3], self.edges), 4)  # edge belongs to the upper bin

    def test_decoding_is_within_declared_precision(self):
        factor = P.precision_factor(self.edges)
        for value in np.geomspace(self.edges[0], self.edges[-1] * 0.9999, 500):
            token = f"N:+0:d{P.duration_bin(value, self.edges)}"
            ratio = P.decode_duration(token, self.edges) / value
            self.assertLessEqual(max(ratio, 1 / ratio), factor + 1e-9)

    def test_timing_reconstruction_within_bin_precision(self):
        rng = random.Random(1)
        kept, now = [], 0.0
        for i in range(60):
            length = rng.uniform(self.edges[0], self.edges[-1] * 0.9)   # stays in range after a 0.1 s gap
            gap = rng.choice([0.0, 0.0, 0.1, 0.3, 0.7])
            kept.append({**note(now, now + length, 60 + i % 5), "offset_original": now + length,
                         "source_note_index": i})
            now += length + gap
        events = P.encode_events(kept, "Rast")
        tokens = [P.event_token(e, self.edges, {0, 1, 2, 3, 4}) for e in events]
        onsets = P.decode_onsets(tokens, self.edges, start=events[0]["onset_s"])
        factor = max(P.precision_factor(self.edges), math.sqrt(P.REST_EDGES[1] / P.REST_EDGES[0]),
                     math.sqrt(P.REST_EDGES[2] / P.REST_EDGES[1]))
        elapsed_true = elapsed_decoded = 0.0
        for event, token, onset in zip(events, tokens, onsets):
            self.assertAlmostEqual(onset - events[0]["onset_s"], elapsed_decoded)
            decoded = P.decode_duration(token, self.edges)
            self.assertLessEqual(max(decoded / event["duration_s"], event["duration_s"] / decoded), factor + 1e-9)
            elapsed_true += event["duration_s"]
            elapsed_decoded += decoded
        # cumulative error is bounded by the same factor (sum of positive terms)
        self.assertLessEqual(max(elapsed_decoded / elapsed_true, elapsed_true / elapsed_decoded), factor)


class VocabularyTests(unittest.TestCase):
    def test_cartesian_vocabulary_and_unknown_pitch(self):
        vocab = P.build_vocabulary({0, 2})
        self.assertEqual(vocab["<PAD>"], 0)
        self.assertEqual(len(vocab), len(P.SPECIAL_TOKENS) + 3 * P.NOTE_BINS)
        edges = P.fit_duration_edges([0.05, 0.1, 0.2, 0.4])
        event = {"kind": "note", "pitch_offset": 7, "duration_s": 0.1}
        self.assertTrue(P.event_token(event, edges, {0, 2}).startswith("N:UNK:d"))
        self.assertIn(P.event_token({**event, "pitch_offset": 2}, edges, {0, 2}), vocab)
        self.assertEqual(P.event_token({"kind": "break", "duration_s": 3.0}, edges, set()), P.BREAK)


class TonicTests(unittest.TestCase):
    def test_transposition_recovered_and_evidence_graded(self):
        template = P.pitch_class_histogram([0] * 9 + [2] * 7 + [4] * 6 + [5] * 8 + [7] * 8 + [9] * 5 + [11] * 3)
        for shift in (0, 3, 10):
            self.assertEqual(P.best_transposition(np.roll(template, shift), template)[0], shift)
        self.assertEqual(P.tonic_evidence(True, 0), "final_and_profile")
        self.assertEqual(P.tonic_evidence(True, 7), "final_with_fourth_fifth_ambiguity")
        self.assertEqual(P.tonic_evidence(False, 0), "profile_only")
        self.assertEqual(P.tonic_evidence(False, 10), "conflict")


class RelatednessAndSplitTests(unittest.TestCase):
    def test_shared_complex_run_flagged_but_trills_are_not(self):
        rng = random.Random(3)
        passage = list(np.cumsum([0] + [rng.choice([-3, -2, -1, 1, 2, 4]) for _ in range(40)]) + 60)
        trill = [60, 62] * 30
        sequences = {"a": [50] * 3 + passage, "b": [p + 5 for p in passage] + [40],
                     "c": trill, "d": trill[1:], "e": [70, 71, 73, 70] * 15}
        pairs = P.related_pairs(sequences)
        self.assertIn(("a", "b"), pairs)                               # transposed copy
        self.assertNotIn(("c", "d"), pairs)                            # identical trills ignored
        groups = P.group_related(list(sequences), list(pairs) + [("b", "e")])
        self.assertEqual({groups[k] for k in "abe"}, {"a"})

    def performances(self):
        rows = []
        for maqam in ("Rast", "Bayati"):
            for group in ("Rami", "Johnny"):
                for instrument in ("oud", "nay"):
                    for i in range(4):
                        rows.append({"performance_id": f"{maqam}-{group}-{instrument}-{i}", "maqam": maqam,
                                     "dataset_group": group, "instrument": instrument})
        return rows

    def test_one_test_and_validation_per_cell_and_groups_stay_in_train(self):
        performances = self.performances()
        ids = [p["performance_id"] for p in performances]
        groups = P.group_related(ids, [("Rast-Rami-oud-0", "Rast-Rami-oud-1")])
        assignment = P.assign_splits(performances, groups)
        self.assertEqual(assignment, P.assign_splits(performances[::-1], groups))
        self.assertEqual(sum(v == "test" for v in assignment.values()), 8)
        self.assertEqual(sum(v == "validation" for v in assignment.values()), 8)
        self.assertEqual((assignment["Rast-Rami-oud-0"], assignment["Rast-Rami-oud-1"]), ("train", "train"))
        cells = {}
        for p in performances:
            cells.setdefault((P.cell_key(p), assignment[p["performance_id"]]), []).append(p)
        self.assertTrue(all(len(cells[(P.cell_key(p), "test")]) == 1 for p in performances))
        with self.assertRaises(ValueError):
            P.assign_splits(performances, P.group_related(ids, [("Rast-Rami-oud-0", "Rast-Rami-oud-1"),
                                                               ("Rast-Rami-oud-2", "Rast-Rami-oud-3"),
                                                               ("Rast-Rami-oud-1", "Rast-Rami-oud-2")]))


class TaskAndExampleTests(unittest.TestCase):
    def performance(self, pid="taqasim:0001", length=300, split="test"):
        rng = random.Random(pid)
        kinds = ["break" if i % 37 == 36 else "note" for i in range(length)]
        tokens = [P.BREAK if k == "break" else f"N:+{rng.randint(0, 4)}:d{rng.randint(1, 8)}" for k in kinds]
        return {"performance_id": pid, "split": split, "maqam": "Rast", "dataset_group": "Rami",
                "instrument": "oud", "tokens": tokens,
                "events": [{"kind": k, "onset_s": i * 0.1} for i, k in enumerate(kinds)]}

    def test_tasks_bounded_non_overlapping_deterministic(self):
        p = self.performance()
        tasks = P.continuation_tasks(p)
        self.assertEqual(tasks, P.continuation_tasks(self.performance()))
        self.assertEqual(len(tasks), P.MAX_TASKS_PER_PERFORMANCE)
        self.assertEqual({t["task_type"] for t in tasks}, {"phrase_start", "mid_phrase"})
        spans = sorted((t["cut"], t["end_32"]) for t in tasks)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(spans, spans[1:])))
        for t in tasks:
            self.assertGreaterEqual(t["prompt_start"], 0)
            self.assertLessEqual(t["end_32"], len(p["tokens"]))
            self.assertEqual(t["cut"] - t["prompt_start"], P.PROMPT_EVENTS)
            before = p["events"][t["cut"] - 1]["kind"]
            self.assertEqual(before, "break" if t["task_type"] == "phrase_start" else "note")
            self.assertEqual(p["events"][t["cut"]]["kind"], "note")
        self.assertEqual(P.continuation_tasks(self.performance(length=60)), [])  # too short for 32 + 32
        tasks += P.continuation_tasks(self.performance("taqasim:0002"))
        chosen = P.listening_subset(tasks)
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen, P.listening_subset(list(reversed(tasks))))

    def test_examples_never_cross_performances(self):
        vocab = {t: i for i, t in enumerate(P.SPECIAL_TOKENS + [f"N:+{o}:d{b}" for o in range(5) for b in range(1, 9)])}
        performances = [self.performance("taqasim:0001", 100), self.performance("taqasim:0002", 7)]
        for p in performances:
            p["token_ids"] = [vocab[t] for t in p["tokens"]]
        examples = list(P.iter_examples(performances, vocab))
        self.assertEqual(len(examples), 101 + 8)
        lookup = {p["performance_id"]: p for p in performances}
        for e in examples:
            context, target = P.materialize(e, lookup[e["performance_id"]], vocab)
            self.assertTrue(1 <= len(context) <= P.MAX_CONTEXT)
            self.assertEqual(context[0] == vocab[P.BOS], e["context_start"] == 0)
            self.assertEqual(target, e["target_id"])
        self.assertEqual(examples[-1]["target_id"], vocab[P.EOS])


class ScreeningAndFreezeTests(unittest.TestCase):
    def test_screen_statuses(self):
        root = "All taqasim MIDI files/Taqasim Rami MIDI/"
        dense = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        for i in range(60):
            track.append(mido.Message("note_on", note=60 + i % 12, velocity=80, time=0))
            track.append(mido.Message("note_off", note=60 + i % 12, velocity=0, time=10))
        dense.tracks.append(track)
        buffer = io.BytesIO()
        dense.save(file=buffer)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(root + "Raaast/oud/a.mid", midi_bytes([60, 62, 64]))
                archive.writestr(root + "Raaast/oud/b.mid", midi_bytes([60, 62, 64]))    # byte copy
                archive.writestr(root + "Raaast/oud/c.mid", midi_bytes([]))              # empty
                archive.writestr(root + "Raaast/oud/d.mid", buffer.getvalue())           # 60 notes in 0.6 s
                archive.writestr(root + "Raaast/oud/e (Autosaved).mid", b"not midi")
                archive.writestr(root + "HIJAAZ/oud/f.mid", midi_bytes([62, 63, 66]))
            rows, notes = P.load_corpus(path)
        status = {r["file_name"]: (r["status"], r["duplicate_of"]) for r in P.screen(rows, notes)}
        self.assertEqual(status["a.mid"], ("retained", None))
        self.assertEqual(status["b.mid"][0], "excluded_duplicate")
        self.assertEqual(status["c.mid"][0], "excluded_empty")
        self.assertEqual(status["d.mid"][0], "excluded_anomalous")
        self.assertEqual(status["e (Autosaved).mid"][0], "excluded_unparseable")
        self.assertEqual(status["f.mid"][0], "outside_scope")
        self.assertTrue(all("performer_set" not in r for r in P.screen(rows, notes)))

    def test_raw_archive_is_read_in_place_and_never_changed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("All taqasim MIDI files/Taqasim Rami MIDI/Raaast/oud/a.mid", midi_bytes([60, 62, 64]))
            before = path.read_bytes()
            P.screen(*P.load_corpus(path))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(sorted(p.name for p in Path(directory).iterdir()), ["t.zip"])  # nothing extracted

    def test_unpinned_or_missing_archive_is_rejected_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(FileNotFoundError):
                P.prepare(root)
            path = root / P.ZIP_PATH
            path.parent.mkdir(parents=True)
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("All taqasim MIDI files/Taqasim Rami MIDI/Raaast/oud/a.mid", midi_bytes([60]))
            before = path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "Archive hash changed"):
                P.prepare(root)
            self.assertEqual(path.read_bytes(), before)
            self.assertFalse((root / P.OUTPUT_DIR).exists())

    def state(self):
        p = {"performance_id": "taqasim:0001", "archive_path": "x.mid", "sha256": "ab", "note_signature": "cd",
             "maqam": "Rast", "dataset_group": "Rami", "instrument": "oud", "split": "test"}
        return {"seed": 42, "archive_sha256": "ef", "performances": [p], "tasks": [{"task_id": "t"}]}

    def test_freeze_fails_closed_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(RuntimeError, "init-freeze"):
                P.verify_frozen(root, self.state())
            (root / P.CONFIG_DIR).mkdir(parents=True)
            for name, manifest in zip((P.SPLIT_FREEZE, P.TASK_FREEZE), P.freeze_manifests(self.state())):
                (root / P.CONFIG_DIR / name).write_text(json.dumps(manifest), encoding="utf-8")
            P.verify_frozen(root, self.state())
            changed = self.state()
            changed["performances"][0]["split"] = "validation"
            with self.assertRaisesRegex(RuntimeError, "never"):
                P.verify_frozen(root, changed)
            changed = self.state()
            changed["tasks"][0]["task_id"] = "u"
            with self.assertRaises(RuntimeError):
                P.verify_frozen(root, changed)
            with self.assertRaisesRegex(RuntimeError, "Refusing"):
                P.init_freeze(root)


if __name__ == "__main__":
    unittest.main()
