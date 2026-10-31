"""Run with python -m unittest discover -s tests -v. Synthetic MIDI only; no dataset needed."""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import mido

from src.taqasim import (extract_notes, interval_fingerprint, inventory, jaccard,
                         monophonic_reduction_effect, near_duplicate_pairs, ngram_set,
                         note_signature, parse_path, polyphony, read_midi, structure)


def make_midi(events, tempo=500000, ticks_per_beat=480, bend_range=None):
    """events: (delta_ticks, message) pairs on one track."""
    midi = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    if bend_range is not None:
        track += [mido.Message("control_change", control=101, value=0),
                  mido.Message("control_change", control=100, value=0),
                  mido.Message("control_change", control=6, value=bend_range)]
    for delta, message in events:
        track.append(message.copy(time=delta))
    midi.tracks.append(track)
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def on(note, velocity=80):
    return mido.Message("note_on", note=note, velocity=velocity)


def off(note):
    return mido.Message("note_off", note=note, velocity=0)


class NoteExtractionTests(unittest.TestCase):
    def test_seconds_follow_tempo(self):
        # 480 ticks = one beat; 120 BPM -> 0.5 s, 60 BPM -> 1.0 s
        for tempo, expected in ((500000, 0.5), (1000000, 1.0)):
            notes = extract_notes(read_midi(make_midi([(0, on(60)), (480, off(60))], tempo=tempo)))
            self.assertEqual(len(notes), 1)
            self.assertAlmostEqual(notes[0]["offset"] - notes[0]["onset"], expected)

    def test_velocity_zero_is_note_off_and_repeats_do_not_stack(self):
        events = [(0, on(60)), (240, on(60, velocity=0)), (0, on(62)), (240, on(62)), (240, off(62))]
        notes = extract_notes(read_midi(make_midi(events)))
        self.assertEqual([n["pitch"] for n in notes], [60, 62, 62])
        self.assertAlmostEqual(notes[1]["offset"], notes[2]["onset"])
        self.assertFalse(any(n.get("unterminated") for n in notes))

    def test_bend_at_onset_recorded(self):
        events = [(0, mido.Message("pitchwheel", pitch=341)), (0, on(64)), (480, off(64)),
                  (0, mido.Message("pitchwheel", pitch=0)), (0, on(65)), (480, off(65))]
        midi = read_midi(make_midi(events, bend_range=12))
        notes = extract_notes(midi)
        self.assertEqual([n["onset_bend"] for n in notes], [341, 0])
        info = structure(midi)
        self.assertEqual((info["pitchwheel_messages"], info["nonzero_pitchwheel_messages"]), (2, 1))
        self.assertEqual(info["rpn_data_entry_values"], [12])


class PolyphonyTests(unittest.TestCase):
    def notes(self, spans):
        return [{"onset": a, "offset": b, "pitch": 60 + i} for i, (a, b) in enumerate(spans)]

    def test_monophonic_legato_and_chords(self):
        mono = self.notes([(0, 1), (1, 2)])          # touching, not overlapping
        self.assertEqual(polyphony(mono)["max_simultaneous"], 1)
        legato = self.notes([(0, 1.03), (1, 2)])     # 30 ms overlap
        self.assertEqual(polyphony(legato)["max_simultaneous"], 2)
        self.assertEqual(polyphony(legato, tolerance=0.05)["max_simultaneous"], 1)
        chord = self.notes([(0, 1), (0, 1), (0, 1)])
        self.assertEqual(polyphony(chord)["max_simultaneous"], 3)
        effect = monophonic_reduction_effect(self.notes([(0, 1), (0.005, 1), (0.5, 2)]))
        self.assertEqual((effect["would_drop_in_clusters"], effect["would_truncate"]), (1, 1))


class DuplicateTests(unittest.TestCase):
    def test_transposed_copy_is_detected(self):
        melody = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 62, 60]
        a = [{"onset": i * 0.1, "pitch": p} for i, p in enumerate(melody)]
        b = [{"onset": i * 0.1, "pitch": p + 5} for i, p in enumerate(melody)]
        self.assertEqual(interval_fingerprint(a), interval_fingerprint(b))
        self.assertNotEqual(note_signature(a), note_signature(b))
        self.assertEqual(jaccard(ngram_set(interval_fingerprint(a), 4), ngram_set(interval_fingerprint(b), 4)), 1.0)
        c = [{"onset": i * 0.1, "pitch": 60 + (i * 7) % 12} for i in range(13)]
        pairs = near_duplicate_pairs({"a": a, "b": b, "c": c}, n=4)
        self.assertEqual([(x, y) for x, y, _ in pairs], [("a", "b")])


class InventoryTests(unittest.TestCase):
    def test_labels_and_bad_files_are_reported_not_fatal(self):
        root = "All taqasim MIDI files/Taqasim Rami MIDI/Raaast/ny/"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "t.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr(root + "a.mid", make_midi([(0, on(60)), (480, off(60))]))
                archive.writestr(root + "History/b (Autosaved).mid", b"not midi")
            rows = {r["file_name"]: r for r in inventory(path)}
        self.assertIsNone(rows["a.mid"]["parse_error"])
        self.assertIn("OSError", rows["b (Autosaved).mid"]["parse_error"])
        rows = [rows["a.mid"], rows["b (Autosaved).mid"]]
        self.assertEqual((rows[0]["maqam"], rows[0]["instrument"], rows[0]["performer_set"]),
                         ("Rast", "nay", "Rami"))
        self.assertEqual(rows[1]["subfolder"], "History")
        with self.assertRaises(KeyError):
            parse_path("All taqasim MIDI files/Taqasim Rami MIDI/Unknown/oud/x.mid")


if __name__ == "__main__":
    unittest.main()
