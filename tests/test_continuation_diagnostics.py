"""Distinguish MIDI faults, sampler tails and unchanged symbolic repetitions."""

from pathlib import Path
import tempfile
import unittest

import mido
import numpy as np

from src import continuation_diagnostics as G, playback as R, ngram as N
from src import taqasim_preprocessing as P
from src.duration_decoder import DurationDecoder
from src.lstm_model import generate
from test_lstm import model, VOCAB, A, B


class MidiAuditTests(unittest.TestCase):
    def test_actual_midi_faults_are_detected(self):
        midi = mido.MidiFile()
        track = mido.MidiTrack()
        midi.tracks.append(track)
        track.extend([mido.Message('note_on', note=60, velocity=80, time=0),
                      mido.Message('note_on', note=60, velocity=80, time=5),
                      mido.Message('note_off', note=60, time=5),
                      mido.Message('note_off', note=60, time=0),
                      mido.Message('note_on', note=64, velocity=80, time=0),
                      mido.Message('note_off', note=64, time=0),
                      mido.Message('note_off', note=67, time=0),
                      mido.Message('note_on', note=72, velocity=80, time=0)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'faults.mid'
            midi.save(path)
            audit = G.midi_audit(path)
        self.assertEqual(audit['repeated_note_on_while_active'], 1)
        self.assertEqual(audit['zero_or_negative_length_notes'], 1)
        self.assertEqual(audit['unmatched_note_offs'], 1)
        self.assertEqual(audit['dangling_note_ons'], 1)
        self.assertGreater(audit['overlapping_note_intervals'], 0)

    def test_sample_release_overlap_does_not_imply_midi_overlap(self):
        timeline = R.Timeline(({'onset': 0., 'offset': .1, 'pitch': 60, 'velocity': 80},
                               {'onset': .1, 'offset': .2, 'pitch': 62, 'velocity': 80}), .2)
        self.assertEqual(G.release_overlap(timeline, 0)['potential_peak_voices'], 1)
        self.assertEqual(G.release_overlap(timeline, .03)['potential_peak_voices'], 2)
        with tempfile.TemporaryDirectory() as directory:
            path = R.render_timeline_midi(timeline, Path(directory) / 'valid.mid')
            self.assertEqual(G.midi_audit(path)['overlapping_note_intervals'], 0)


class ControlledSamplingTests(unittest.TestCase):
    def test_unmodified_path_reproduces_original_generator(self):
        m = model()
        expected = generate(m, [A, B], 1, 32, VOCAB, N.task_rng(42, 'test'))['ids']
        actual = G.controlled_generate(m, [A, B], 1, 32, VOCAB, N.task_rng(42, 'test'))
        self.assertEqual(actual, expected)

    def test_nucleus_and_register_guard_are_reproducible_and_valid(self):
        m = model()
        prompt = [A, A]
        before = prompt.copy()
        options = {'top_p': .9, 'register_margin': 0, 'repetition_penalty': 1.15}
        a = G.controlled_generate(m, prompt, 1, 32, VOCAB, N.task_rng(42, 'test'), **options)
        b = G.controlled_generate(m, prompt, 1, 32, VOCAB, N.task_rng(42, 'test'), **options)
        self.assertEqual(a, b)
        self.assertEqual(prompt, before)
        allowed, silence, eos = N.generation_masks(VOCAB)
        self.assertTrue(all(allowed[i] and not eos[i] for i in a))
        id_to_token = {i: t for t, i in VOCAB.items()}
        self.assertTrue(all(p == 0 for p in G.pitches([id_to_token[i] for i in a])))
        self.assertFalse(any(silence[x] and silence[y] for x, y in zip(prompt[-1:] + a, a)))
        with self.assertRaises(ValueError):
            G.controlled_generate(m, prompt, 1, 2, VOCAB, N.task_rng(0, 'test'), top_p=0)

    def test_repetition_is_in_tokens_and_not_changed_by_duration_decoding(self):
        tokens = ['N:+0:d3', 'N:+2:d4'] * 5
        edges = [.02, .03, .05, .08, .12, .2, .35, .6, 1.]
        decoder = DurationDecoder('median', edges, {'Rast': {'d3': .1, 'd4': .2}}, {}, [], 'synthetic')
        original = G.musical_statistics(['N:+0:d3'], tokens, 'Rast', edges, None)
        calibrated = G.musical_statistics(['N:+0:d3'], tokens, 'Rast', edges, decoder)
        self.assertEqual(G.longest_immediate_loop([0, 2] * 5), 5)
        self.assertEqual(G.longest_immediate_loop([]), 0)
        self.assertEqual(original['repeated_4gram_share'], calibrated['repeated_4gram_share'])
        self.assertEqual(original['longest_pitch_loop'], calibrated['longest_pitch_loop'])
        self.assertNotEqual(original['duration_s'], calibrated['duration_s'])


if __name__ == '__main__':
    unittest.main()
