"""Timing, pitch, sample playback and legacy MIDI regression safeguards."""

import copy
import hashlib
from pathlib import Path
import tempfile
import unittest
import wave

import mido
import numpy as np

from src import ngram as N
from src import playback as R
from src import playback_diagnostics as D
from src import taqasim_preprocessing as P

EDGES = [.02, .03, .05, .08, .12, .2, .35, .6, 1.]
TOKENS = ['N:+0:d3', 'R:r1', 'N:+2:d4', P.BREAK]


def synthetic_bank(directory):
    root = Path(directory)
    rate = 44100
    signal = (np.sin(2 * np.pi * 440 * np.arange(rate * 2) / rate) * 16000).astype('<i2')
    with wave.open(str(root / 'tone.wav'), 'wb') as f:
        f.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        f.writeframes(signal.tobytes())
    sfz = root / 'test.sfz'
    sfz.write_text('<global> ampeg_release=1.5\n<group> loop_mode=no_loop\n'
                   '<region> lokey=0 hikey=127 pitch_keycenter=69 sample=tone.wav\n')
    return R.SampleBank(sfz)


class MidiTimingTests(unittest.TestCase):
    def test_seconds_to_ticks_uses_midi_tempo(self):
        self.assertEqual(R.seconds_to_ticks(.5), 480)
        self.assertEqual(R.seconds_to_ticks(1), 960)
        self.assertEqual(R.seconds_to_ticks(1, tempo=1000000), 480)
        with self.assertRaises(ValueError):
            R.seconds_to_ticks(-1)

    def test_default_ngram_renderer_retains_original_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = N.render_midi(TOKENS, 'Rast', EDGES, Path(directory) / 'legacy.mid', cut=2)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                             '281ec6e806ea7f8bbe616ca328bc77c91f4ef26d5b585c9c4b90697a58ceb316')
            self.assertFalse(any(m.type == 'program_change' for m in mido.MidiFile(path)))

    def test_explicit_speed_and_program_and_trailing_silence(self):
        base = R.token_timeline(TOKENS, 'Rast', EDGES)
        with tempfile.TemporaryDirectory() as directory:
            for speed in (1, .85, .75):
                path = N.render_midi(TOKENS, 'Rast', EDGES, Path(directory) / f'{speed}.mid',
                                     speed=speed, program=24, legacy=False)
                midi = mido.MidiFile(path)
                self.assertAlmostEqual(midi.length, base.duration_s / speed, delta=1 / 960)
                messages = list(midi)
                self.assertEqual([m.program for m in messages if m.type == 'program_change'], [24])
                self.assertEqual([m.note for m in messages if m.type == 'note_on'], [60, 62])
                self.assertEqual([m.velocity for m in messages if m.type == 'note_on'], [80, 80])

    def test_all_musical_silences_scale_proportionally(self):
        timeline = R.token_timeline(TOKENS, 'Rast', EDGES)
        original = copy.deepcopy(timeline)
        for speed in (.85, .75):
            slowed = R.scale_timeline(timeline, speed)
            self.assertAlmostEqual(slowed.duration_s, timeline.duration_s / speed)
            for a, b in zip(timeline.notes, slowed.notes):
                self.assertEqual(a['pitch'], b['pitch'])
                self.assertAlmostEqual(b['onset'], a['onset'] / speed)
                self.assertAlmostEqual(b['offset'], a['offset'] / speed)
            for a, b in zip(timeline.silences, slowed.silences):
                self.assertAlmostEqual(b['duration_s'], a['duration_s'] / speed)
        self.assertEqual(timeline, original)
        self.assertEqual([s['kind'] for s in timeline.silences], ['rest', 'break'])
        self.assertEqual(timeline.silences[-1]['duration_s'], 1.5)

    def test_presentation_pause_and_marker_are_not_musical_events(self):
        prompt = R.token_timeline(['N:+0:d3'], 'Rast', EDGES)
        continuation = R.token_timeline(['N:+2:d4'], 'Rast', EDGES)
        combined = R.join_timelines(prompt, continuation, pause_s=1)
        self.assertAlmostEqual(combined.notes[-1]['onset'], prompt.duration_s + 1)
        with tempfile.TemporaryDirectory() as directory:
            path = R.render_timeline_midi(combined, Path(directory) / 'marked.mid', program=24,
                                          marker_s=prompt.duration_s + 1)
            now, marker = 0, None
            for message in mido.MidiFile(path):
                now += message.time
                if message.type == 'marker':
                    marker = now
            self.assertAlmostEqual(marker, prompt.duration_s + 1, delta=1 / 960)

    def test_source_excerpt_preserves_dynamics_and_overlaps(self):
        notes = [{'onset': 1.0, 'offset': 1.5, 'pitch': 60, 'velocity': 30},
                 {'onset': 1.2, 'offset': 1.8, 'pitch': 64, 'velocity': 110}]
        before = copy.deepcopy(notes)
        excerpt = R.source_timeline(notes, 1, 2)
        self.assertEqual(excerpt.notes[0]['velocity'], 30)
        self.assertAlmostEqual(excerpt.notes[1]['onset'], .2)
        self.assertAlmostEqual(excerpt.notes[0]['offset'], .5)
        self.assertLess(excerpt.notes[1]['onset'], excerpt.notes[0]['offset'])
        self.assertEqual(notes, before)

    def test_export_rounding_does_not_drop_first_source_note(self):
        notes = [{'onset': .9999999, 'offset': 1.2, 'pitch': 60, 'velocity': 80},
                 {'onset': 1.9999999, 'offset': 2.2, 'pitch': 62, 'velocity': 80}]
        excerpt = R.source_timeline(notes, 1, 2)
        self.assertEqual(len(excerpt.notes), 1)
        self.assertEqual(excerpt.notes[0]['onset'], 0)

    def test_invalid_arguments_and_unrenderable_events(self):
        for speed in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                R.scale_timeline(R.Timeline((), 1), speed)
        for token in [P.PAD, P.BOS, P.EOS, 'N:UNK:d1']:
            with self.assertRaises(ValueError):
                R.token_timeline([token], 'Rast', EDGES)
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            R.render_timeline_midi(R.Timeline((), 1), Path(directory) / 'bad.mid', program=128)

    def test_diagnostic_identifies_clipped_long_human_notes(self):
        # The MIDI renderer must not conceal the top-bin information loss.
        source = [{'onset': 0., 'offset': 2., 'pitch': 60, 'velocity': 70},
                  {'onset': 2.4, 'offset': 2.5, 'pitch': 62, 'velocity': 90}]
        tokens = ['N:+0:d8', 'R:r1', 'N:+2:d4']
        performance = {'tokens': tokens, 'events': {
            'kind': ['note', 'rest', 'note'], 'onset_s': [0., 2., 2.4],
            'duration_s': [2., .4, .1], 'source_note_index': [0, None, 1]}}
        decoded = R.token_timeline(tokens, 'Rast', EDGES)
        error = D.reconstruction_error(performance, {'cut': 0, 'end_32': 3}, source,
                                       decoded, 2.5, EDGES)
        self.assertEqual(len(error['clipped_long_notes']), 1)
        self.assertEqual(error['clipped_long_notes'][0]['source_s'], 2)
        self.assertAlmostEqual(sum(c['error_s'] for c in error['duration_components'].values()),
                               error['duration_error_s'])
        self.assertLess(error['duration_error_percent'], -40)


class OfflineAudioTests(unittest.TestCase):
    def test_slow_playback_keeps_frequency_and_source_files(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = synthetic_bank(directory)
            source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in Path(directory).iterdir()}
            timeline = R.Timeline(({'onset': 0., 'offset': .4, 'pitch': 69, 'velocity': 80},), .6)
            normal = bank.synthesize(timeline)
            slow = bank.synthesize(R.scale_timeline(timeline, .75))
            np.testing.assert_array_equal(normal[:8820], slow[:8820])
            for audio in (normal, slow):
                spectrum = np.abs(np.fft.rfft(audio[:8820]))
                frequency = np.fft.rfftfreq(8820, 1 / 44100)[np.argmax(spectrum)]
                self.assertAlmostEqual(frequency, 440, delta=5)
            self.assertEqual(len(slow), round((.6 / .75 + .1) * 44100))
            self.assertEqual(source_hashes, {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                            for p in Path(directory).iterdir()})

    def test_wav_pause_silence_loudness_and_determinism(self):
        with tempfile.TemporaryDirectory() as directory:
            bank = synthetic_bank(directory)
            timeline = R.Timeline(({'onset': 0., 'offset': .1, 'pitch': 69, 'velocity': 80},), .5)
            signal = bank.synthesize(timeline)
            self.assertTrue(np.all(signal[round(.15 * 44100):] == 0))
            a, b = Path(directory) / 'a.wav', Path(directory) / 'b.wav'
            stats = R.render_pair_wav(timeline, timeline, bank, a, speed=.75)
            R.render_pair_wav(timeline, timeline, bank, b, speed=.75)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            self.assertLessEqual(stats['peak_dbfs'], -1 + 1e-6)
            self.assertAlmostEqual(stats['active_rms_dbfs'], -20, places=6)
            audio, rate = R.read_pcm(a)
            pause_start = round((.5 / .75 + .1) * rate)
            self.assertTrue(np.all(audio[pause_start:pause_start + rate] == 0))

    def test_sampler_fails_on_unsupported_instrument_operations(self):
        with tempfile.TemporaryDirectory() as directory:
            sfz = Path(directory) / 'unsupported.sfz'
            sfz.write_text('<region> key=60 cutoff=2000 sample=x.wav')
            with self.assertRaisesRegex(ValueError, 'Unsupported'):
                R.SampleBank(sfz)

    def test_test_task_is_rejected_without_evaluation_or_mutation(self):
        root = Path(__file__).resolve().parents[1]
        before = D.protected_hashes(root)
        with self.assertRaisesRegex(ValueError, 'validation'):
            D.load_comparison_inputs(root, task_ids=['taqasim:test:invalid'])
        self.assertEqual(before, D.protected_hashes(root))


if __name__ == '__main__':
    unittest.main()
