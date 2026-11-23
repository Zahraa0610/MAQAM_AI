"""Bounded pace matching: factor rules, timing invariants and export consistency."""

import base64
import io
from pathlib import Path
import unittest

import mido

from src import playback as R
from src import rhythm as H
from src import taqasim_preprocessing as P

ROOT = Path(__file__).resolve().parents[1]
EDGES = [0.025, 0.039, 0.062, 0.098, 0.154, 0.242, 0.381, 0.599, 0.944]
TOKENS = ['N:+0:d3', 'N:+2:d4', 'R:r1', 'N:+3:d2', P.BREAK, 'N:+5:d5', 'N:+3:d3', 'N:+2:d4', 'N:+0:d6']
ARTIFACTS = all((ROOT / p).is_file() for p in ('models/lstm_v1/best.pt', 'data/processed/taqasim_v1/vocabulary.json',
                                               'models/playback_duration_v1/decoder_profile.json'))


def slow_midi(pitches, step):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    ticks = round(mido.second2tick(step, 480, 500000))
    for pitch in pitches:
        track.append(mido.Message('note_on', note=pitch, velocity=80, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=0, time=ticks))
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


class FactorTests(unittest.TestCase):
    def test_phrase_ioi_ignores_phrase_gaps_and_needs_three_intervals(self):
        self.assertAlmostEqual(H.phrase_ioi([0, .5, 1.0, 1.5, 5.0, 5.5]), 0.5)
        self.assertIsNone(H.phrase_ioi([0, .5, 1.0]))
        self.assertIsNone(H.phrase_ioi([0, 2, 4, 6]))  # every gap is a phrase break

    def test_factor_follows_the_ratio_within_bounds(self):
        self.assertAlmostEqual(H.match_factor(0.4, 0.2).factor, 2.0)
        self.assertFalse(H.match_factor(0.4, 0.2).clamped)
        far = H.match_factor(1.0, 0.1, max_factor=2.5)
        self.assertEqual(far.factor, 2.5)
        self.assertTrue(far.clamped)
        self.assertAlmostEqual(H.match_factor(0.05, 0.5, max_factor=2.5).factor, 0.4)
        self.assertAlmostEqual(H.match_factor(0.4, 0.1, strength=0.5).factor, 2.0)
        self.assertEqual(H.match_factor(0.4, 0.1, strength=0).factor, 1.0)

    def test_slow_legato_melodies_keep_their_pace_when_offsets_are_known(self):
        onsets = [i * 1.2 for i in range(10)]                         # 1.2 s legato notes, no silence
        self.assertIsNone(H.phrase_ioi(onsets))                       # validated research rule: all look like breaks
        self.assertAlmostEqual(H.phrase_ioi(onsets, offsets=[o + 1.2 for o in onsets]), 1.2)
        # ...but a real silence longer than the break threshold is still excluded.
        onsets2 = [0, 0.5, 1.0, 1.5, 4.0, 4.5]
        offsets2 = [0.5, 1.0, 1.5, 1.8, 4.5, 5.0]
        self.assertAlmostEqual(H.phrase_ioi(onsets2, offsets=offsets2), 0.5)

    def test_missing_pace_leaves_timing_unchanged(self):
        info = H.match_factor(None, 0.2)
        self.assertEqual((info.factor, info.applied), (1.0, False))

    def test_invalid_settings(self):
        for kwargs in ({'strength': -0.1}, {'strength': 1.5}, {'max_factor': 0.5}, {'max_factor': float('inf')}):
            with self.assertRaises(ValueError):
                H.match_factor(0.2, 0.2, **kwargs)
        with self.assertRaises(ValueError):
            H.scaled_timeline(TOKENS, 'Rast', EDGES, factor=0)


class TimelineTests(unittest.TestCase):
    def test_factor_one_reproduces_the_existing_decoder_exactly(self):
        self.assertEqual(H.scaled_timeline(TOKENS, 'Rast', EDGES), R.token_timeline(TOKENS, 'Rast', EDGES))

    def test_scaling_preserves_pitches_order_and_relative_durations_and_keeps_breaks(self):
        plain = H.scaled_timeline(TOKENS, 'Bayati', EDGES)
        slow = H.scaled_timeline(TOKENS, 'Bayati', EDGES, factor=2.0)
        self.assertEqual([n['pitch'] for n in plain.notes], [n['pitch'] for n in slow.notes])
        for a, b in zip(plain.notes, slow.notes):
            self.assertAlmostEqual((b['offset'] - b['onset']) / (a['offset'] - a['onset']), 2.0)
        breaks = [s for s in slow.silences if s['kind'] == 'break']
        self.assertEqual(breaks[0]['duration_s'], P.BREAK_PLAYBACK_S)
        rests = [(a, b) for a, b in zip(plain.silences, slow.silences) if a['kind'] == 'rest']
        self.assertAlmostEqual(rests[0][1]['duration_s'], 2 * rests[0][0]['duration_s'])

    def test_no_overlaps_or_nonpositive_notes_at_any_factor(self):
        for factor in (0.4, 1.0, 2.5):
            notes = H.scaled_timeline(TOKENS, 'Rast', EDGES, factor=factor).notes
            self.assertTrue(all(n['offset'] > n['onset'] for n in notes))
            self.assertTrue(all(b['onset'] >= a['offset'] - 1e-12 for a, b in zip(notes, notes[1:])))

    def test_match_moves_a_fast_continuation_toward_a_slow_prompt(self):
        prompt = [i * 0.5 for i in range(12)]  # 2 notes/s
        timeline, info = H.match(prompt, TOKENS, 'Rast', EDGES)
        self.assertTrue(info.applied and info.factor > 1)
        self.assertGreater(H.phrase_ioi([n['onset'] for n in timeline.notes]),
                           H.phrase_ioi([n['onset'] for n in H.scaled_timeline(TOKENS, 'Rast', EDGES).notes]))


@unittest.skipUnless(ARTIFACTS, 'model artifacts missing')
class InferenceExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src import generation as G
        from src import inference as I
        cls.service = I.ContinuationService(ROOT, [I.ModelSpec('lstm', 'LSTM', 'lstm', 'models/lstm_v1/best.pt')],
                                            'lstm', {'b': G.DecodingConfig(register_margin=12)}, 'b')
        cls.slow = slow_midi([62, 64, 65, 67, 65, 64, 62, 65, 67, 69, 67, 65, 64, 62, 62, 64, 65, 67, 70, 69], 0.5)

    def test_both_timings_share_tokens_and_pitches_and_export_consistently(self):
        result = self.service.continue_midi(self.slow, 'Bayati', length=24, candidates=2, seed=4)
        self.assertTrue(result['rhythm_match']['enabled'])
        for c in result['candidates']:
            self.assertEqual(c['timing'], 'matched')
            self.assertEqual(c['alternate']['timing'], 'original')
            self.assertEqual([n['pitch'] for n in c['notes']], [n['pitch'] for n in c['alternate']['notes']])
            for timing in (c, c['alternate']):
                midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(timing['midi_base64'])))
                ons = [m.note for m in midi if m.type == 'note_on' and m.velocity]
                self.assertEqual(ons, [n['pitch'] for n in timing['notes']])
                self.assertAlmostEqual(sum(m.time for m in midi), timing['duration_s'], places=2)
                notes = timing['notes']
                self.assertTrue(all(n['offset'] > n['onset'] for n in notes))
                self.assertTrue(all(b['onset'] >= a['offset'] - 1e-9 for a, b in zip(notes, notes[1:])))
            self.assertAlmostEqual(c['duration_s'] / c['alternate']['duration_s'] > 1, True)

    def test_slow_prompt_continuations_slow_down_within_the_bound(self):
        result = self.service.continue_midi(self.slow, 'Bayati', length=32, candidates=3, seed=1)
        self.assertAlmostEqual(result['prompt']['facts']['notes_per_s'], 2.0, places=1)
        for c in result['candidates']:
            rate = len(c['notes']) / c['duration_s']
            original = len(c['alternate']['notes']) / c['alternate']['duration_s']
            self.assertLess(rate, original)
            self.assertTrue(1 <= c['rhythm']['factor'] <= 2.5)

    def test_very_slow_uploads_are_pace_matched_up_to_the_limit(self):
        result = self.service.continue_midi(slow_midi([62, 64, 65, 67, 65, 64, 62, 65, 67, 69, 67, 65], 1.2), 'Bayati',
                                            length=24, seed=2)
        info = result['candidates'][0]['rhythm']
        self.assertTrue(info['applied'])
        self.assertAlmostEqual(info['prompt_ioi_s'], 1.2, places=3)
        self.assertGreater(info['factor'], 1.0)

    def test_rhythm_match_can_be_turned_off_per_request(self):
        on = self.service.continue_midi(self.slow, 'Bayati', length=16, seed=9)['candidates'][0]
        off = self.service.continue_midi(self.slow, 'Bayati', length=16, seed=9, rhythm_match=False)['candidates'][0]
        self.assertEqual(off['timing'], 'original')
        self.assertEqual(on['tokens'], off['tokens'])
        self.assertEqual(off['notes'], on['alternate']['notes'])
        self.assertEqual(off['combined_midi_base64'], on['alternate']['combined_midi_base64'])


if __name__ == '__main__':
    unittest.main()
