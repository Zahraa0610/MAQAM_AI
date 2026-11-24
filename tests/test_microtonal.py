"""Microtonal prototype: context tuning rules, pitch-bend MIDI round trip, and audible pitch shift."""

import tempfile
import unittest
from pathlib import Path

import mido
import numpy as np

from src import tuning as production_tuning
from src.microtonal import maqam_tuning as MT
from src.microtonal import render as X


def phrase(pitches, start=0.0, ioi=0.3, gate=0.25):
    return [{'onset': start + i * ioi, 'offset': start + i * ioi + gate, 'pitch': p, 'velocity': 90}
            for i, p in enumerate(pitches)]


def cents_by_pitch(annotated):
    return [(n['pitch'], n['cents']) for n in annotated]


class TuningRules(unittest.TestCase):
    def test_rast_lowers_e_and_ascending_b_only(self):
        out = MT.annotate(phrase([60, 62, 64, 65, 67, 69, 71, 72]), 'Rast', 60)
        self.assertEqual(cents_by_pitch(out), [(60, 0), (62, 0), (64, -46), (65, 0), (67, 0), (69, 0), (71, -50), (72, 0)])

    def test_rast_descending_b_flat_and_e_flat_unchanged(self):
        out = MT.annotate(phrase([72, 70, 69, 67, 65, 63, 62, 60]), 'Rast', 60)
        self.assertTrue(all(n['cents'] == 0 for n in out))

    def test_bayati_lowers_e_not_b_flat_or_e_flat(self):
        out = MT.annotate(phrase([62, 64, 65, 67, 69, 70, 72, 74]), 'Bayati', 62)
        self.assertEqual([n['cents'] for n in out], [0, -50, 0, 0, 0, 0, 0, 0])
        hijaz = MT.annotate(phrase([62, 63, 66, 67, 66, 63, 62]), 'Bayati', 62)
        self.assertTrue(all(n['cents'] == 0 for n in hijaz))

    def test_guard_keeps_e_near_f_sharp_and_respects_phrases(self):
        out = MT.annotate(phrase([62, 64, 66, 67]), 'Rast', 60)
        self.assertTrue(out[1]['guarded'] and out[1]['cents'] == 0 and out[1]['confidence'] == 'low')
        # The same E after a > 1 s silence is a new phrase and is not affected by the F-sharp.
        separate = MT.annotate(phrase([66, 67]) + phrase([64, 65], start=2.5), 'Rast', 60)
        self.assertEqual(separate[2]['cents'], -46)
        unguarded = MT.annotate(phrase([62, 64, 66, 67]), 'Rast', 60, MT.NO_GUARD)
        self.assertEqual(unguarded[1]['cents'], -46)

    def test_octaves_and_transposed_tonic(self):
        out = MT.annotate(phrase([52, 76, 83]), 'Rast', 60)       # E3, E5, B5
        self.assertEqual([n['cents'] for n in out], [-46, -46, -50])
        on_g = MT.annotate(phrase([67, 71, 72]), 'Rast', 67)      # Rast on G: B is the third
        self.assertEqual(on_g[1]['cents'], -46)

    def test_pitches_and_timing_never_change(self):
        notes = phrase([60, 64, 71, 70])
        out = MT.annotate(notes, 'Rast', 60)
        for a, b in zip(notes, out):
            self.assertEqual({k: a[k] for k in a}, {k: b[k] for k in a})

    def test_profiles_are_validated_and_production_profile_untouched(self):
        with self.assertRaises(ValueError):
            MT.annotate(phrase([64]), 'Rast', 60, MT.ContextProfile('bad', {'Rast': {4: -120}}, ''))
        with self.assertRaises(ValueError):
            MT.annotate(phrase([64]), 'Hijaz', 62)
        self.assertEqual(production_tuning.EQUAL_TEMPERAMENT.cents, {})
        self.assertFalse(MT.PROVISIONAL_DIARMAQAR.reviewed_by_expert)


class MidiExport(unittest.TestCase):
    def test_pitch_bend_round_trip_and_rpn(self):
        annotated = MT.annotate(phrase([60, 62, 64, 65, 67, 69, 71, 72, 70, 64]), 'Rast', 60)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.mid'
            X.write_microtonal_midi(annotated, path, marker_s=1.0)
            result = X.verify_midi(path, annotated)
            self.assertTrue(result['ok'])
            self.assertEqual(result['bent_notes'], 3)
            self.assertLess(result['max_cents_error'], 0.025)
            msgs = [m for t in mido.MidiFile(path).tracks for m in t]
            rpn = [(m.channel, m.control, m.value) for m in msgs if m.type == 'control_change' and m.control in (101, 100, 6)]
            for ch in (0, 1, 2, 3):
                self.assertIn((ch, 6, 2), rpn)
            self.assertTrue(any(m.type == 'marker' and m.text == 'continuation' for m in msgs))

    def test_each_note_on_is_preceded_by_its_channel_bend(self):
        annotated = MT.annotate(phrase([64, 64, 65]), 'Rast', 60)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.mid'
            X.write_microtonal_midi(annotated, path)
            last = {}
            for m in mido.MidiFile(path).tracks[0]:
                if m.type == 'pitchwheel':
                    last[m.channel] = m.pitch
                elif m.type == 'note_on':
                    self.assertIn(m.channel, last)
            self.assertEqual(X.read_microtonal_midi(path)[0][2], X.bend_value(-46) / 8192 * 200)

    def test_twelve_tet_export_and_missing_rpn_is_rejected(self):
        annotated = MT.annotate(phrase([64, 71]), 'Rast', 60)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'plain.mid'
            X.write_microtonal_midi(annotated, path, use_cents=False)
            self.assertEqual({c for _, _, c in X.read_microtonal_midi(path)}, {0.0})
            bare = mido.MidiFile()
            bare.tracks.append(mido.MidiTrack([mido.Message('pitchwheel', pitch=100), mido.Message('note_on', note=60)]))
            bare.save(Path(tmp) / 'bare.mid')
            with self.assertRaises(ValueError):
                X.read_microtonal_midi(Path(tmp) / 'bare.mid')

    def test_bend_range_limits(self):
        self.assertEqual(X.bend_value(-50), -2048)
        with self.assertRaises(ValueError):
            X.bend_value(250)


class AudibleShift(unittest.TestCase):
    def test_oudlike_render_moves_only_retuned_notes(self):
        annotated = MT.annotate(phrase([64, 65, 71], ioi=0.45, gate=0.4), 'Rast', 60)
        a, b = X.render_oudlike(annotated, False), X.render_oudlike(annotated, True)
        check = X.audible_check(annotated, a, b)
        self.assertEqual(check['measured_notes'], 3)
        self.assertLess(check['max_abs_error_cents'], 5)
        measured = [r['measured_cents'] for r in check['rows']]
        self.assertLess(measured[0], -40)
        self.assertLess(abs(measured[1]), 1)

    @unittest.skipUnless(X.GUITAR_SFZ.is_file(), 'CC0 guitar bank not present')
    def test_guitar_uses_same_sample_and_exact_shift(self):
        annotated = MT.annotate(phrase([64, 65, 71], ioi=0.45, gate=0.4), 'Rast', 60)
        a, b = X.render_guitar(annotated, False), X.render_guitar(annotated, True)
        check = X.audible_check(annotated, a, b)
        self.assertLess(check['max_abs_error_cents'], 1)
        # The unchanged F (0.45-0.85 s; the E has fully released by 0.43 s) is sample-identical in both renders.
        sr = X.SAMPLE_RATE
        self.assertTrue(np.array_equal(a[int(0.45 * sr):int(0.85 * sr)], b[int(0.45 * sr):int(0.85 * sr)]))
        self.assertFalse(np.array_equal(a[:int(0.4 * sr)], b[:int(0.4 * sr)]))


if __name__ == '__main__':
    unittest.main()
