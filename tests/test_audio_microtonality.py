"""Tests for the experimental audio-microtonality study (src/audio_microtonality).

Pure-function tests run without audio libraries or external data. Tests that need the downloaded
MaqamNet subset are skipped when it is absent.
"""

import io
import pickle
import unittest
from pathlib import Path

import numpy as np

from src.audio_microtonality import degrees as G
from src.audio_microtonality import pitch as P
from src.audio_microtonality import sources as S


class ConversionTests(unittest.TestCase):
    def test_a4_and_octaves(self):
        self.assertAlmostEqual(P.hz_to_midi(440.0), 69.0)
        self.assertAlmostEqual(P.hz_to_midi(880.0), 81.0)
        self.assertAlmostEqual(P.hz_to_midi(261.6256), 60.0, places=3)

    def test_unvoiced_is_nan(self):
        out = P.hz_to_midi(np.array([0.0, np.nan, -5.0, 440.0]))
        self.assertTrue(np.isnan(out[:3]).all())
        self.assertAlmostEqual(out[3], 69.0)

    def test_cents_offset_quarter_tone(self):
        e_half_flat = P.midi_to_hz(64 - 0.5)
        self.assertAlmostEqual(float(P.cents_offset(P.hz_to_midi(e_half_flat), 64)), -50.0, places=6)

    def test_reference_other_than_440(self):
        # A recording tuned to A4 = 442 Hz: every note is +7.85 cents against 440.
        f = P.midi_to_hz(np.array([60, 62, 64, 67]), a4_hz=442.0)
        self.assertAlmostEqual(P.estimate_reference(P.hz_to_midi(f)), 1200 * np.log2(442 / 440), places=3)

    def test_reference_ignores_excluded_half_flats(self):
        stable = [60, 62, 65, 67] * 10
        midi = np.array(stable + [63.6] * 30, float)   # many E half-flats at -40 cents
        self.assertGreater(abs(P.estimate_reference(midi)), 5)
        self.assertAlmostEqual(P.estimate_reference(midi, exclude_pcs={3, 4}), 0.0, places=6)

    def test_circular_mean_wraps(self):
        self.assertAlmostEqual(abs(P.circular_mean_cents([49.0, -49.0])), 50.0, places=6)

    def test_fold_octave(self):
        folded, shift = P.fold_octave(np.array([52.0, 76.2]), 64)
        np.testing.assert_allclose(folded, [64.0, 64.2])
        np.testing.assert_allclose(shift, [1, -1])

    def test_fix_short_octave_jump(self):
        x = np.array([60.0] * 10 + [72.0] * 2 + [60.0] * 10)
        np.testing.assert_allclose(P.fix_octave_jumps(x), 60.0)

    def test_long_register_change_kept(self):
        x = np.array([60.0] * 10 + [72.0] * 30)
        np.testing.assert_allclose(P.fix_octave_jumps(x), x)


class StableNoteTests(unittest.TestCase):
    def test_glide_and_vibrato_do_not_move_static_pitch(self):
        t = np.arange(0, 1.0, 0.01)
        midi = 63.55 + 0.3 * np.sin(2 * np.pi * 5 * t)          # vibrato around -45 cents
        midi[:15] = np.linspace(62.5, 63.55, 15)                 # attack scoop from below
        r = P.stable_note_pitch(t, midi, np.ones_like(t), 0.0, 1.0, 64)
        self.assertAlmostEqual(r['stable_cents'], -45.0, delta=4.0)
        self.assertGreater(r['iqr_cents'], 20)

    def test_unreliable_frames_rejected(self):
        t = np.arange(0, 1.0, 0.01)
        r = P.stable_note_pitch(t, np.full_like(t, 64.0), np.full_like(t, 0.2), 0.0, 1.0, 64)
        self.assertIsNone(r)

    def test_octave_error_folded(self):
        t = np.arange(0, 1.0, 0.01)
        r = P.stable_note_pitch(t, np.full_like(t, 51.6), np.ones_like(t), 0.0, 1.0, 64)
        self.assertAlmostEqual(r['stable_cents'], -40.0, places=6)
        self.assertEqual(r['octave_folded_share'], 1.0)


def synthetic_hist(maqam, tonic_cents, offsets, frames=4000, spread=6.0, seed=0):
    """Frames around each degree; offsets maps degree name -> cents vs written key."""
    rng = np.random.default_rng(seed)
    cents = []
    for name, (written, _lo, _hi) in G.DEGREES[maqam].items():
        if name == 'VII (ajam)' or (maqam == 'Rast' and name == 'VI'):
            continue
        w = 3.0 if name == 'I' else 1.0
        cents.append(tonic_cents + written + offsets.get(name, 0.0) + rng.normal(0, spread, int(frames * w)))
    c = np.concatenate(cents)
    f0 = G.REF_HZ * 2 ** (c / 1200)
    return G.pc_histogram(f0)


class DegreeMeasurementTests(unittest.TestCase):
    def test_recovers_half_flat_offsets_with_known_tonic(self):
        truth = {'III (segah, half-flat)': -38.0, 'VII (awj, half-flat)': -52.0}
        h = synthetic_hist('Rast', 315.0, truth)
        m = G.measure_degrees(h, 'Rast', tonic_cents=315.0)
        for name, off in truth.items():
            self.assertAlmostEqual(m[name]['offset_cents'], off, delta=3.0)
            self.assertFalse(m[name]['at_edge'])
        for ctrl in ('II', 'IV', 'V'):
            self.assertAlmostEqual(m[ctrl]['offset_cents'], 0.0, delta=3.0)

    def test_twelve_tet_half_flat_reads_zero(self):
        h = synthetic_hist('Bayati', 500.0, {})
        m = G.measure_degrees(h, 'Bayati', tonic_cents=500.0)
        self.assertAlmostEqual(m['II (segah, half-flat)']['offset_cents'], 0.0, delta=3.0)

    def test_neighbour_shoulder_is_not_a_peak(self):
        # Bayati with NO E at all: the window must not report F's shoulder as a reliable peak.
        rng = np.random.default_rng(1)
        c = np.concatenate([rng.normal(d, 6, 4000) for d in (0, 300, 500, 700)])
        m = G.measure_degrees(G.pc_histogram(G.REF_HZ * 2 ** (c / 1200)), 'Bayati', tonic_cents=0.0)
        self.assertTrue(m['II (segah, half-flat)']['at_edge'])

    def test_template_never_uses_the_half_flat(self):
        for maqam, names in G.HALF_FLATS.items():
            for n in names:
                self.assertNotIn(G.DEGREES[maqam][n][0], G.STABLE[maqam])

    def test_circ_diff(self):
        self.assertAlmostEqual(float(G.circ_diff(10, 1190)), 20.0)
        self.assertAlmostEqual(float(G.circ_diff(1190, 10)), -20.0)

    def test_rule_b_matches_production_profile(self):
        from src.microtonal.maqam_tuning import PROVISIONAL_DIARMAQAR as prof
        self.assertEqual(G.RULE_B[('Rast', 'III (segah, half-flat)')], prof.cents['Rast'][4])
        self.assertEqual(G.RULE_B[('Rast', 'VII (awj, half-flat)')], prof.cents['Rast'][11])
        self.assertEqual(G.RULE_B[('Bayati', 'II (segah, half-flat)')], prof.cents['Bayati'][2])


class SegmentationTests(unittest.TestCase):
    def test_segments_split_on_jumps_and_skip_glides(self):
        from src.audio_microtonality.degree_study import segments
        fr = S.CAIRO_FRAME_RATE
        tonic = 200.0
        steady = lambda cents, s: np.full(int(s * fr), tonic * 2 ** (cents / 1200))
        glide = tonic * 2 ** (np.linspace(0, 350, int(0.1 * fr)) / 1200)
        f0 = np.concatenate([steady(0, 0.5), glide, steady(350, 0.5), [np.nan] * 10, steady(700, 0.3)])
        segs = segments(f0, tonic)
        self.assertEqual([round(s['cents']) for s in segs], [0, 350, 700])


class LeakageAndSafetyTests(unittest.TestCase):
    def test_test_split_is_sealed(self):
        test_id = next(iter(i for i in S.sealed_test_ids() if i.startswith('taqasim:')))
        with self.assertRaises(PermissionError):
            S.assert_not_test([test_id])
        S.assert_not_test(['taqasim:9999'])

    def test_unpickler_blocks_code(self):
        class Evil:
            def __reduce__(self):
                import os
                return (os.system, ('echo pwned',))
        path = S.OUT / '_test_evil.pickle'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(Evil()))
        try:
            with self.assertRaises(pickle.UnpicklingError):
                S.safe_load_numpy_pickle(path)
        finally:
            path.unlink()

    def test_unpickler_loads_numpy(self):
        path = S.OUT / '_test_ok.pickle'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps({'pitch_makam': np.array([np.nan, 220.0, 221.0])}))
        try:
            d = S.safe_load_numpy_pickle(path)
            np.testing.assert_allclose(d['pitch_makam'][1:], [220.0, 221.0])
        finally:
            path.unlink()

    def test_experiment_not_imported_by_production(self):
        root = S.ROOT
        for f in [root / 'src' / 'inference.py', root / 'app' / 'backend' / 'service.py',
                  root / 'app' / 'backend' / 'main.py']:
            if f.exists():
                self.assertNotIn('audio_microtonality', f.read_text(encoding='utf-8'))


@unittest.skipUnless(S.MAQAMNET_DIR.exists(), 'MaqamNet subset not downloaded')
class ExternalDataTests(unittest.TestCase):
    def test_suite_tracks_share_a_group(self):
        recs = S.cairo_records()
        suites = [r for r in recs if 'Suite' in r['id']]
        self.assertTrue(suites)
        for r in suites:
            self.assertNotEqual(r['group'], r['id'])

    def test_cairo_track_loads(self):
        r = next(r for r in S.cairo_records() if r['tonic_hz'])
        f0 = S.load_cairo_track(r)
        self.assertGreater(np.isfinite(f0).sum(), 1000)


class NeuralTests(unittest.TestCase):
    def test_taqasim_training_is_gated(self):
        from src.audio_microtonality import neural as N
        with self.assertRaises(PermissionError):
            N.assert_matched_manifest({'corpus': 'taqasim', 'gate_G8_passed': False})
        with self.assertRaises(PermissionError):
            N.assert_matched_manifest({'corpus': 'taqasim', 'gate_G8_passed': True, 'audio_kind': 'rendered_from_midi'})
        N.assert_matched_manifest({'corpus': 'cairo1932'})

    def test_cents_head_learns_offset_and_resumes(self):
        import json, shutil, tempfile
        from src.audio_microtonality import neural as N
        cfg = json.loads((S.ROOT / 'configs' / 'audio_microtonality' / 'neural_pilot.json').read_text(encoding='utf-8'))
        cfg.update(max_epochs=12, patience=12, hidden=16, emb=8, lr=0.01)
        rng = np.random.default_rng(0)
        def seq(n=60):
            pc = [int(x) for x in rng.choice([0, 2, 4, 5, 7], n)]
            return {'maqam': 0, 'pc': pc, 'dur': [3] * n, 'mask': [p == 4 for p in pc],
                    'cents': [-45.0 + float(rng.normal(0, 3)) if p == 4 else 0.0 for p in pc]}
        tr, va = [seq() for _ in range(20)], [seq() for _ in range(4)]
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg_a = {**cfg, 'max_epochs': 6}
            N.train(tr, va, cfg_a, ckpt_dir=tmp)
            self.assertTrue((tmp / 'last.pt').exists() and (tmp / 'best.pt').exists())
            model, val = N.train(tr, va, cfg, ckpt_dir=tmp, log=lambda *_: None)   # resumes at epoch 6
            self.assertLess(val, 15.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
