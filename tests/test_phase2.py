"""Phase 2: shared decoder, symbolic metrics, tuning layer and MIDI-to-token inference."""

import base64
import io
import json
from pathlib import Path
import unittest

import mido
import numpy as np

from src import generation as G
from src import musical_metrics as M
from src import ngram as N
from src import taqasim_preprocessing as P
from src import tuning

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = all((ROOT / p).is_file() for p in (
    'data/processed/taqasim_v1/vocabulary.json', 'data/processed/taqasim_v1/performances.jsonl',
    'models/lstm_v1/best.pt', 'models/lstm_v1/validation_generations.json',
    'models/ngram_v1/rast_order4.json.gz', 'models/playback_duration_v1/decoder_profile.json'))


def midi_bytes(pitches, step=0.3, chord=False):
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    ticks = round(mido.second2tick(step, 480, 500000))
    for pitch in pitches:
        track.append(mido.Message('note_on', note=pitch, velocity=80, time=0))
        if chord:
            track.append(mido.Message('note_on', note=pitch + 4, velocity=80, time=0))
        track.append(mido.Message('note_off', note=pitch, velocity=0, time=ticks))
        if chord:
            track.append(mido.Message('note_off', note=pitch + 4, velocity=0, time=0))
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


PHRASE = [60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 65, 64, 62, 60, 60]


class UniformScorer:
    """Equal logits for every token: isolates masks and sampling rules."""

    kind = 'test'

    def __init__(self, size):
        self.size = size

    def __call__(self, history):
        return np.zeros(self.size)


class DecodingConfigTests(unittest.TestCase):
    def test_invalid_settings_are_rejected(self):
        for kwargs in ({'temperature': -1}, {'top_p': 0}, {'top_p': 1.5}, {'repetition_penalty': 0.9},
                       {'register_margin': -1}, {'repetition_window': 0}, {'temperature': float('nan')}):
            with self.assertRaises(ValueError, msg=kwargs):
                G.DecodingConfig(**kwargs).validate()


@unittest.skipUnless((ROOT / 'data/processed/taqasim_v1/vocabulary.json').is_file(), 'frozen vocabulary missing')
class GrammarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vocab = json.loads((ROOT / 'data/processed/taqasim_v1/vocabulary.json').read_text(encoding='utf-8'))['token_to_id']
        cls.id_to_token = {i: t for t, i in cls.vocab.items()}
        cls.prompt = [cls.vocab['N:+0:d4'], cls.vocab['N:+2:d4'], cls.vocab['N:+4:d4']]

    def sample(self, config, length=200, seed=0):
        g = G.generate(UniformScorer(len(self.vocab)), self.prompt, length, self.vocab, np.random.default_rng(seed), config)
        return [self.id_to_token[i] for i in g['ids']], g

    def test_grammar_masks_hold_under_any_setting(self):
        for config in (G.DecodingConfig(), G.DecodingConfig(top_p=0.5), G.DecodingConfig(repetition_penalty=2)):
            tokens, g = self.sample(config)
            self.assertEqual(len(tokens), 200)
            self.assertFalse(any(t in (P.PAD, P.BOS, P.EOS) or t.startswith('N:UNK') for t in tokens))
            silent = [t in M.SILENCE for t in tokens]
            self.assertFalse(any(a and b for a, b in zip(silent, silent[1:])), 'silence followed silence')
            self.assertFalse(g['ended_with_eos'])

    def test_register_guard_limits_pitches_to_prompt_range_plus_margin(self):
        tokens, _ = self.sample(G.DecodingConfig(register_margin=3))
        pitches = M.note_offsets(tokens)
        self.assertTrue(pitches and min(pitches) >= -3 and max(pitches) <= 7)

    def test_eos_only_after_the_minimum(self):
        for seed in range(20):
            tokens, g = self.sample(G.DecodingConfig(stop_at_eos=True, min_events_before_eos=6), length=50, seed=seed)
            if g['ended_with_eos']:
                self.assertGreaterEqual(len(tokens), 6)

    def test_fixed_seed_is_deterministic(self):
        a, _ = self.sample(G.DecodingConfig(temperature=0.8, top_p=0.9), seed=5)
        b, _ = self.sample(G.DecodingConfig(temperature=0.8, top_p=0.9), seed=5)
        self.assertEqual(a, b)

    def test_register_guard_requires_prompt_notes(self):
        with self.assertRaises(ValueError):
            G.generate(UniformScorer(len(self.vocab)), [self.vocab[P.BREAK]], 4, self.vocab,
                       np.random.default_rng(0), G.DecodingConfig(register_margin=2))

    def test_prompt_validation(self):
        with self.assertRaises(ValueError):
            G.generate(UniformScorer(len(self.vocab)), [], 4, self.vocab, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            G.generate(UniformScorer(len(self.vocab)), [self.vocab[P.EOS]], 4, self.vocab, np.random.default_rng(0))


@unittest.skipUnless(ARTIFACTS, 'model artifacts missing')
class BaselineReproductionTests(unittest.TestCase):
    def test_default_config_reproduces_saved_notebook06_generations(self):
        from src.lstm_model import load_checkpoint
        vocab = json.loads((ROOT / 'data/processed/taqasim_v1/vocabulary.json').read_text(encoding='utf-8'))['token_to_id']
        id_to_token = {i: t for t, i in vocab.items()}
        performances = {json.loads(line)['performance_id']: json.loads(line) for line in
                        (ROOT / 'data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines()}
        tasks = {t['task_id']: t for t in json.loads((ROOT / 'configs/taqasim_v1/continuation_tasks.json')
                                                      .read_text(encoding='utf-8'))['tasks']}
        saved = json.loads((ROOT / 'models/lstm_v1/validation_generations.json').read_text(encoding='utf-8'))[:8]
        model, _ = load_checkpoint(ROOT / 'models/lstm_v1/best.pt')
        ngrams = {m: N.load(ROOT / f'models/ngram_v1/{m.lower()}_order4.json.gz') for m in P.MAQAMS}
        for record in saved:
            task = tasks[record['task_id']]
            prompt = performances[task['performance_id']]['token_ids'][task['prompt_start']:task['cut']]
            stream = f"{record['task_id']}:{record['length']}"
            lstm = G.generate(G.LSTMScorer(model, record['maqam']), prompt, record['length'], vocab, N.task_rng(42, stream))
            ngram = G.generate(G.NGramScorer(ngrams[record['maqam']]), prompt, record['length'], vocab, N.task_rng(42, stream))
            self.assertEqual([id_to_token[i] for i in lstm['ids']], record['lstm'])
            self.assertEqual([id_to_token[i] for i in ngram['ids']], record['ngram'])


class MetricTests(unittest.TestCase):
    profiles = {'Rast': {pc: (0.2 if pc in (0, 2, 4, 5, 7) else 0.0) for pc in range(12)},
                'Bayati': {pc: 1 / 12 for pc in range(12)}}

    def test_leaps_loops_and_register(self):
        prompt = ['N:+0:d4', 'N:+2:d4', 'N:+4:d4']
        tokens = ['N:+16:d4', 'N:+0:d4', 'N:+0:d4', 'N:+0:d4', 'R:r1', 'N:+5:d4']
        row = M.continuation_metrics(prompt, tokens, 'Rast', self.profiles)
        self.assertEqual(row['boundary_jump'], 12)
        self.assertAlmostEqual(row['large_leap_fraction'], 2 / 5)
        self.assertEqual(row['longest_pitch_loop'], 3)
        self.assertAlmostEqual(row['outside_prompt_register'], 2 / 5)
        self.assertAlmostEqual(row['rest_frequency'], 1 / 6)
        self.assertAlmostEqual(row['rare_pitch_class_fraction'], 0.0)
        self.assertFalse(row['ends_on_tonic_class'])

    def test_rare_pitch_classes_follow_the_training_profile(self):
        row = M.continuation_metrics(['N:+0:d4'], ['N:+1:d4', 'N:+0:d4'], 'Rast', self.profiles)
        self.assertAlmostEqual(row['rare_pitch_class_fraction'], 0.5)
        self.assertTrue(row['ends_on_tonic_class'])

    def test_profiles_refuse_held_out_performances(self):
        with self.assertRaises(ValueError):
            M.pitch_class_profiles([{'split': 'validation', 'maqam': 'Rast', 'tokens': []}])

    def test_standardized_distance_is_zero_for_identical_means(self):
        distance, _ = M.standardized_distance({'a': 1.0}, {'a': 1.0}, {'a': 0.5}, ['a'])
        self.assertEqual(distance, 0.0)


class TuningTests(unittest.TestCase):
    def test_equal_temperament_changes_nothing_and_warns_about_half_flats(self):
        notes = [{'pitch': 64, 'onset': 0, 'offset': 1, 'velocity': 80}]
        tuned, warnings = tuning.apply(notes, 'Rast', 60)
        self.assertEqual(tuned[0]['pitch'], 64)
        self.assertEqual(tuned[0]['cents'], 0.0)
        self.assertTrue(any('half-flat' in w for w in warnings))

    def test_unreviewed_profiles_are_refused_unless_explicitly_allowed(self):
        profile = tuning.TuningProfile('trial', {'Rast': {4: -50}}, reviewed_by_expert=False)
        notes = [{'pitch': 64, 'onset': 0, 'offset': 1, 'velocity': 80}]
        with self.assertRaises(ValueError):
            tuning.apply(notes, 'Rast', 60, profile)
        tuned, warnings = tuning.apply(notes, 'Rast', 60, profile, allow_unreviewed=True)
        self.assertEqual(tuned[0]['cents'], -50)
        self.assertTrue(any('not been reviewed' in w for w in warnings))

    def test_invalid_profiles_are_rejected(self):
        for cents in ({'Hijaz': {4: -50}}, {'Rast': {12: -50}}, {'Rast': {4: -100}}):
            with self.assertRaises(ValueError):
                tuning.TuningProfile('bad', cents, True).validate()

    def test_bend_values(self):
        self.assertEqual(tuning.bend_value(0), 0)
        self.assertEqual(tuning.bend_value(-50), -2048)
        self.assertEqual(tuning.bend_value(500), 8191)


@unittest.skipUnless(ARTIFACTS, 'model artifacts missing')
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src import inference as I
        cls.I = I
        cls.service = I.ContinuationService(ROOT, [I.ModelSpec('lstm', 'LSTM', 'lstm', 'models/lstm_v1/best.pt'),
                                                   I.ModelSpec('ngram', 'n-gram', 'ngram')],
                                            'lstm', {'baseline': G.DecodingConfig()}, 'baseline')

    def test_tokenization_matches_the_training_rules(self):
        converted = self.service.convert(midi_bytes(PHRASE, step=0.3), 'Rast')
        self.assertEqual(len(converted['tokens']), len(PHRASE))
        edges = self.service.edges
        expected_bin = P.duration_bin(0.3, edges)
        self.assertEqual(converted['tokens'][:3], [f'N:+0:d{expected_bin}', f'N:+2:d{expected_bin}', f'N:+4:d{expected_bin}'])

    def test_rests_breaks_and_long_notes_follow_frozen_thresholds(self):
        midi = mido.MidiFile(ticks_per_beat=480)
        track = mido.MidiTrack()
        midi.tracks.append(track)
        t = lambda s: round(mido.second2tick(s, 480, 500000))
        pattern = [(60, .3, .3), (62, .3, 1.5), (64, 2.0, 0)] + [(65, .3, 0)] * 6  # rest, break, long note
        for pitch, length, gap in pattern:
            track.append(mido.Message('note_on', note=pitch, velocity=80, time=0))
            track.append(mido.Message('note_off', note=pitch, velocity=0, time=t(length)))
            if gap:
                track.append(mido.Message('note_on', note=0, velocity=0, time=t(gap)))
        buffer = io.BytesIO()
        midi.save(file=buffer)
        converted = self.service.convert(buffer.getvalue(), 'Rast')
        self.assertEqual(converted['tokens'][1], 'R:r1')
        self.assertEqual(converted['tokens'][3], P.BREAK)
        self.assertTrue(converted['tokens'][4].endswith(':d8'))
        self.assertTrue(any('longer than' in w for w in converted['warnings']))

    def test_tonic_transposition_in_and_out(self):
        converted = self.service.convert(midi_bytes([p + 2 for p in PHRASE]), 'Rast', tonic_pitch_class=2)
        self.assertEqual(converted['shift'], 2)
        self.assertTrue(converted['tokens'][0].startswith('N:+0:'))
        result = self.service.continue_midi(midi_bytes([p + 2 for p in PHRASE]), 'Rast', length=8, tonic_pitch_class=2)
        offsets = M.note_offsets(result['candidates'][0]['tokens'])
        pitches = [n['pitch'] for n in result['candidates'][0]['notes']]
        self.assertEqual(pitches, [60 + o + 2 for o in offsets])

    def test_input_validation_codes(self):
        cases = [(b'', 'empty_file'), (b'RIFF0000', 'not_midi'), (midi_bytes(PHRASE[:4]), 'too_few_notes'),
                 (midi_bytes(PHRASE, chord=True), 'not_monophonic'), (midi_bytes([p + 48 for p in PHRASE]), 'pitch_range')]
        for data, code in cases:
            with self.assertRaises(self.I.InferenceError) as raised:
                self.service.convert(data, 'Rast')
            self.assertEqual(raised.exception.code, code)
        with self.assertRaises(self.I.InferenceError) as raised:
            self.service.convert(midi_bytes(PHRASE), 'Hijaz')
        self.assertEqual(raised.exception.code, 'maqam_required')

    def test_settings_validation_codes(self):
        data = midi_bytes(PHRASE)
        for kwargs, code in (({'length': 2}, 'invalid_length'), ({'candidates': 9}, 'invalid_candidates'),
                             ({'temperature': 9}, 'invalid_temperature'), ({'preset': 'x'}, 'unknown_preset'),
                             ({'model_id': 'x'}, 'unknown_model')):
            with self.assertRaises(self.I.InferenceError) as raised:
                self.service.continue_midi(data, 'Rast', **kwargs)
            self.assertEqual(raised.exception.code, code)

    def test_generation_is_deterministic_and_exports_valid_midi(self):
        a = self.service.continue_midi(midi_bytes(PHRASE), 'Rast', length=12, candidates=2, seed=11)
        b = self.service.continue_midi(midi_bytes(PHRASE), 'Rast', length=12, candidates=2, seed=11)
        self.assertEqual([c['tokens'] for c in a['candidates']], [c['tokens'] for c in b['candidates']])
        candidate = a['candidates'][0]
        self.assertEqual(len(candidate['tokens']), 12)
        midi = mido.MidiFile(file=io.BytesIO(base64.b64decode(candidate['midi_base64'])))
        ons = [m for m in midi if m.type == 'note_on' and m.velocity]
        self.assertEqual([m.note for m in ons], [n['pitch'] for n in candidate['notes']])
        total = sum(m.time for m in midi)
        self.assertAlmostEqual(total, candidate['duration_s'], places=2)

    def test_output_durations_use_the_training_median_decoder(self):
        result = self.service.continue_midi(midi_bytes(PHRASE), 'Rast', length=16, seed=2)
        candidate = result['candidates'][0]
        original = candidate if candidate['timing'] == 'original' else candidate['alternate']
        seconds = [self.service.decoder(token, 'Rast') for token in candidate['tokens']]
        self.assertAlmostEqual(sum(seconds), original['duration_s'])
        # Pace matching scales notes and rests by one factor; BREAKs keep their decoded length.
        factor = candidate['rhythm']['factor']
        matched = candidate if candidate['timing'] == 'matched' else candidate['alternate']
        expected = sum(s if t == P.BREAK else s * factor for t, s in zip(candidate['tokens'], seconds))
        self.assertAlmostEqual(expected, matched['duration_s'])


if __name__ == '__main__':
    unittest.main()
