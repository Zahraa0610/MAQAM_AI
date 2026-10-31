"""Run with python -m unittest discover -s tests -v (local AMICOR required)."""

from collections import defaultdict
import copy
import tempfile
from unittest.mock import patch
import json
from pathlib import Path
import unittest

from src.preprocessing import (assign_splits, digest, events, iter_examples,
                               raw_manifest, read_slots, prepare, run_pipeline, structural_issues,
                               validate_test_freeze)

ROOT = Path(__file__).resolve().parents[1]


class SymbolicTests(unittest.TestCase):
    def test_reject_invalid_and_preserve_relative_events(self):
        self.assertEqual(events(' a  1\tb 8 '), ['a:1', 'b:8'])
        for text in ('', 'a', '1 a', 'h 2', 'a 9', 'a 1 b'):
            self.assertTrue(structural_issues(text))
            with self.assertRaises(ValueError):
                events(text)

    def test_raw_fingerprint_is_scoped_to_amicor_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / 'data/raw'
            corpus = raw / 'amicor_maqam_extracted/nested/Rast_FullCorpus_Oud.txt'
            corpus.parent.mkdir(parents=True)
            corpus.write_bytes(b'a 1')
            archive = raw / 'amicor_by_maqam.rar'
            archive.write_bytes(b'archive')
            before = raw_manifest(root)
            self.assertEqual(set(before), {
                'data/raw/amicor_by_maqam.rar',
                'data/raw/amicor_maqam_extracted/nested/Rast_FullCorpus_Oud.txt'})
            unrelated = raw / 'taqasim/taqasim_midi.zip'
            unrelated.parent.mkdir()
            unrelated.write_bytes(b'other dataset')
            (corpus.parent / 'README.txt').write_bytes(b'not a corpus source')
            self.assertEqual(before, raw_manifest(root))
            corpus.write_bytes(b'b 2')
            self.assertNotEqual(before, raw_manifest(root))
            corpus.write_bytes(b'a 1')
            archive.write_bytes(b'changed archive')
            self.assertNotEqual(before, raw_manifest(root))

    def test_group_labels_together(self):
        phrases = [{'phrase_id': str(i), 'maqam': m, 'normalized': text}
                   for i, (m, text) in enumerate([
                       ('Rast', 'a 1'), ('Bayati', 'a 1'), ('Rast', 'b 2'),
                       ('Bayati', 'c 3'), ('Rast', 'd 4')])]
        assignment = assign_splits(phrases)
        self.assertEqual(assignment['0'], assignment['1'])
        self.assertEqual(assignment, assign_splits(phrases[::-1]))

    def test_context_never_crosses_phrases(self):
        phrases = [{'phrase_id': 'one', 'maqam': 'Rast', 'split': 'train', 'token_ids': [1]},
                   {'phrase_id': 'two', 'maqam': 'Bayati', 'split': 'test', 'token_ids': [2, 3, 4, 5]}]
        examples = list(iter_examples(phrases, max_context=2))
        self.assertEqual([e['input_context'] for e in examples], [[2], [2, 3], [3, 4]])
        self.assertEqual([e['target_next_event'] for e in examples], [3, 4, 5])
        self.assertTrue(all(e['phrase_id'] == 'two' and e['split'] == 'test' for e in examples))


class FrozenTestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.phrases, _, _ = prepare(read_slots(ROOT))
        assignments = assign_splits(cls.phrases)
        for phrase in cls.phrases:
            phrase['split'] = assignments[phrase['phrase_id']]

    def test_original_manifest_and_counts(self):
        frozen = validate_test_freeze(ROOT, self.phrases, 42)
        self.assertEqual(len(frozen['test_phrases']), 198)
        self.assertEqual(frozen, json.loads(
            (ROOT / 'configs/maqam_v1/test_freeze.json').read_text()))

    def test_reject_identity_drift(self):
        for field, value in [('phrase_id', 'changed'), ('maqam', 'changed'),
                             ('normalized', 'a 1 b 2'), ('split', 'train')]:
            with self.subTest(field=field):
                phrases = copy.deepcopy(self.phrases)
                test = next(p for p in phrases if p['split'] == 'test')
                test[field] = value
                with self.assertRaisesRegex(RuntimeError, 'Frozen test set differs'):
                    validate_test_freeze(ROOT, phrases, 42)
        phrases = copy.deepcopy(self.phrases)
        next(p for p in phrases if p['split'] == 'train')['split'] = 'test'
        with self.assertRaisesRegex(RuntimeError, 'Frozen test set differs'):
            validate_test_freeze(ROOT, phrases, 42)

    def test_clean_output_and_fail_closed_without_export(self):
        # Read the real corpus, but isolate configs and all generated artifacts.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / 'configs/maqam_v1/test_freeze.json'
            config.parent.mkdir(parents=True)
            original = (ROOT / 'configs/maqam_v1/test_freeze.json').read_bytes()
            config.write_bytes(original)
            with patch('src.preprocessing.read_slots', side_effect=lambda _: read_slots(ROOT)), \
                 patch('src.preprocessing.raw_manifest', side_effect=lambda _: raw_manifest(ROOT)):
                with self.assertRaisesRegex(RuntimeError, 'Frozen test set differs'):
                    run_pipeline(root, seed=43)
                self.assertFalse((root / 'data/processed').exists())
                summary = run_pipeline(root)
                self.assertEqual([summary['splits'][s]['phrases']
                                  for s in ('train', 'validation', 'test')], [1584, 198, 198])
                self.assertEqual(config.read_bytes(), original)
                with self.assertRaisesRegex(RuntimeError, 'Frozen test set differs'):
                    run_pipeline(root, seed=43, export=False)
                for malformed in ('{', '{}'):
                    config.write_text(malformed)
                    with self.assertRaises(RuntimeError):
                        run_pipeline(root, export=False)
                config.unlink()
                with self.assertRaisesRegex(RuntimeError, 'Cannot read frozen test manifest'):
                    run_pipeline(root, export=False)


class LocalCorpusTests(unittest.TestCase):
    def test_pipeline_export_and_reproducibility(self):
        before = raw_manifest(ROOT)
        summary = run_pipeline(ROOT)
        output = ROOT / 'data/processed/maqam_v1'
        manifest_before = (output / 'artifact_manifest.json').read_bytes()
        self.assertEqual(summary, run_pipeline(ROOT))
        self.assertEqual(manifest_before, (output / 'artifact_manifest.json').read_bytes())
        with self.assertRaisesRegex(RuntimeError, 'Frozen test set differs'):
            run_pipeline(ROOT, seed=43)
        self.assertEqual(manifest_before, (output / 'artifact_manifest.json').read_bytes())
        self.assertEqual(before, raw_manifest(ROOT))
        manifest = json.loads(manifest_before)
        for name, expected in manifest.items():
            self.assertEqual(digest((output / name).read_bytes()), expected)
        def load(name):
            return [json.loads(line) for line in (output / name).read_text(encoding='utf-8').splitlines()]
        slots = load('source_slots.jsonl')
        source_lines = {r['source_path']: (ROOT / r['source_path']).read_text(
            encoding='utf-8-sig').splitlines() for r in slots
            if r['phrase_slot'] == 1}
        for slot in slots:
            original = source_lines[slot['source_path']]
            self.assertEqual(original[slot['source_line'] - 1], slot['raw_sequence'])
        contents = defaultdict(set)
        all_ids, all_examples = set(), set()
        for split in ('train', 'validation', 'test'):
            phrases = load(f'{split}_phrases.jsonl')
            self.assertEqual(len(phrases), summary['splits'][split]['phrases'])
            lookup = {p['phrase_id']: p for p in phrases}
            for phrase in phrases:
                self.assertNotIn(phrase['phrase_id'], all_ids)
                all_ids.add(phrase['phrase_id'])
                contents[phrase['normalized']].add(split)
            examples = load(f'{split}_examples.jsonl')
            self.assertEqual(examples, list(iter_examples(phrases)))
            self.assertEqual(len(examples), summary['splits'][split]['examples'])
            for example in examples:
                self.assertIn(example['phrase_id'], lookup)
                self.assertNotIn(example['example_id'], all_examples)
                all_examples.add(example['example_id'])
        self.assertTrue(all(len(splits) == 1 for splits in contents.values()))
        self.assertEqual(len(all_ids), summary['clean_labelled_phrases'])
        audit = load('cleaning_audit.jsonl')
        self.assertEqual(sum(r['status'] == 'excluded_irregular' for r in audit), 2)
        self.assertEqual(sum(r['status'] == 'duplicate_within_maqam' for r in audit), 10)


if __name__ == '__main__':
    unittest.main()
