"""Pre-registered listening analysis on synthetic ratings (no real ratings exist yet)."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.v3 import listening_analysis as A

SYSTEMS = ('human_reference', 'lstm_v1', 'lstm_v2', 'lstm_v3')


def package(folder, scores):
    """scores(system, maqam, criterion) -> int; 4 tasks (2 Bayati, 2 Rast), 3 raters."""
    stimuli, maqams = [], {1: 'Bayati', 2: 'Bayati', 3: 'Rast', 4: 'Rast'}
    for task, maqam in maqams.items():
        for label, system in zip('ABCD', SYSTEMS[task % 4:] + SYSTEMS[:task % 4]):  # shuffled per task
            stimuli.append({'task': task, 'label': label, 'system': system, 'maqam': maqam})
    key = Path(folder) / 'PRIVATE_answer_key.json'
    key.write_text(json.dumps({'stimuli': stimuli}), encoding='utf-8')
    sheets = []
    for rater in ('r1', 'r2', 'r3'):
        path = Path(folder) / f'{rater}.csv'
        with path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=['rater', 'task', 'maqam', 'label', *A.CRITERIA, 'comments'])
            writer.writeheader()
            for s in stimuli:
                writer.writerow({'rater': rater, 'task': s['task'], 'maqam': s['maqam'], 'label': s['label'],
                                 **{c: scores(s['system'], s['maqam'], c, rater) for c in A.CRITERIA}, 'comments': ''})
        sheets.append(path)
    return key, sheets


class ListeningAnalysisTests(unittest.TestCase):
    def test_better_candidate_is_selectable_and_labels_are_unshuffled(self):
        with tempfile.TemporaryDirectory() as tmp:
            key, sheets = package(tmp, lambda s, m, c, r: {'human_reference': 5, 'lstm_v3': 4, 'lstm_v1': 3, 'lstm_v2': 3}[s])
            report = A.run(key, sheets, out=tmp)
            self.assertEqual(report['summary']['all']['lstm_v3']['overall'], 4.0)
            self.assertEqual(report['summary']['all']['lstm_v1']['overall'], 3.0)
            self.assertEqual(report['paired']['all']['pairs'], 12)
            self.assertEqual(report['paired']['Bayati']['pairs'], 6)
            self.assertEqual(report['paired']['all']['rank_biserial'], 1.0)
            self.assertTrue(report['decision']['selectable'])
            self.assertTrue((Path(tmp) / 'LISTENING_RESULTS.md').exists())

    def test_worse_bayati_blocks_selection_even_if_overall_is_higher(self):
        def scores(s, m, c, r):
            if s == 'lstm_v3':
                return 5 if m == 'Rast' else 2
            return 3
        with tempfile.TemporaryDirectory() as tmp:
            key, sheets = package(tmp, scores)
            decision = A.run(key, sheets, out=tmp)['decision']
            self.assertFalse(decision['selectable'])
            self.assertTrue(any('Bayati' in reason for reason in decision['reasons']))

    def test_a_criterion_drop_over_half_a_point_blocks_selection(self):
        def scores(s, m, c, r):
            if s == 'lstm_v3':
                return 1 if c == 'rhythmic_naturalness' else 4
            return 3
        with tempfile.TemporaryDirectory() as tmp:
            key, sheets = package(tmp, scores)
            decision = A.run(key, sheets, out=tmp)['decision']
            self.assertFalse(decision['selectable'])
            self.assertTrue(any('rhythmic_naturalness' in reason for reason in decision['reasons']))

    def test_fewer_than_three_raters_is_never_selectable(self):
        with tempfile.TemporaryDirectory() as tmp:
            key, sheets = package(tmp, lambda s, m, c, r: 5 if s == 'lstm_v3' else 3)
            decision = A.run(key, sheets[:2], out=tmp)['decision']
            self.assertFalse(decision['selectable'])
            self.assertTrue(any('rater' in reason for reason in decision['reasons']))

    def test_ties_and_invalid_sheets(self):
        with tempfile.TemporaryDirectory() as tmp:
            key, sheets = package(tmp, lambda s, m, c, r: 3)
            report = A.run(key, sheets, out=tmp)
            self.assertIsNone(report['paired']['all']['p_value'])
            self.assertTrue(report['decision']['selectable'])  # equal is allowed by the rule
            text = sheets[0].read_text(encoding='utf-8').replace(',3,3,3,3,3,', ',3,3,7,3,3,', 1)
            sheets[0].write_text(text, encoding='utf-8')
            with self.assertRaises(ValueError):
                A.run(key, sheets, out=tmp)


if __name__ == '__main__':
    unittest.main()
