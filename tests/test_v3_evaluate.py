"""Regression: listening-package timelines must stay on one clock ("Note outside timeline").

The export stores absolute onsets/offsets and per-event durations, each rounded to six
decimals. Summing durations drifted 1-3 microseconds from the absolute clock, so a legato
note cut at the next onset ended after the summed timeline and render_timeline_midi
(correctly) refused it. Seen on validation tasks 0202:cut00082, 0443:cut00079, 0639:cut00064.
"""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from src import playback as R
from src.v3 import evaluate as E

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'data/processed/taqasim_v3'
FAILED_TASKS = ('taqasim:0202:cut00082', 'taqasim:0443:cut00079', 'taqasim:0639:cut00064')


def rounded_legato_arrays():
    """Three legato notes on a 1/3 s grid, stored the way the export rounds them."""
    exact = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    onset = np.round(exact, 6)                       # 0, 0.333333, 0.666667, 1.0
    seconds = np.round(np.diff(exact), 6)            # 0.333333 each: sums to 0.999999
    return {'onset': onset, 'seconds': np.append(seconds, 0.5), 'sounding': np.append(np.diff(onset), 0.5),
            'kind': np.zeros(4, dtype=np.int8), 'pitch': np.array([0, 2, 3, 5])}


class ClockTests(unittest.TestCase):
    def test_summed_durations_drift_but_the_timeline_uses_the_absolute_clock(self):
        a = rounded_legato_arrays()
        self.assertLess(a['seconds'][:3].sum(), a['onset'][3] - a['onset'][0])  # the drift that caused the crash
        timeline = E.human_timeline(a, 0, 3, 1.0)
        self.assertEqual(timeline.duration_s, a['onset'][3] - a['onset'][0])
        self.assertEqual(max(n['offset'] for n in timeline.notes), timeline.duration_s)  # legato end = excerpt end
        with tempfile.TemporaryDirectory() as tmp:
            R.render_timeline_midi(R.join_timelines(timeline, timeline, 1.0), Path(tmp) / 'x.mid')

    def test_notes_keep_their_exact_onsets_and_lengths(self):
        a = rounded_legato_arrays()
        timeline = E.human_timeline(a, 0, 3, 2.0)
        for i, note in enumerate(timeline.notes):
            self.assertAlmostEqual(note['onset'], (a['onset'][i] - a['onset'][0]) * 2.0, places=12)
            self.assertAlmostEqual(note['offset'] - note['onset'], a['sounding'][i] * 2.0, places=12)

    def test_an_excerpt_that_reaches_the_end_of_the_performance(self):
        a = rounded_legato_arrays()
        timeline = E.human_timeline(a, 1, 4, 1.0)
        self.assertEqual(timeline.duration_s, max(n['offset'] for n in timeline.notes))


@unittest.skipUnless((PACKAGE / 'v3_manifest.json').is_file(), 'v3 package not built')
class ValidationTimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from src.v3.train import load_package
        package = load_package(PACKAGE)
        cls.by_id = {p['performance_id']: p for p in package['validation']}
        cls.tasks = json.loads((PACKAGE / 'v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']

    def test_the_three_failing_excerpts_now_render(self):
        tasks = {t['task_id']: t for t in self.tasks}
        with tempfile.TemporaryDirectory() as tmp:
            for task_id in FAILED_TASKS:
                task = tasks[task_id]
                a = self.by_id[task['performance_id']]['arrays']
                tonic = 60 if self.by_id[task['performance_id']]['maqam'] == 'Rast' else 62
                prompt = E.human_timeline(a, task['prompt_start'], task['cut'], 1.0)
                human = E.human_timeline(a, task['cut'], task['cut'] + 32, 1.0)
                lift = lambda t: R.Timeline(tuple({**n, 'pitch': n['pitch'] + tonic} for n in t.notes), t.duration_s, t.silences)
                R.render_timeline_midi(R.join_timelines(lift(prompt), lift(human), 1.0), Path(tmp) / 'join.mid',
                                       marker_s=prompt.duration_s + 1.0)

    def test_no_validation_excerpt_has_a_note_past_its_end(self):
        for task in self.tasks:
            a = self.by_id[task['performance_id']]['arrays']
            for start, end in ((task['prompt_start'], task['cut']), (task['cut'], task['cut'] + 32)):
                for stretch in (1.0, 2.0):
                    timeline = E.human_timeline(a, start, end, stretch)
                    self.assertLessEqual(max(n['offset'] for n in timeline.notes), timeline.duration_s, task['task_id'])
                    self.assertTrue(all(n['offset'] > n['onset'] for n in timeline.notes))


if __name__ == '__main__':
    unittest.main()


class AblationMeasureTests(unittest.TestCase):
    def test_endings_and_interval_profile(self):
        from src.v3.ablation_report import extra
        row = {'tokens': ['N:+0:d0', 'N:+2:d4', 'R:r1', 'N:+5:d0', 'N:+5:d0', 'N:+12:d0', '<BREAK>']}
        e = extra(row)
        self.assertEqual(e['ends_on_tonic'], 1.0)          # +12 is the tonic an octave up
        self.assertEqual((e['ends_on_fourth'], e['ends_on_fifth']), (0.0, 0.0))
        self.assertAlmostEqual(e['step_share'], 0.25)       # intervals 2, 3, 0, 7
        self.assertAlmostEqual(e['third_share'], 0.25)
        self.assertAlmostEqual(e['unison_share'], 0.25)
        self.assertAlmostEqual(e['leap_share'], 0.25)
        self.assertEqual(extra({'tokens': ['N:+7:d0']})['ends_on_fifth'], 1.0)
