"""Shareable listening ZIP, ratings from shared sheets, diagnostics and comparison helpers."""

import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np

from src import playback as R
from src.v3 import bayati_diagnostics as D
from src.v3 import compare as C
from src.v3 import listening_analysis as A
from src.v3 import share_listening as S

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = ('human_reference', 'lstm_v1', 'lstm_v2', 'lstm_v3')


def mini_package(folder, tasks=2):
    """A real-format package: answer key, empty rating sheet and tiny WAVs."""
    folder = Path(folder)
    key, sheet = [], []
    for task in range(1, tasks + 1):
        stimuli = folder / 'stimuli' / f'task{task:02d}'
        R.write_wav(stimuli / 'prompt_only.wav', np.sin(np.linspace(0, 50, 800)))
        for label, system in zip('ABCD', SYSTEMS[task % 4:] + SYSTEMS[:task % 4]):
            R.write_wav(stimuli / f'{label}.wav', np.sin(np.linspace(0, 10 + task + ord(label), 800)))
            key.append({'task': task, 'label': label, 'system': system, 'maqam': 'Bayati' if task == 1 else 'Rast'})
            sheet.append({'rater': '', 'task': task, 'maqam': key[-1]['maqam'], 'label': label,
                          **{c: '' for c in S.CRITERIA}, 'comments': ''})
    (folder / 'PRIVATE_answer_key.json').write_text(json.dumps({'stimuli': key}), encoding='utf-8')
    with (folder / 'rating_sheet.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    return folder


class ShareListeningTests(unittest.TestCase):
    def test_zip_is_blind_complete_and_byte_identical(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = mini_package(Path(tmp) / 'pkg')
            result = S.run(package, Path(tmp) / 'share.zip', Path(tmp) / 'private.json')
            with zipfile.ZipFile(result['zip']) as archive:
                names = archive.namelist()
                self.assertFalse([n for n in names if 'PRIVATE' in n or n.endswith(('.json', '.mid'))])
                self.assertEqual({i.date_time for i in archive.infolist()}, {S.FIXED_TIME})
                self.assertEqual(sum(n.endswith(('A.wav', 'B.wav', 'C.wav', 'D.wav')) for n in names), 8)
                self.assertEqual(archive.read(f'{S.ROOT_DIR}/excerpt_01/B.wav'),
                                 (package / 'stimuli/task01/B.wav').read_bytes())
                text = archive.read(f'{S.ROOT_DIR}/rating_sheet.csv').decode('utf-8-sig')
                for system in SYSTEMS:
                    self.assertNotIn(system, text)
            private = json.loads((Path(tmp) / 'private.json').read_text(encoding='utf-8'))
            self.assertEqual(len(private['stimuli']), 8)

    def test_metadata_chunks_and_filled_sheets_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = mini_package(Path(tmp) / 'pkg')
            wav = package / 'stimuli/task02/C.wav'
            data = bytearray(wav.read_bytes())
            data += b'LIST' + (8).to_bytes(4, 'little') + b'INFOtest'
            data[4:8] = (len(data) - 8).to_bytes(4, 'little')
            wav.write_bytes(bytes(data))
            with self.assertRaises(RuntimeError):
                S.run(package, Path(tmp) / 'share.zip', Path(tmp) / 'private.json')
        with tempfile.TemporaryDirectory() as tmp:
            package = mini_package(Path(tmp) / 'pkg')
            sheet = (package / 'rating_sheet.csv').read_text(encoding='utf-8').replace(',1,Bayati,A,,', ',1,Bayati,A,4,', 1)
            (package / 'rating_sheet.csv').write_text(sheet, encoding='utf-8')
            with self.assertRaises(RuntimeError):
                S.run(package, Path(tmp) / 'share.zip', Path(tmp) / 'private.json')

    def test_returned_shared_sheets_are_analysed_with_the_private_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = mini_package(Path(tmp) / 'pkg')
            result = S.run(package, Path(tmp) / 'share.zip', Path(tmp) / 'private.json')
            with zipfile.ZipFile(result['zip']) as archive:
                blank = archive.read(f'{S.ROOT_DIR}/rating_sheet.csv').decode('utf-8-sig').splitlines()
            key = {(s['task'], s['label']): s['system']
                   for s in json.loads((package / 'PRIVATE_answer_key.json').read_text(encoding='utf-8'))['stimuli']}
            sheets = []
            for rater in ('a', 'b', 'c'):
                rows = list(csv.DictReader(blank))
                for r in rows:
                    score = '4' if key[(int(r['excerpt']), r['version'])] == 'lstm_v3' else '3'
                    r.update({'rater': rater, **{c: score for c in S.CRITERIA}})
                path = Path(tmp) / f'{rater}.csv'
                with path.open('w', newline='', encoding='utf-8') as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                sheets.append(path)
            report = A.run(package / 'PRIVATE_answer_key.json', sheets, out=tmp)
            self.assertEqual(report['summary']['all']['lstm_v3']['overall'], 4.0)
            self.assertTrue(report['decision']['selectable'])


class DiagnosticHelperTests(unittest.TestCase):
    def test_phrase_final_notes_and_degree_shares(self):
        arrays = {'kind': np.array([0, 0, 2, 0, 1, 0, 0])}
        self.assertEqual(D.phrase_final_indices(arrays), [1, 6])
        shares = D.degree_shares([0, 0, 7, 5, 9])
        self.assertAlmostEqual(shares['tonic'], 0.4)
        self.assertAlmostEqual(shares['5th'], 0.2)
        self.assertAlmostEqual(shares['other'], 0.2)
        self.assertEqual(shares['n'], 5)

    def test_comparison_token_measures_separate_window_and_phrase_endings(self):
        tokens = ['N:+0:d1', 'N:+7:d2', '<BREAK>', 'N:+1:d1', 'N:+12:d1', 'R:r1', 'N:+7:d1']
        m = C.token_measures({'tokens': tokens, 'maqam': 'Bayati'})
        self.assertEqual(m['window_final_tonic'], 0.0)   # last note is the 5th
        self.assertEqual(m['phrase_final_tonic'], 0.0)   # the only phrase end (+7 before <BREAK>) is the 5th
        self.assertEqual(m['phrase_finals'], 1)
        self.assertAlmostEqual(m['rare_share'], 0.2)     # +1 of five notes
        self.assertAlmostEqual(m['fifth_share'], 0.4)


@unittest.skipUnless((ROOT / C.BASELINES).is_file(), 'baselines not generated')
class BaselineRecordTests(unittest.TestCase):
    def test_baselines_are_seed_controlled_validation_rows(self):
        rows = [json.loads(l) for l in (ROOT / C.BASELINES).read_text(encoding='utf-8').splitlines()]
        self.assertEqual({r['seed'] for r in rows}, {42, 43})
        self.assertEqual({r['stretch'] for r in rows}, {1.0, 2.0})
        self.assertEqual({r['model'] for r in rows}, {'lstm_v1_original', 'lstm_v1_paced', 'lstm_v2_original', 'lstm_v2_paced'})
        tasks = json.loads((ROOT / 'data/processed/taqasim_v3/v3_validation_tasks.json').read_text(encoding='utf-8'))['tasks']
        self.assertEqual({r['task_id'] for r in rows}, {t['task_id'] for t in tasks})
        paced = {(r['task_id'], r['seed'], r['stretch'], r['model'].split('_')[1]): r['tokens'] for r in rows if r['model'].endswith('paced')}
        original = {(r['task_id'], r['seed'], r['stretch'], r['model'].split('_')[1]): r['tokens'] for r in rows if r['model'].endswith('original')}
        self.assertEqual(paced, original)   # pace matching changes timing only, never the notes


if __name__ == '__main__':
    unittest.main()
