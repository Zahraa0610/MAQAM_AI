"""The final-evaluation script must keep the test split closed until the frozen manifest is approved."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from src import final_evaluation as F


class TestSplitGuard(unittest.TestCase):
    def test_unapproved_manifest_refuses_the_test_split(self):
        manifest = json.loads(F.MANIFEST.read_text(encoding='utf-8'))
        if len(manifest.get('approved_by') or []) >= 2:
            self.skipTest('manifest already approved')
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, 'not been approved'):
                F.run('test', Path(d) / 'out')
            self.assertFalse((Path(d) / 'out').exists())

    def test_wrong_confirmation_hash_refuses_even_when_approved(self):
        manifest = json.loads(F.MANIFEST.read_text(encoding='utf-8'))
        manifest['approved_by'] = ['a', 'b']
        with tempfile.TemporaryDirectory() as d:
            fake = Path(d) / 'manifest.json'
            fake.write_text(json.dumps(manifest), encoding='utf-8')
            with mock.patch.object(F, 'MANIFEST', fake), self.assertRaisesRegex(RuntimeError, 'SHA-256'):
                F.run('test', Path(d) / 'out', confirm='0' * 64)

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(RuntimeError, 'never overwritten'):
                F.run('validation', d)


if __name__ == '__main__':
    unittest.main()
