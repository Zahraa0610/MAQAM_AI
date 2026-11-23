"""Teammate transfer ZIPs must never carry private, raw or secret files."""

import unittest

from src import team_transfer as T


class TeamTransferTests(unittest.TestCase):
    def test_refuses_private_raw_and_secret_paths(self):
        for path in ['models/v3/listening_round2/package/PRIVATE_answer_key.json',
                     'models/v3/v3_main/evaluation/share_manifest.json',
                     'models/listening_eval_v1/stimuli/a.mid', 'data/raw/taqasim/taqasim_midi.zip',
                     'data/processed/taqasim_v1/performances.jsonl', 'data/processed/taqasim_v3/v3_train.jsonl',
                     '.env', 'app/backend/.venv/x.py', 'models/playback_duration_v1/wav/a.wav', 'ratings2/a.csv']:
            with self.subTest(path), self.assertRaises(ValueError):
                T.check(path)

    def test_allow_list_is_clean(self):
        for path in T.MODEL_FILES:
            T.check(path)  # raises if anything in the allow-list is forbidden
        self.assertTrue(T.REQUIRED <= set(T.MODEL_FILES))
        self.assertIn('models/lstm_v1/training_state.pt', T.MODEL_FILES)

    def test_code_snapshot_rules(self):
        for path in ['src/listening_package.py', 'src/v3/share_listening.py', 'app/backend/main.py']:
            T.check_code(path)
        for path in ['models/v3/v3_main/best.pt', 'data/processed/taqasim_v1/vocabulary.json', '.env',
                     'dist/maqam_v3_colab_bundle.zip', 'x/PRIVATE_answer_key.json']:
            with self.subTest(path), self.assertRaises(ValueError):
                T.check_code(path)

    def test_secret_scanner(self):
        self.assertIsNotNone(T.SECRET_TEXT.search(b'key = "sk-' + b'a' * 30 + b'"'))
        self.assertIsNone(T.SECRET_TEXT.search(b'{"vocabulary_sha256": "25337377dd5b897d"}'))


if __name__ == '__main__':
    unittest.main()
