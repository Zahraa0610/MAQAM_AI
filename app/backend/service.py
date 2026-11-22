"""Read-only artifact adapter. Deliberately never imports or loads ML models.

Future integration points (not called in Phase 1):
src.ngram.load / generate; src.lstm_model.load_checkpoint / generate;
src.taqasim_preprocessing.event_token; src.playback.render_tokens_midi.
An upload needs reviewed tonic, monophony, tuning and frozen-vocabulary handling
before those functions can safely receive its events.
"""

import hashlib
import json
from pathlib import Path

from .schemas import ArtifactStatus, Capabilities, ModelStatus, StudioStatus

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BLOCKERS = [
    'Uploaded MIDI needs reviewed tonic and frozen-vocabulary conversion.',
    'Quarter-tone interpretation and playback tuning are not implemented.',
    'Generation, playback and export are not connected to the studio yet.',
]


class InferenceUnavailable(RuntimeError):
    pass


class InferenceService:
    def __init__(self, root: Path = PROJECT_ROOT):
        self.root = root

    def _artifact(self, key: str, label: str, relative: str) -> ArtifactStatus:
        path = self.root / relative
        readable = False
        try:
            with path.open('rb') as stream:
                readable = bool(stream.read(1))
        except OSError:
            pass
        return ArtifactStatus(key=key, label=label, present=path.is_file(), readable=readable)

    def status(self) -> StudioStatus:
        vocabulary = self._artifact('vocabulary', 'Frozen vocabulary',
                                    'data/processed/taqasim_v1/vocabulary.json')
        vocab_size, vocab_hash = None, None
        try:
            content = (self.root / 'data/processed/taqasim_v1/vocabulary.json').read_bytes()
            entries = json.loads(content)['token_to_id']
            if not isinstance(entries, dict) or len(entries) != 374:
                raise ValueError('Unexpected frozen vocabulary')
            if sorted(entries.values()) != list(range(374)):
                raise ValueError('Unexpected token IDs')
            vocab_size = len(entries)
            vocab_hash = hashlib.sha256(content).hexdigest()
            vocabulary.integrity = 'verified'
        except (OSError, ValueError, KeyError, TypeError):
            vocabulary.integrity = 'unavailable'

        models = []
        definitions = [
            ('lstm', 'LSTM', 'models/lstm_v1/report.json', [
                ('weights', 'LSTM weights', 'models/lstm_v1/best.pt'),
            ]),
            ('ngram', 'n-gram', 'models/ngram_v1/metadata.json', [
                ('rast', 'Rast model', 'models/ngram_v1/rast_order4.json.gz'),
                ('bayati', 'Bayati model', 'models/ngram_v1/bayati_order4.json.gz'),
            ]),
        ]
        for model_id, label, metadata_path, files in definitions:
            artifacts = [self._artifact(*entry) for entry in files]
            metadata = self._artifact('metadata', 'Saved model metadata', metadata_path)
            try:
                saved = json.loads((self.root / metadata_path).read_bytes())
                metadata.integrity = ('verified' if vocab_hash and
                                      saved['vocabulary_sha256'] == vocab_hash else 'mismatch')
            except (OSError, ValueError, KeyError, TypeError):
                metadata.integrity = 'unavailable'
            artifacts.extend([metadata, vocabulary.model_copy()])
            available = all(a.readable for a in artifacts) and metadata.integrity == 'verified'
            models.append(ModelStatus(id=model_id, label=label, artifacts_available=available,
                                      artifacts=artifacts))
        return StudioStatus(vocabulary_size=vocab_size, capabilities=Capabilities(),
                            models=models, blockers=BLOCKERS)

    def generate(self) -> None:
        raise InferenceUnavailable(
            'Live generation is in development. MIDI-to-model conversion and tuning '
            'must be reviewed before uploaded melodies can be continued.'
        )
