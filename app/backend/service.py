"""Artifact status plus a lazily loaded continuation engine (src.inference).

Status checks never deserialize model files. The engine (torch, checkpoints,
frozen vocabulary) is created on the first generation request and reused.
"""

import base64
import binascii
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading

from .schemas import ArtifactStatus, Capabilities, ModelStatus, StudioStatus

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# MAQAM_INFERENCE_CONFIG selects another config file (e.g. inference_config.demo_v3.json) without editing the
# production default; unset = the unchanged inference_config.json.
# A relative value is resolved against this folder (app/backend/).
CONFIG_PATH = Path(__file__).resolve().parent / (os.environ.get('MAQAM_INFERENCE_CONFIG') or 'inference_config.json')
LIMITATIONS = [
    'Playback defaults to 12-tone MIDI keys. Optional experimental maqam tuning uses provisional offsets that '
    'have not been reviewed by an Arabic music expert.',
    'Note lengths come from learned duration classes (16 with articulation for the LSTM, 8 for the n-gram); '
    'dynamics are not reproduced (velocity is fixed).',
    'Generated continuations have not yet been rated in a formal blind study by Arabic music experts.',
]


class InferenceUnavailable(RuntimeError):
    pass


class RequestRejected(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class InferenceService:
    def __init__(self, root: Path = PROJECT_ROOT, config: dict | None = None, engine_factory=None):
        self.root = Path(root)
        self.config = config if config is not None else load_config()
        self._engine_factory = engine_factory
        self._engine = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------ status (read-only)

    def _artifact(self, key: str, label: str, relative: str) -> ArtifactStatus:
        path = self.root / relative
        readable = False
        try:
            with path.open('rb') as stream:
                readable = bool(stream.read(1))
        except OSError:
            pass
        return ArtifactStatus(key=key, label=label, present=path.is_file(), readable=readable)

    def runtime_available(self) -> bool:
        return self._engine_factory is not None or importlib.util.find_spec('torch') is not None

    def status(self) -> StudioStatus:
        vocabulary = self._artifact('vocabulary', 'Frozen vocabulary', 'data/processed/taqasim_v1/vocabulary.json')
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
        decoder = self._artifact('duration_decoder', 'Duration decoder profile',
                                 'models/playback_duration_v1/decoder_profile.json')
        models = []
        for spec in self.visible_specs():
            if spec['kind'] in ('lstm', 'lstm_v3'):
                files = [('weights', 'LSTM weights', spec['path'])]
                metadata_path = str(Path(spec['path']).parent / 'report.json')
            elif spec['kind'] == 'motion_product':
                folder = Path(spec['path'])
                files = [(f'{rep}_{m}', f'{rep} n-gram ({m})', str(folder / f'{rep}_{m}_order4.json.gz'))
                         for rep in ('pitch', 'interval') for m in ('rast', 'bayati')]
                files += [(f'{rep}_space', f'{rep} space', str(folder / f'{rep}_space.json.gz')) for rep in ('pitch', 'interval')]
                metadata_path = str(folder / 'metadata.json')
            else:
                files = [('rast', 'Rast model', 'models/ngram_v1/rast_order4.json.gz'),
                         ('bayati', 'Bayati model', 'models/ngram_v1/bayati_order4.json.gz')]
                metadata_path = 'models/ngram_v1/metadata.json'
            expected_hash = vocab_hash
            if spec['kind'] == 'lstm_v3':  # v3 uses its own frozen vocabulary (data/processed/taqasim_v3)
                files.append(('v3_vocabulary', 'v3 vocabulary', 'data/processed/taqasim_v3/v3_vocabulary.json'))
                try:
                    expected_hash = hashlib.sha256((self.root / 'data/processed/taqasim_v3/v3_vocabulary.json').read_bytes()).hexdigest()
                except OSError:
                    expected_hash = None
            artifacts = [self._artifact(*entry) for entry in files]
            metadata = self._artifact('metadata', 'Saved model metadata', metadata_path)
            try:
                saved = json.loads((self.root / metadata_path).read_bytes())
                metadata.integrity = ('verified' if expected_hash and saved['vocabulary_sha256'] == expected_hash else 'mismatch')
            except (OSError, ValueError, KeyError, TypeError):
                metadata.integrity = 'unavailable'
            artifacts.extend([metadata, vocabulary.model_copy(), decoder.model_copy()])
            available = all(a.readable for a in artifacts) and metadata.integrity == 'verified'
            models.append(ModelStatus(id=spec['id'], label=spec['label'], artifacts_available=available,
                                      inference_enabled=available and self.runtime_available(), artifacts=artifacts))
        enabled = any(m.inference_enabled for m in models)
        capabilities = Capabilities(midi_upload=enabled, generation=enabled, playback=enabled,
                                    midi_export=enabled, wav_export=enabled)
        blockers = [] if enabled else ['Model artifacts or the PyTorch runtime are not available to the API.']
        return StudioStatus(vocabulary_size=vocab_size, capabilities=capabilities, models=models,
                            blockers=blockers + LIMITATIONS)

    # ------------------------------------------------------------ generation

    def engine(self):
        with self._lock:
            if self._engine is None:
                try:
                    self._engine = (self._engine_factory or self._default_engine)()
                except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
                    raise InferenceUnavailable(f'The generation engine could not start: {error}') from error
            return self._engine

    def _default_engine(self):
        from src import generation as G
        from src import inference as I
        import torch
        torch.set_num_threads(2)
        models = [I.ModelSpec(m['id'], m['label'], m['kind'], m.get('path', '')) for m in self.config['models']]
        presets = {name: G.DecodingConfig(**values).validate() for name, values in self.config['presets'].items()}
        rhythm = self.config.get('rhythm_match', {})
        return I.ContinuationService(self.root, models, self.config['default_model'], presets,
                                     self.config['default_preset'], rhythm_match=rhythm.get('default', True),
                                     rhythm_strength=rhythm.get('strength', 1.0),
                                     rhythm_max_factor=rhythm.get('max_factor', 2.5))

    def visible_specs(self) -> list:
        """Models shown in the studio. Hidden models stay loadable by id (internal fallback, research)."""
        return [m for m in self.config['models'] if not m.get('hidden')]

    def options(self) -> dict:
        described = self.engine().describe()
        extra = {m['id']: m for m in self.visible_specs()}
        described['models'] = [{**m, **({'description': extra[m['id']]['description']} if 'description' in extra[m['id']] else {}),
                                **({'rhythm_match_default': extra[m['id']]['rhythm_match_default']}
                                   if 'rhythm_match_default' in extra[m['id']] else {})}
                               for m in described['models'] if m['id'] in extra]
        return described

    @staticmethod
    def _decode(request) -> bytes:
        try:
            return base64.b64decode(request.midi_base64, validate=True)
        except (binascii.Error, ValueError) as error:
            raise RequestRejected('invalid_encoding', 'The MIDI file was not sent as valid base64.') from error

    def analyze_tonic(self, request) -> dict:
        """Tonic evidence for an upload (a hint for the studio's tonic menu; no generation)."""
        data = self._decode(request)
        engine = self.engine()
        try:
            return engine.analyze_tonic(data, request.maqam)
        except ValueError as error:
            code = getattr(error, 'code', None)
            if code is None:
                raise
            raise RequestRejected(code, str(error)) from error

    def generate(self, request) -> dict:
        data = self._decode(request)
        engine = self.engine()
        try:
            rhythm_match = request.rhythm_match
            if rhythm_match is None:   # same per-model default as the studio (v3 follows tempo itself)
                spec = next((m for m in self.config['models'] if m['id'] == (request.model or self.config['default_model'])), {})
                rhythm_match = spec.get('rhythm_match_default')
            return engine.continue_midi(data, request.maqam, request.model, request.preset, request.temperature,
                                        request.length, request.candidates, request.seed, request.tonic_pitch_class,
                                        rhythm_match)
        except ValueError as error:
            code = getattr(error, 'code', None)
            if code is None:
                raise
            raise RequestRejected(code, str(error)) from error
