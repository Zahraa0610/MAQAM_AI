"""Serve a trained taqasim_v3 checkpoint from uploaded-MIDI events (used by src/inference.py).

The upload is converted exactly as for v1 (monophonic reduction, tonic transposition,
src.taqasim_preprocessing.encode_events). Those events are then encoded with the frozen
v3 vocabulary and statistics; nothing is fitted on uploads. The checkpoint's vocabulary
fingerprint must match data/processed/taqasim_v3/v3_vocabulary.json.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from src import playback as R
from src.v3 import representation as V
from src.v3.model import generate, load

VOCABULARY = Path('data/processed/taqasim_v3/v3_vocabulary.json')


def events_to_performance(events, maqam):
    """encode_events() dicts -> the columnar layout read by V.performance_arrays."""
    keys = ('kind', 'pitch_offset', 'duration_s', 'onset_s', 'offset_s', 'duration_basis')
    return {'maqam': maqam, 'events': {k: [e[k] for e in events] for k in keys}}


class V3Generator:
    def __init__(self, root, checkpoint, tempo_mode='lock'):
        root = Path(root)
        vocab_bytes = (root / VOCABULARY).read_bytes()
        self.vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
        vocabulary = json.loads(vocab_bytes)
        self.vocab, self.stats = vocabulary['token_to_id'], vocabulary['stats']
        self.model, metadata = load(root / checkpoint, expected_vocabulary_sha256=self.vocab_sha)
        if metadata.get('test_set_used'):
            raise RuntimeError('Checkpoint reports test-set use')
        if tempo_mode not in ('lock', 'dynamic'):
            raise ValueError('tempo_mode must be lock or dynamic')
        self.tempo_mode = tempo_mode

    def prompt(self, events, maqam, max_events=64):
        arrays = V.performance_arrays(events_to_performance(events, maqam))
        start = max(0, len(events) - max_events)
        ids, tempo = V.encode(arrays, self.vocab, self.stats, 1.0, start, len(events), bos=start == 0)
        offsets = [int(p) for p, k in zip(arrays['pitch'][start:], arrays['kind'][start:]) if k == 0]
        return ids, tempo, offsets

    def continue_events(self, events, maqam, length, rng, temperature=1.0, top_p=1.0, register_margin=None):
        """Returns (v3 tokens, Timeline with absolute MIDI pitches in the model's tonic, ended flag)."""
        ids, tempo, offsets = self.prompt(events, maqam)
        register = (min(offsets) - register_margin, max(offsets) + register_margin) if register_margin is not None else None
        g = generate(self.model, ids, tempo, maqam, self.vocab, length, rng, temperature=max(temperature, 1e-3),
                     top_p=top_p, tempo_mode=self.tempo_mode, stats=self.stats, register=register)
        notes, silences, total = V.decode(g['tokens'], self.stats, maqam)
        return g['tokens'], R.Timeline(tuple(notes), total, tuple(silences)), g['ended_with_eos']


def pseudo_v1_tokens(tokens):
    return V.events_to_v1_like(tokens)


def rng_for(seed, index):
    return np.random.default_rng([int(seed), index])
