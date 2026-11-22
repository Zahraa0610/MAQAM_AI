"""Shared decoding for the frozen taqasim_v1 models (LSTM and n-gram).

One sampler serves diagnostics, the listening package and the web service, so the
settings that were evaluated are exactly the settings that run in the demo.

Grammar safeguards are identical to Notebooks 05/06: PAD, BOS and UNK-pitch tokens
are never emitted, and a silence (rest/BREAK) never follows a silence. With the
default DecodingConfig the LSTM path reproduces src.lstm_model.generate exactly
for the same random stream (checked in tests).
"""

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch

from src import ngram as N
from src import taqasim_preprocessing as P


@dataclass(frozen=True)
class DecodingConfig:
    temperature: float = 1.0          # 0 = greedy (argmax)
    top_p: float = 1.0                # nucleus mass; 1 = off
    repetition_penalty: float = 1.0   # divide probability of recently used NOTE tokens; 1 = off
    repetition_window: int = 8
    register_margin: int | None = None  # semitones beyond the prompt's note range; None = off
    stop_at_eos: bool = False         # False: fixed length, EOS masked (Notebook 05/06 protocol)
    min_events_before_eos: int = 0

    def validate(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError('temperature must be finite and >= 0')
        if not 0 < self.top_p <= 1:
            raise ValueError('top_p must be in (0, 1]')
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty < 1:
            raise ValueError('repetition_penalty must be >= 1')
        if self.repetition_window < 1:
            raise ValueError('repetition_window must be >= 1')
        if self.register_margin is not None and self.register_margin < 0:
            raise ValueError('register_margin must be >= 0')
        if self.min_events_before_eos < 0:
            raise ValueError('min_events_before_eos must be >= 0')
        return self

    def as_dict(self):
        return asdict(self)


class LSTMScorer:
    """Logits for the next event from the last 64 events (each call starts from zero state)."""

    kind = 'lstm'

    def __init__(self, model, maqam):
        self.model, self.maqam_id = model.eval(), P.MAQAM_TO_ID[maqam]
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def __call__(self, history):
        context = history[-self.model.config.max_context:]
        logits = self.model(torch.tensor([context], device=self.device),
                            torch.tensor([len(context)], device=self.device),
                            torch.tensor([self.maqam_id], device=self.device))[0]
        return logits.double().cpu().numpy()


class NGramScorer:
    """Log-probabilities from an interpolated Kneser-Ney model of one maqam."""

    kind = 'ngram'

    def __init__(self, model):
        self.model = model

    def __call__(self, history):
        with np.errstate(divide='ignore'):
            return np.log(self.model.distribution(history))


def note_pitch(token):
    return int(token.split(':')[1]) if token.startswith('N:') and not token.startswith('N:UNK') else None


def generate(scorer, prompt_ids, length, token_to_id, rng, config=DecodingConfig()):
    """Sample up to `length` events after `prompt_ids`. Returns ids, ending flag and diagnostics."""
    config.validate()
    if not prompt_ids or length < 0:
        raise ValueError('Require a non-empty prompt and a nonnegative length')
    if any(not 0 <= i < len(token_to_id) for i in prompt_ids):
        raise ValueError('Prompt token outside the frozen vocabulary')
    if any(i in (token_to_id[P.PAD], token_to_id[P.EOS]) for i in prompt_ids):
        raise ValueError('PAD/EOS are not valid prompt events')
    id_to_token = {i: t for t, i in token_to_id.items()}
    allowed, silence, eos = N.generation_masks(token_to_id)
    is_note = np.array([note_pitch(id_to_token[i]) is not None for i in range(len(token_to_id))])
    fixed = allowed.copy()
    if config.register_margin is not None:
        prompt_pitches = [p for p in (note_pitch(id_to_token[i]) for i in prompt_ids) if p is not None]
        if not prompt_pitches:
            raise ValueError('Register guard needs at least one prompt note')
        low, high = min(prompt_pitches) - config.register_margin, max(prompt_pitches) + config.register_margin
        for i in range(len(token_to_id)):
            pitch = note_pitch(id_to_token[i])
            if pitch is not None and not low <= pitch <= high:
                fixed[i] = False
    history, result, eos_mass, ended = list(prompt_ids), [], [], False
    for _ in range(length):
        logits = np.asarray(scorer(history), dtype=float).copy()
        mask = fixed.copy()
        if silence[history[-1]]:
            mask &= ~silence
        can_end = config.stop_at_eos and len(result) >= config.min_events_before_eos
        if not can_end:
            finite = np.where(np.isfinite(logits), logits, -np.inf)
            raw = np.exp(finite - finite.max())
            eos_mass.append(float(raw[eos].sum() / raw.sum()))
            mask &= ~eos
        if config.repetition_penalty > 1:
            for token in set(history[-config.repetition_window:]):
                if is_note[token]:
                    logits[token] -= math.log(config.repetition_penalty)
        permitted = np.where(mask, logits, -np.inf)
        if not np.isfinite(permitted).any():
            raise RuntimeError('No permitted event has probability mass')
        if config.temperature == 0:
            choice = int(np.argmax(permitted))
        else:
            q = np.exp((permitted - permitted.max()) / config.temperature)
            if config.top_p < 1:
                q = q / q.sum()
                order = np.argsort(-q, kind='stable')
                keep = np.cumsum(q[order]) - q[order] < config.top_p  # keeps the token that crosses p
                support = np.zeros(len(q), dtype=bool)
                support[order[keep]] = True
                q = np.where(support, q, 0.0)
            choice = int(rng.choice(len(q), p=q / q.sum()))
        if eos[choice]:
            ended = True
            break
        result.append(choice)
        history.append(choice)
    return {'ids': result, 'ended_with_eos': ended,
            'mean_masked_eos_probability': float(np.mean(eos_mass)) if eos_mass else 0.0}
