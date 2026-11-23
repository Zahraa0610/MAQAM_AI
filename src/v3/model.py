"""Maqam- and tempo-conditioned causal LSTM over v3 tokens, plus grammar-safe sampling."""

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn

from src.v3 import representation as V


@dataclass
class V3Config:
    vocab_size: int = 87
    pad_id: int = 0
    bos_id: int = 1
    tempo_ids: int = V.TEMPO_BUCKETS + 1
    maqams: int = 2
    token_dim: int = 128
    condition_dim: int = 16
    hidden_dim: int = 384
    layers: int = 2
    dropout: float = 0.3
    use_tempo: bool = True


class V3LSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.token_dim, padding_idx=config.pad_id)
        self.maqam_embedding = nn.Embedding(config.maqams, config.condition_dim)
        self.tempo_embedding = nn.Embedding(config.tempo_ids, config.condition_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.lstm = nn.LSTM(config.token_dim + 2 * config.condition_dim, config.hidden_dim, config.layers,
                            batch_first=True, dropout=config.dropout if config.layers > 1 else 0.0)
        self.projection = nn.Linear(config.hidden_dim, config.vocab_size)

    def forward(self, tokens, tempo, maqam, state=None):
        """tokens/tempo: [batch, time]; maqam: [batch]. Returns logits [batch, time, vocab] and state."""
        if not self.config.use_tempo:
            tempo = torch.zeros_like(tempo)
        x = torch.cat((self.dropout(self.token_embedding(tokens)), self.tempo_embedding(tempo),
                       self.maqam_embedding(maqam)[:, None, :].expand(-1, tokens.shape[1], -1)), dim=-1)
        output, state = self.lstm(x, state)
        logits = self.projection(self.dropout(output))
        logits[..., [self.config.pad_id, self.config.bos_id]] = -1e4  # never predicted
        return logits, state


def save(model, path, metadata):
    torch.save({'config': asdict(model.config), 'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                'metadata': metadata}, path)


def load(path, device='cpu', expected_vocabulary_sha256=None):
    payload = torch.load(path, map_location=device, weights_only=True)
    if expected_vocabulary_sha256 and payload['metadata'].get('vocabulary_sha256') != expected_vocabulary_sha256:
        raise ValueError('v3 checkpoint vocabulary fingerprint mismatch')
    model = V3LSTM(V3Config(**payload['config'])).to(device)
    model.load_state_dict(payload['state_dict'])
    return model.eval(), payload['metadata']


def grammar_masks(vocab):
    kinds = V.token_kinds(vocab)
    eos = np.zeros(len(vocab), dtype=bool)
    eos[vocab[V.EOS]] = True
    return kinds, eos


@torch.inference_mode()
def generate(model, prompt_ids, prompt_tempo, maqam, vocab, events, rng, *, temperature=1.0, top_p=1.0,
             tempo_mode='lock', stats=None, register=None, stop_at_eos=False, stop_at_break_after=None):
    """Sample `events` musical events (a note = pitch + duration tokens) after a prompt.

    tempo_mode 'lock' keeps the prompt's final tempo bucket as the condition (the user's pace);
    'dynamic' recomputes the causal local tempo from generated durations (as in training).
    register = (low, high) pitch offsets allowed, or None. Grammar: a pitch is always followed
    by a duration; silences never follow silences; PAD/BOS/UNK are never emitted.
    stop_at_break_after=N (diagnostic option, default off): end at the model's own first phrase break
    (B:* token) once at least N events exist; `events` remains the hard maximum.
    """
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError('temperature must be > 0 and top_p in (0, 1]')
    model.eval()
    device = next(model.parameters()).device
    kinds, eos = grammar_masks(vocab)
    id_to_token = {i: t for t, i in vocab.items()}
    unk = vocab['P:UNK']
    allowed_pitch = kinds == 1
    allowed_pitch[unk] = False
    if register is not None:
        for token, i in vocab.items():
            if kinds[i] == 1 and token != 'P:UNK' and not register[0] <= int(token[2:]) <= register[1]:
                allowed_pitch[i] = False
    maqam_t = torch.tensor([V.MAQAM_TO_ID[maqam]], device=device)
    logits, state = model(torch.tensor([list(prompt_ids)], device=device),
                          torch.tensor([list(prompt_tempo)], device=device), maqam_t)
    last = logits[0, -1].float().cpu().numpy()
    tempo_now = int(prompt_tempo[-1]) if len(prompt_tempo) else 0
    previous = id_to_token[int(prompt_ids[-1])]
    produced, out, ended = 0, [], False
    iois = []  # dynamic tempo history starts from the prompt's own (decoded) durations
    if tempo_mode == 'dynamic' and stats is not None:
        for i in prompt_ids:
            t = id_to_token[int(i)]
            if t.startswith('D:'):
                iois.append(stats['note_medians_s'][int(t[2:4]) - 1])
            elif t.startswith('B:'):
                iois = []
    while produced < events:
        if previous.startswith('P:'):
            mask = kinds == 2
        else:
            mask = allowed_pitch.copy()
            if not previous.startswith(('R:', 'B:')):
                mask |= (kinds == 3) | (kinds == 4)
            if stop_at_eos and produced > 0:
                mask |= eos
        logits_np = np.where(mask, last, -np.inf) / temperature
        q = np.exp(logits_np - logits_np.max())
        q /= q.sum()
        if top_p < 1:
            order = np.argsort(-q, kind='stable')
            keep = np.cumsum(q[order]) - q[order] < top_p
            support = np.zeros(len(q), dtype=bool)
            support[order[keep]] = True
            q = np.where(support, q, 0.0)
            q /= q.sum()
        choice = int(rng.choice(len(q), p=q))
        token = id_to_token[choice]
        if eos[choice]:
            ended = True
            break
        out.append(token)
        if not token.startswith('P:'):
            produced += 1
        if stop_at_break_after is not None and token.startswith('B:') and produced >= stop_at_break_after:
            break
        if tempo_mode == 'dynamic' and token.startswith('B:'):
            iois = []
        if tempo_mode == 'dynamic' and stats is not None and token.startswith('D:'):
            iois.append(stats['note_medians_s'][int(token[2:4]) - 1])
            if len(iois) >= V.TEMPO_MIN_NOTES:
                tempo_now = int(V.tempo_ids(np.array([float(np.median(iois[-V.TEMPO_WINDOW:]))]), stats)[0])
        logits, state = model(torch.tensor([[choice]], device=device), torch.tensor([[tempo_now]], device=device),
                              maqam_t, state)
        last = logits[0, -1].float().cpu().numpy()
        previous = token
    return {'tokens': out, 'ended_with_eos': ended}


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def bits(nats):
    return nats / math.log(2)
