"""Small causal, maqam-conditioned next-event LSTM for frozen taqasim_v1."""

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import ngram as N
from src import taqasim_preprocessing as P


@dataclass
class ModelConfig:
    vocab_size: int = 374
    pad_id: int = 0
    bos_id: int = 1
    token_dim: int = 64
    maqam_dim: int = 8
    hidden_dim: int = 128
    layers: int = 1
    dropout: float = 0.2
    max_context: int = 64


class MaqamLSTM(nn.Module):
    """Right-padded contexts -> logits at the final real input, never at padding.

    Each window starts with zero recurrent state, so no history older than 64
    events can reach the prediction. Forward recurrence is unidirectional.
    """

    def __init__(self, config):
        super().__init__()
        if config.max_context != 64 or config.layers not in (1, 2):
            raise ValueError("Use 64-event context and one or two causal layers")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.token_dim, padding_idx=config.pad_id)
        self.maqam_embedding = nn.Embedding(2, config.maqam_dim)
        self.dropout = nn.Dropout(config.dropout)
        self.lstm = nn.LSTM(config.token_dim + config.maqam_dim, config.hidden_dim,
                            config.layers, batch_first=True,
                            dropout=config.dropout if config.layers > 1 else 0)
        self.projection = nn.Linear(config.hidden_dim, config.vocab_size)

    def _hidden(self, tokens, maqams):
        embedding = self.dropout(self.token_embedding(tokens))
        condition = self.maqam_embedding(maqams)[:, None, :].expand(-1, tokens.shape[1], -1)
        output, _ = self.lstm(torch.cat((embedding, condition), dim=-1))
        return output

    def _project(self, output):
        logits = self.projection(self.dropout(output))
        # Same prediction support as the baseline: PAD/BOS cannot be targets.
        forbidden = torch.zeros(self.config.vocab_size, dtype=torch.bool, device=logits.device)
        forbidden[[self.config.pad_id, self.config.bos_id]] = True
        return logits.masked_fill(forbidden, -1e9)

    def sequence_logits(self, tokens, maqams):
        """Causal logits for testing; no target or future position is an input."""
        return self._project(self._hidden(tokens, maqams))

    def forward(self, tokens, lengths, maqams):
        if tokens.ndim != 2 or tokens.shape[1] > self.config.max_context:
            raise ValueError("Require batch x time inputs with at most 64 events")
        if lengths.shape != (len(tokens),) or maqams.shape != (len(tokens),):
            raise ValueError("One context length and maqam ID required per row")
        if (lengths < 1).any() or (lengths > tokens.shape[1]).any():
            raise ValueError("Invalid context lengths")
        output = self._hidden(tokens, maqams)
        return self._project(output[torch.arange(len(tokens), device=tokens.device), lengths - 1])


def save_checkpoint(model, path, metadata):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": asdict(model.config), "state_dict": model.state_dict(),
                "metadata": metadata}, path)
    return path


def load_checkpoint(path, device="cpu", expected_vocabulary_sha256=None):
    payload = torch.load(path, map_location=device, weights_only=True)
    if (expected_vocabulary_sha256 is not None
            and payload["metadata"].get("vocabulary_sha256") != expected_vocabulary_sha256):
        raise ValueError("Checkpoint vocabulary fingerprint mismatch")
    model = MaqamLSTM(ModelConfig(**payload["config"])).to(device)
    model.load_state_dict(payload["state_dict"])
    return model.eval(), payload["metadata"]


@torch.inference_mode()
def generate(model, prompt_ids, maqam_id, length, token_to_id, rng,
             temperature=1.0, stop_at_eos=False):
    """Recompute each capped context; match baseline grammar and fixed-length policy.

    Free generation consumes EOS and returns an ending flag, without emitting EOS
    as a musical event. Sampling uses a caller-owned NumPy random stream.
    """
    if not prompt_ids or length < 0 or temperature < 0 or not np.isfinite(temperature):
        raise ValueError("Require a prompt, nonnegative length and finite nonnegative temperature")
    if maqam_id not in (0, 1) or any(i < 0 or i >= len(token_to_id) for i in prompt_ids):
        raise ValueError("Invalid maqam or prompt token ID")
    if any(i in (token_to_id[P.PAD], token_to_id[P.EOS]) for i in prompt_ids):
        raise ValueError("PAD/EOS are not valid prompt events")
    model.eval()
    device = next(model.parameters()).device
    allowed, silence, eos = N.generation_masks(token_to_id)
    history, result, eos_mass = list(prompt_ids), [], []
    ended = False
    for _ in range(length):
        context = history[-model.config.max_context:]
        x = torch.tensor([context], device=device)
        logits = model(x, torch.tensor([len(context)], device=device),
                       torch.tensor([maqam_id], device=device))[0].double().cpu().numpy()
        mask = allowed.copy()
        if silence[history[-1]]:
            mask &= ~silence
        raw = np.exp(logits - logits.max())
        raw /= raw.sum()
        if not stop_at_eos:
            eos_mass.append(float(raw[eos].sum()))
            mask &= ~eos
        permitted = np.where(mask, logits, -np.inf)
        if temperature == 0:
            choice = int(np.argmax(permitted))
        else:
            q = np.exp((permitted - permitted.max()) / temperature)
            choice = int(rng.choice(len(q), p=q / q.sum()))
        if eos[choice]:
            ended = True
            break
        result.append(choice)
        history.append(choice)
    return {"ids": result, "ended_with_eos": ended,
            "mean_masked_eos_probability": float(np.mean(eos_mass)) if eos_mass else 0.0}
