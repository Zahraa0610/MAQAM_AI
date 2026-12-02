"""Generation systems compared in the final selection study, behind one interface.

Every system continues the same validation prompt and returns
    {'tokens_v1like': [...], 'timeline': Timeline (absolute MIDI pitches), 'timeline_matched': Timeline | None}
so that pitch statistics (src.motion_study.row on v1-like tokens) and playback timing are computed by one code path.

Systems
- v1      : LSTM v1 exactly as served (src.generation.generate, decoder medians, legato playback, pace matching).
- v3      : a v3 checkpoint exactly as served (src.v3.model.generate, tempo lock).
- guided  : v3 leads; ONLY the pitch chosen when a note follows is combined with an auxiliary model's pitch
            distribution, marginalized over its own duration bins (never raw logits across vocabularies).
            v3 keeps its own note/rest/break mass, durations and articulation. w = 0 reproduces v3 exactly;
            poe with w = 1 is the melody-rhythm hybrid (pitch from the auxiliary model, rhythm from v3).
The auxiliary model sees a v1-vocabulary history built from the same events (v3 duration -> v1 bin via the
v1 bin edges; v3 rest -> R:r1/R:r2 via the v1 rest edges; v3 break -> <BREAK>), so each model is fed its
own representation and recurrent/contextual state stays consistent.
"""

import math

import numpy as np
import torch

from src import generation as G
from src import playback as R
from src import rhythm as H
from src import taqasim_preprocessing as P
from src.v3 import representation as V
from src.v3.model import grammar_masks


# ------------------------------------------------------------------ auxiliary pitch experts (v1 space)

class AuxPitch:
    """Duration-marginalized pitch distribution of a v1-vocabulary scorer, aligned to v3 pitch tokens."""

    def __init__(self, scorer, v1_vocab, v3_vocab):
        self.scorer = scorer
        v3_offsets = sorted(int(t[2:]) for t in v3_vocab if t.startswith('P:') and t != 'P:UNK')
        v1_offsets = sorted({int(t.split(':')[1]) for t in v1_vocab if t.startswith('N:') and 'UNK' not in t})
        if v3_offsets != v1_offsets:
            raise ValueError('v1 and v3 pitch vocabularies differ')
        self.offsets = v3_offsets
        self.v3_ids = np.array([v3_vocab[f'P:{o:+d}'] for o in v3_offsets])
        self.groups = [np.array([v1_vocab[f'N:{o:+d}:d{b}'] for b in range(1, 9)]) for o in v3_offsets]

    def log_pitch(self, history):
        """log P(pitch = offset_k, note) for each known offset (unnormalized over the note subspace)."""
        logits = np.asarray(self.scorer(history), dtype=float)
        finite = np.where(np.isfinite(logits), logits, -np.inf)
        top = finite.max()
        logp = finite - (top + math.log(np.exp(finite - top).sum()))
        out = np.empty(len(self.groups))
        for k, ids in enumerate(self.groups):
            g = logp[ids]
            m = g.max()
            out[k] = -np.inf if not np.isfinite(m) else m + math.log(np.exp(g - m).sum())
        return out


def combine(q3_cond, aux_cond, w, mode):
    """Combine two normalized pitch distributions over the same allowed offsets."""
    if w == 0:
        return q3_cond
    if mode == 'mix':
        out = (1 - w) * q3_cond + w * aux_cond
    elif mode == 'poe':
        with np.errstate(divide='ignore'):
            logs = (1 - w) * np.log(q3_cond) + w * np.log(aux_cond)
        logs = np.where(np.isfinite(logs), logs, -np.inf)
        if not np.isfinite(logs).any():
            return q3_cond
        out = np.exp(logs - logs.max())
    else:
        raise ValueError(mode)
    return out / out.sum()


# ------------------------------------------------------------------ v3 -> v1 event mapping

def v1_token_for(v3_token, pitch, stats, v1_edges):
    """v1 token for one completed v3 event (duration token, rest or break)."""
    if v3_token.startswith('D:'):
        seconds = stats['note_medians_s'][int(v3_token[2:4]) - 1]
        p = 'UNK' if pitch is None else f'{pitch:+d}'
        return f'N:{p}:d{P.duration_bin(seconds, v1_edges)}'
    if v3_token.startswith('R:'):
        return f'R:r{P.rest_bin(stats["rest_medians_s"][int(v3_token[2:]) - 1])}'
    if v3_token.startswith('B:'):
        return P.BREAK
    raise ValueError(v3_token)


# ------------------------------------------------------------------ guided v3 sampler

@torch.inference_mode()
def generate_guided(model, prompt_ids, prompt_tempo, maqam, vocab, events, rng, *, aux, aux_history, v1_vocab,
                    v1_edges, stats, w=0.0, mode='poe', temperature=1.0, top_p=1.0, register=None):
    """src.v3.model.generate (tempo lock, fixed length) with the pitch step combined with `aux`.

    With w = 0 it draws the same tokens as src.v3.model.generate for the same rng (tested)."""
    kinds, eos = grammar_masks(vocab)
    id_to_token = {i: t for t, i in vocab.items()}
    allowed_pitch = kinds == 1
    allowed_pitch[vocab['P:UNK']] = False
    if register is not None:
        for token, i in vocab.items():
            if kinds[i] == 1 and token != 'P:UNK' and not register[0] <= int(token[2:]) <= register[1]:
                allowed_pitch[i] = False
    maqam_t = torch.tensor([V.MAQAM_TO_ID[maqam]])
    logits, state = model(torch.tensor([list(prompt_ids)]), torch.tensor([list(prompt_tempo)]), maqam_t)
    last = logits[0, -1].float().numpy()
    tempo_now = int(prompt_tempo[-1]) if len(prompt_tempo) else 0
    previous = id_to_token[int(prompt_ids[-1])]
    history = list(aux_history)
    produced, out, pending_pitch = 0, [], None
    pitch_pos = aux.v3_ids if aux is not None else None
    while produced < events:
        if previous.startswith('P:'):
            mask = kinds == 2
        else:
            mask = allowed_pitch.copy()
            if not previous.startswith(('R:', 'B:')):
                mask |= (kinds == 3) | (kinds == 4)
        logits_np = np.where(mask, last, -np.inf) / temperature
        q = np.exp(logits_np - logits_np.max())
        q /= q.sum()
        if w > 0 and aux is not None and not previous.startswith('P:'):
            ok = mask[pitch_pos]
            note_mass = q[pitch_pos][ok].sum()
            if note_mass > 0:
                q3_cond = q[pitch_pos][ok] / note_mass
                a = aux.log_pitch(history)[ok]
                a = np.exp(a - a.max()) if np.isfinite(a).any() else np.ones_like(a)
                aux_cond = a / a.sum()
                q[pitch_pos[ok]] = note_mass * combine(q3_cond, aux_cond, w, mode)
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
            break
        out.append(token)
        if token.startswith('P:'):
            pending_pitch = None if token == 'P:UNK' else int(token[2:])
        else:
            produced += 1
            history.append(v1_vocab[v1_token_for(token, pending_pitch, stats, v1_edges)])
            pending_pitch = None
        logits, state = model(torch.tensor([[choice]]), torch.tensor([[tempo_now]]), maqam_t, state)
        last = logits[0, -1].float().numpy()
        previous = token
    return {'tokens': out}


# ------------------------------------------------------------------ timelines

def v3_timeline(tokens, stats, maqam):
    notes, silences, total = V.decode(tokens, stats, maqam)
    return R.Timeline(tuple(notes), total, tuple(silences))


def v1_timeline(tokens, maqam, edges, decoder):
    return H.scaled_timeline(tokens, maqam, edges, decoder, 1.0)


def pace_matched(prompt_timeline, timeline):
    """The studio's bounded pace matching (src/inference.py), measured on the prompt notes."""
    onsets = [n['onset'] for n in prompt_timeline.notes]
    offsets = [n['offset'] for n in prompt_timeline.notes]
    matched, info = H.match_timeline(onsets, timeline, H.DEFAULT_STRENGTH, H.DEFAULT_MAX_FACTOR, prompt_offsets=offsets)
    return matched, info


def v1_generate(scorer, prompt_ids, length, vocab, rng, temperature=1.0, top_p=1.0, register_margin=12):
    config = G.DecodingConfig(temperature=temperature, top_p=top_p, register_margin=register_margin)
    g = G.generate(scorer, prompt_ids, length, vocab, rng, config)
    id_to_token = {i: t for t, i in vocab.items()}
    return [id_to_token[i] for i in g['ids']]
