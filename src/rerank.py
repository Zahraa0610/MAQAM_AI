"""Chunked generate-and-rerank for the frozen MAQAM AI checkpoints (EXPERIMENTAL; not used by the studio).

A continuation is built CHUNK events at a time. For every chunk, K candidates are sampled from the unchanged
model with its normal settings (T=1, +/-12 register guard pinned to the ORIGINAL prompt), and one is kept by a
selection rule:

    random      uniform choice among the K candidates (compute-matched control: same distribution as plain sampling)
    likelihood  highest mean log-probability under the generating model itself
    maqam       highest score from MaqamCritic (below)

MaqamCritic is fitted on the frozen TRAINING performances only. It scores melodic MOVEMENT, not membership in a
scale: for each note, (a) how much more likely its pitch class is after the previous two pitch classes than its
overall frequency would suggest (a pointwise-mutual-information term, so a rare modulation note that fits its
context is not penalised for being rare), plus (b) the log-probability of the melodic interval. Weights are 1 and
1, fixed before any validation result. There is no scale filter, no forced cadence, and no candidate is edited:
the chosen chunk is exactly what the model sampled.

Deliberately NOT used by the critic, so they remain held-out evaluation metrics: characteristic (training-rare)
pitch-class share and its position profile, phrase-final notes, repetition and loops, register drift, rests and
breaks. The interval term is related to leap statistics and the trigram to the pitch-class profile; those metrics
are reported as "related to the score", not as independent evidence.

No checkpoint is modified; no test data is read.
"""

from collections import Counter, defaultdict
import math

import numpy as np
import torch

from src import generation as G
from src import taqasim_preprocessing as P
from src.v3 import representation as V

CHUNK = 8
CANDIDATES = 8
RULES = ('random', 'likelihood', 'maqam')
INTERVAL_CLIP = 12
LAMBDAS = (0.6, 0.3, 0.1)  # trigram, bigram, unigram interpolation (fixed in advance)


def pseudo_from_v1(tokens):
    """v1 tokens -> the shared pseudo form used for metrics (N:<offset>:d0, R:r1, <BREAK>)."""
    out = []
    for t in tokens:
        if t.startswith('N:'):
            out.append(f"N:{t.split(':')[1]}:d0")
        elif t.startswith('R:'):
            out.append('R:r1')
        elif t == P.BREAK:
            out.append(P.BREAK)
    return out


def phrase_notes(pseudo):
    """Split pseudo tokens into note-offset lists at phrase breaks (UNK notes end the context too)."""
    phrases, current = [], []
    for t in pseudo:
        if t == P.BREAK:
            phrases.append(current)
            current = []
        elif t.startswith('N:'):
            value = t.split(':')[1]
            if value == 'UNK':
                phrases.append(current)
                current = []
            else:
                current.append(int(value))
    phrases.append(current)
    return phrases


class MaqamCritic:
    def __init__(self, tables):
        self.tables = tables

    @classmethod
    def fit(cls, performances):
        """performances: dicts with 'split', 'maqam' and pseudo or v1 'tokens'. Training split only."""
        tables = {}
        for maqam in P.MAQAMS:
            uni, bi, tri, intervals = Counter(), Counter(), Counter(), Counter()
            for p in performances:
                if p['split'] != 'train':
                    raise ValueError('MaqamCritic must be fitted on training performances only')
                if p['maqam'] != maqam:
                    continue
                for notes in phrase_notes(pseudo_from_v1(p['tokens'])):
                    pcs = [o % 12 for o in notes]
                    uni.update(pcs)
                    bi.update(zip(pcs, pcs[1:]))
                    tri.update(zip(pcs, pcs[1:], pcs[2:]))
                    intervals.update(max(-INTERVAL_CLIP, min(INTERVAL_CLIP, b - a)) for a, b in zip(notes, notes[1:]))
            if not uni:
                raise ValueError(f'No training notes for {maqam}')
            tables[maqam] = {'uni': dict(uni), 'bi': {f'{a},{b}': c for (a, b), c in bi.items()},
                             'tri': {f'{a},{b},{c}': n for (a, b, c), n in tri.items()},
                             'intervals': {str(k): v for k, v in intervals.items()}}
        return cls(tables)

    def _prepare(self, maqam):
        cache = getattr(self, '_cache', {})
        if maqam not in cache:
            t = self.tables[maqam]
            uni = np.array([t['uni'].get(pc, t['uni'].get(str(pc), 0)) for pc in range(12)], dtype=float) + 1
            p_uni = uni / uni.sum()
            bi, tri = defaultdict(Counter), defaultdict(Counter)
            for key, c in t['bi'].items():
                a, b = map(int, key.split(','))
                bi[a][b] = c
            for key, c in t['tri'].items():
                a, b, n = map(int, key.split(','))
                tri[(a, b)][n] = c
            iv = np.array([t['intervals'].get(str(k), 0) for k in range(-INTERVAL_CLIP, INTERVAL_CLIP + 1)], dtype=float) + 1
            cache[maqam] = (p_uni, bi, tri, np.log(iv / iv.sum()))
            self._cache = cache
        return cache[maqam]

    def note_score(self, maqam, history, offset):
        """PMI of the pitch class given up to two previous notes, plus the interval log-probability."""
        p_uni, bi, tri, log_iv = self._prepare(maqam)
        pc = offset % 12
        probs = [p_uni[pc]]
        if history:
            row = bi.get(history[-1] % 12)
            probs.append((row[pc] + p_uni[pc]) / (sum(row.values()) + 1) if row else p_uni[pc])
        else:
            probs.append(p_uni[pc])
        if len(history) >= 2:
            row = tri.get((history[-2] % 12, history[-1] % 12))
            probs.append((row[pc] + probs[1]) / (sum(row.values()) + 1) if row else probs[1])
        else:
            probs.append(probs[1])
        mixed = LAMBDAS[0] * probs[2] + LAMBDAS[1] * probs[1] + LAMBDAS[2] * probs[0]
        score = math.log(mixed) - math.log(p_uni[pc])
        if history:
            score += float(log_iv[max(-INTERVAL_CLIP, min(INTERVAL_CLIP, offset - history[-1])) + INTERVAL_CLIP])
        return score

    def score(self, maqam, context_pseudo, chunk_pseudo):
        """Mean note score of a chunk given the preceding pseudo tokens (context resets at phrase breaks)."""
        history = phrase_notes(context_pseudo)[-1]
        total, count = 0.0, 0
        for t in chunk_pseudo:
            if t == P.BREAK:
                history = []
            elif t.startswith('N:'):
                value = t.split(':')[1]
                if value == 'UNK':
                    history = []
                    continue
                offset = int(value)
                total += self.note_score(maqam, history, offset)
                count += 1
                history = history + [offset]
        return total / count if count else -math.inf


# ------------------------------------------------------------------ model backends

class V1Backend:
    """taqasim_v1 LSTM through the shared decoder (src.generation), website settings."""

    def __init__(self, model, token_to_id, maqam, prompt_ids, register_margin=12):
        self.scorer = G.LSTMScorer(model, maqam)
        self.vocab, self.prompt = token_to_id, list(prompt_ids)
        self.id_to_token = {i: t for t, i in token_to_id.items()}
        self.config = G.DecodingConfig(register_margin=register_margin)

    def sample(self, history, events, rng):
        g = G.generate(self.scorer, self.prompt + history, events, self.vocab, rng, self.config,
                       register_reference_ids=self.prompt)
        return g['ids']

    def loglik(self, history, chunk):
        context, total = self.prompt + history, 0.0
        for token in chunk:
            logits = self.scorer(context)
            total += float(logits[token] - np.logaddexp.reduce(logits[np.isfinite(logits)]))
            context = context + [token]
        return total / len(chunk)

    def pseudo(self, ids):
        return pseudo_from_v1([self.id_to_token[i] for i in ids])


class V3Backend:
    """taqasim_v3 LSTM, tempo lock and register from the original prompt (as in src.v3.evaluate)."""

    def __init__(self, model, vocab, stats, maqam, prompt_ids, prompt_tempo, register):
        self.model, self.vocab, self.stats, self.maqam = model, vocab, stats, maqam
        self.prompt, self.tempo = list(prompt_ids), list(prompt_tempo)
        self.lock = int(self.tempo[-1]) if self.tempo else 0
        self.register = register
        self.id_to_token = {i: t for t, i in vocab.items()}

    def sample(self, history, events, rng):
        from src.v3.model import generate
        g = generate(self.model, self.prompt + history, self.tempo + [self.lock] * len(history), self.maqam, self.vocab,
                     events, rng, tempo_mode='lock', stats=self.stats, register=self.register)
        return [self.vocab[t] for t in g['tokens']]

    @torch.inference_mode()
    def loglik(self, history, chunk):
        ids = self.prompt + history + chunk
        tempo = self.tempo + [self.lock] * (len(history) + len(chunk))
        logits, _ = self.model(torch.tensor([ids]), torch.tensor([tempo]), torch.tensor([V.MAQAM_TO_ID[self.maqam]]))
        logp = torch.log_softmax(logits[0].double(), dim=-1)
        start = len(self.prompt) + len(history)
        return float(sum(logp[i - 1, ids[i]] for i in range(start, len(ids))) / len(chunk))

    def pseudo(self, ids):
        return V.events_to_v1_like([self.id_to_token[i] for i in ids])


def candidate_rng(seed, stream, chunk_index, k):
    return np.random.default_rng([int(seed), int(stream), int(chunk_index), int(k)])


def plain(backend, length, seed, stream):
    """One ordinary sample: exactly the studio's generation for this backend."""
    return backend.sample([], length, np.random.default_rng([int(seed), int(stream)]))


def chunked(backend, critic, maqam, prompt_pseudo, length, rule, seed, stream, chunk=CHUNK, candidates=CANDIDATES):
    """Build a continuation chunk by chunk; returns (ids, info with compute counts and per-chunk choices)."""
    if rule not in RULES:
        raise ValueError(f'rule must be one of {RULES}')
    history, choices, sampled = [], [], 0
    picker = np.random.default_rng([int(seed), int(stream), 999])
    for index in range(math.ceil(length / chunk)):
        n = min(chunk, length - index * chunk)
        pool = [backend.sample(history, n, candidate_rng(seed, stream, index, k)) for k in range(candidates)]
        sampled += n * candidates
        if rule == 'random':
            best = int(picker.integers(candidates))
        elif rule == 'likelihood':
            scores = [backend.loglik(history, c) for c in pool]
            best = int(np.argmax(scores))
        else:
            context = prompt_pseudo + backend.pseudo(history)
            scores = [critic.score(maqam, context, backend.pseudo(c)) for c in pool]
            best = int(np.argmax(scores))
        choices.append(best)
        history = history + pool[best]
    return history, {'events_sampled': sampled, 'choices': choices}


def best_of_n(backend, critic, maqam, prompt_pseudo, length, seed, stream, candidates=CANDIDATES):
    """Whole-sequence reranking at the same sampling budget as chunked (tests whether chunking matters)."""
    pool = [backend.sample([], length, candidate_rng(seed, stream, 10_000, k)) for k in range(candidates)]
    scores = [critic.score(maqam, prompt_pseudo, backend.pseudo(c)) for c in pool]
    return pool[int(np.argmax(scores))], {'events_sampled': length * candidates}
