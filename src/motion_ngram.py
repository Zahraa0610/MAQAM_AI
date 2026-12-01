"""Melodic-motion n-grams: direction (UP/DOWN/SAME) and signed-interval representations.

Professor feedback: "investigate applying n-grams to melodic direction instead of notes".
This module re-uses the frozen taqasim_v1 events and the existing interpolated Kneser-Ney
implementation (src/ngram.py) on three token streams that differ only in how a NOTE is written:

    pitch      M:<offset>:<dur>   tonic-relative pitch (a relabelling of the original tokens: control)
    direction  M:<UP|DOWN|SAME|START>:<dur>
    interval   M:<signed semitones|START|OOV>:<dur>

Rests (R:r1, R:r2), <BREAK>, <EOS> and UNK-pitch notes (M:UNK:<dur>) are kept unchanged, so the
rhythm stream is identical in all three representations. The melodic chain is reset at the start
of a performance or prompt, after <BREAK> (silence > 1 s, a phrase boundary) and after an UNK
pitch; the first note after a reset is written START, so no direction or interval is ever
computed across an unrelated boundary.

From motion back to pitch (the probabilistic formulation)
---------------------------------------------------------
Let h be the event history, m the motion token, d the duration bin, p the next pitch and
q = prev pitch of the chain (None after a reset). The model factorises a note event as

    P(N:p:d | h) = sum_m  P_ngram(M:m:d | motion(h)) * E(p | m, q, maqam)   (renormalised over feasible m)

E is the deterministic or training-estimated emission:

* pitch:      E = 1 for p = m.
* interval:   E = 1 for p = q + m (infeasible if q + m is not in the pitch vocabulary);
              OOV spreads uniformly over pitches whose interval from q was never seen in training.
* direction:  SAME -> p = q. UP/DOWN -> a smoothed training estimate over feasible pitches above/below q,
                  E(p | dir, q) = (c(q, dir, p) + beta * Q(p | dir, q)) / (c(q, dir) + beta),
              where c counts training transitions q -> p of this maqam and Q is the maqam's
              training distribution of interval sizes for that direction (+0.5 add-on), restricted
              to feasible pitches and renormalised. beta = 4 was fixed before any validation result.
* START:      the maqam's training distribution of phrase-initial pitches (+0.5 add-on).

Motion tokens that cannot occur in the current state (START inside a chain, UP from the highest
vocabulary pitch, ...) get zero mass and the remaining mass is renormalised, so every model is a
proper distribution over the same 374 original events. This gives three comparable measures:
bits per event, pitch bits per note (duration marginalised, the v3 definition) and pitch / direction
top-1 accuracy, all on identical validation targets. Rep-native perplexities are also reported but
are NOT comparable across representations (different prediction spaces).

Only training performances are used to fit counts, interval vocabularies and emissions.
"""

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np

from src import ngram as N
from src import taqasim_preprocessing as P

REPRESENTATIONS = ('pitch', 'direction', 'interval')
BETA = 4.0
DIRECTIONS = ('UP', 'DOWN', 'SAME')
NONNOTE = (P.BREAK, 'R:r1', 'R:r2', P.EOS)
MODEL_DIR = Path('models/motion_ngram_v1')


def split_note(token):
    """'N:+4:d3' -> (4, 'd3'); 'N:UNK:d2' -> ('UNK', 'd2'); other tokens -> None."""
    if not token.startswith('N:'):
        return None
    _, pitch, dur = token.split(':')
    return ('UNK' if pitch == 'UNK' else int(pitch)), dur


def direction_of(prev, pitch):
    return 'UP' if pitch > prev else 'DOWN' if pitch < prev else 'SAME'


class MotionSpace:
    """Token space of one representation plus the training-derived pitch emissions."""

    def __init__(self, rep, vocabulary, intervals=(), emissions=None):
        if rep not in REPRESENTATIONS:
            raise ValueError(f'Unknown representation {rep}')
        self.rep, self.vocabulary = rep, vocabulary
        self.orig = vocabulary['token_to_id']
        self.offsets = list(vocabulary['pitch_offsets'])
        self.pitch_index = {p: i for i, p in enumerate(self.offsets)}
        self.n_pitch = len(self.offsets) + 1                     # + UNK
        self.durations = sorted({t.split(':')[2] for t in self.orig if t.startswith('N:')}, key=lambda d: int(d[1:]))
        self.intervals = sorted(int(i) for i in intervals)
        if rep == 'pitch':
            moves = [f'{p:+d}' for p in self.offsets]
        elif rep == 'direction':
            moves = ['START', *DIRECTIONS]
        else:
            moves = ['START', *[f'{i:+d}' for i in self.intervals], 'OOV']
        self.moves = moves + ['UNK']
        specials = [P.BOS, P.BREAK, P.EOS, P.PAD, 'R:r1', 'R:r2']
        self.tokens = specials + [f'M:{m}:{d}' for m in self.moves for d in self.durations]
        self.token_to_id = {t: i for i, t in enumerate(self.tokens)}
        self.note_ids = np.array([self.token_to_id[f'M:{m}:{d}'] for m in self.moves for d in self.durations])
        self.nonnote_rep = np.array([self.token_to_id[t] for t in NONNOTE])
        self.nonnote_orig = np.array([self.orig[t] for t in NONNOTE])
        # original-vocabulary index of N:<pitch>:<dur>, pitch index x duration index
        labels = [f'{p:+d}' for p in self.offsets] + ['UNK']
        self.orig_note = np.array([[self.orig[f'N:{lab}:{d}'] for d in self.durations] for lab in labels])
        self.emissions = emissions or {}
        self._cache = {}

    # ---------------------------------------------------------- encoding
    def encode(self, tokens, prev=None):
        """Original event tokens -> motion tokens; returns (tokens, chain pitch after the last event)."""
        out = []
        for t in tokens:
            note = split_note(t)
            if note is None:
                out.append(t)
                if t == P.BREAK:
                    prev = None
                continue
            pitch, dur = note
            if pitch == 'UNK':
                out.append(f'M:UNK:{dur}')
                prev = None
                continue
            if self.rep == 'pitch':
                move = f'{pitch:+d}'
            elif prev is None:
                move = 'START'
            elif self.rep == 'direction':
                move = direction_of(prev, pitch)
            else:
                move = f'{pitch - prev:+d}' if (pitch - prev) in self._interval_set else 'OOV'
            out.append(f'M:{move}:{dur}')
            prev = pitch
        return out, prev

    @property
    def _interval_set(self):
        if not hasattr(self, '_iset'):
            self._iset = set(self.intervals)
        return self._iset

    def ids(self, motion_tokens):
        return [self.token_to_id[t] for t in motion_tokens]

    # ---------------------------------------------------------- emissions
    def emission(self, prev, maqam):
        """Matrix (moves x pitches incl. UNK): P(pitch | move, chain state). Zero rows = infeasible."""
        key = (prev, maqam)
        if key in self._cache:
            return self._cache[key]
        E = np.zeros((len(self.moves), self.n_pitch))
        unk = self.n_pitch - 1
        E[self.moves.index('UNK'), unk] = 1.0
        if self.rep == 'pitch':
            for i in range(len(self.offsets)):
                E[i, i] = 1.0
        else:
            em = self.emissions[maqam]
            if prev is None:
                start = np.array([em['start'].get(str(p), 0) + .5 for p in self.offsets])
                E[0, :-1] = start / start.sum()
            elif self.rep == 'interval':
                seen = set()
                for row, move in enumerate(self.moves):
                    if move in ('START', 'OOV', 'UNK'):
                        continue
                    target = prev + int(move)
                    if target in self.pitch_index:
                        E[row, self.pitch_index[target]] = 1.0
                        seen.add(target)
                rest = [self.pitch_index[p] for p in self.offsets if p not in seen and p != prev]
                if rest:
                    E[self.moves.index('OOV'), rest] = 1.0 / len(rest)
            else:
                E[self.moves.index('SAME'), self.pitch_index[prev]] = 1.0
                for direction in ('UP', 'DOWN'):
                    feasible = [p for p in self.offsets if (p > prev if direction == 'UP' else p < prev)]
                    if not feasible:
                        continue
                    sizes = em['interval'][direction]
                    q = np.array([sizes.get(str(abs(p - prev)), 0) + .5 for p in feasible])
                    q /= q.sum()
                    trans = em['transition'].get(f'{prev}|{direction}', {})
                    c = np.array([trans.get(str(p), 0) for p in feasible], dtype=float)
                    probs = (c + BETA * q) / (c.sum() + BETA)
                    E[self.moves.index(direction), [self.pitch_index[p] for p in feasible]] = probs
        self._cache[key] = E
        return E

    def event_distribution(self, q, prev, maqam):
        """Motion n-gram distribution q (motion vocabulary) -> distribution over the 374 original events."""
        E = self.emission(prev, maqam)
        feasible = E.sum(axis=1) > 0
        q_note = q[self.note_ids].reshape(len(self.moves), len(self.durations)) * feasible[:, None]
        pitch_dur = E.T @ q_note                                   # pitches x durations
        out = np.zeros(len(self.orig))
        out[self.orig_note.ravel()] = pitch_dur.ravel()
        out[self.nonnote_orig] = q[self.nonnote_rep]
        return out / out.sum()

    def state(self):
        return {'rep': self.rep, 'intervals': self.intervals, 'emissions': self.emissions, 'beta': BETA}


def build_space(rep, vocabulary, train_performances):
    """Fit interval vocabulary and pitch emissions on TRAINING performances only."""
    if any(p['split'] != 'train' for p in train_performances):
        raise ValueError('Motion spaces must be fitted on training performances only')
    intervals = Counter()
    emissions = {m: {'start': Counter(), 'interval': {'UP': Counter(), 'DOWN': Counter()},
                     'transition': defaultdict(Counter)} for m in P.MAQAMS}
    for perf in train_performances:
        em, prev = emissions[perf['maqam']], None
        for t in perf['tokens']:
            note = split_note(t)
            if note is None:
                if t == P.BREAK:
                    prev = None
                continue
            pitch = note[0]
            if pitch == 'UNK':
                prev = None
                continue
            if prev is None:
                em['start'][str(pitch)] += 1
            else:
                intervals[pitch - prev] += 1
                direction = direction_of(prev, pitch)
                if direction != 'SAME':
                    em['interval'][direction][str(abs(pitch - prev))] += 1
                    em['transition'][f'{prev}|{direction}'][str(pitch)] += 1
            prev = pitch
    plain = {m: {'start': dict(e['start']), 'interval': {k: dict(v) for k, v in e['interval'].items()},
                 'transition': {k: dict(v) for k, v in e['transition'].items()}} for m, e in emissions.items()}
    return MotionSpace(rep, vocabulary, intervals=sorted(intervals) if rep == 'interval' else (), emissions=plain)


def motion_performances(space, performances):
    """Pseudo-performances whose token_ids are motion ids (for src.ngram.fit)."""
    out = []
    for p in performances:
        tokens, _ = space.encode(p['tokens'])
        out.append({**{k: p[k] for k in ('performance_id', 'split', 'maqam', 'dataset_group')},
                    'tokens': tokens, 'token_ids': space.ids(tokens)})
    return out


def fit_models(space, train_performances, order, exclude=()):
    motion = motion_performances(space, train_performances)
    return {m: N.fit(motion, order, space.token_to_id, maqam=m, exclude=exclude) for m in P.MAQAMS}


class MotionScorer:
    """Log-probabilities over the ORIGINAL 374 events, usable by src.generation.generate."""

    kind = 'motion_ngram'

    def __init__(self, space, model, maqam):
        self.space, self.model, self.maqam = space, model, maqam
        self.id_to_token = {i: t for t, i in space.orig.items()}
        self.bos = space.orig[P.BOS]

    def __call__(self, history):
        tokens = [self.id_to_token[i] for i in history if i != self.bos]
        motion, prev = self.space.encode(tokens)
        q = self.model.distribution([self.space.token_to_id[P.BOS]] + self.space.ids(motion))
        with np.errstate(divide='ignore'):
            return np.log(self.space.event_distribution(q, prev, self.maqam))


# -------------------------------------------------------------- evaluation on common targets

def target_rows(dist, target_token, prev, space):
    """Common metrics for one target from an original-vocabulary distribution."""
    row = {'nll': -math.log(max(dist[space.orig[target_token]], 1e-300))}
    note = split_note(target_token)
    if note is None:
        return row
    pitch_mass = dist[space.orig_note].sum(axis=1)                 # pitches incl. UNK
    index = space.n_pitch - 1 if note[0] == 'UNK' else space.pitch_index[note[0]]
    row['pitch_nll'] = -math.log(max(pitch_mass[index], 1e-300))
    row['pitch_correct'] = bool(int(np.argmax(pitch_mass)) == index)
    row['rare_target'] = None
    if prev is not None and note[0] != 'UNK':
        offs = np.array(space.offsets)
        mass = pitch_mass[:-1]
        by_dir = {'UP': mass[offs > prev].sum(), 'DOWN': mass[offs < prev].sum(), 'SAME': mass[offs == prev].sum()}
        row['direction_correct'] = max(by_dir, key=by_dir.get) == direction_of(prev, note[0])
        row['direction_nll'] = -math.log(max(by_dir[direction_of(prev, note[0])], 1e-300))
    return row


def evaluate_motion(space, models, performances):
    rows = []
    bos = space.token_to_id[P.BOS]
    for perf in performances:
        model = models[perf['maqam']]
        tokens = perf['tokens'] + [P.EOS]
        motion, prev, history = [], None, [bos]
        for position, target in enumerate(tokens):
            q = model.distribution(history)
            dist = space.event_distribution(q, prev, perf['maqam'])
            h = model._history(history)
            row = {'performance_id': perf['performance_id'], 'maqam': perf['maqam'],
                   'dataset_group': perf['dataset_group'], 'position': position + 1,
                   'target': target, 'longest_seen_history': model.longest_seen_history(history),
                   'full_context_seen': h in model.levels[-1],
                   **target_rows(dist, target, prev, space)}
            rows.append(row)
            if target == P.EOS:
                break
            step, prev = space.encode([target], prev)
            history.append(space.token_to_id[step[0]])
    return rows


def model_size(models):
    return int(sum(sum(len(level) for level in m.levels) + sum(sum(len(e[0]) for e in level.values()) for level in m.levels)
                   for m in models.values()))


# -------------------------------------------------------------- persistence (website)

def save(space, models, folder, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for maqam, model in models.items():
        N.save(model, folder / f'{space.rep}_{maqam.lower()}_order{model.order}.json.gz')
    with gzip.open(folder / f'{space.rep}_space.json.gz', 'wt', encoding='utf-8') as handle:
        json.dump({**space.state(), 'order': next(iter(models.values())).order, 'extra': extra or {}}, handle)


def write_metadata(folder, vocabulary_sha256, selection):
    """metadata.json for the studio status check (vocabulary hash + selected orders)."""
    folder = Path(folder)
    meta = {'vocabulary_sha256': vocabulary_sha256, 'selected_orders': selection,
            'served_product': ['pitch', 'interval'], 'beta': BETA,
            'fitted_on': 'the 139 frozen training performances only', 'test_set_used': False}
    (folder / 'metadata.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    return meta


def product_scorer(folder, vocabulary, maqam, reps=('pitch', 'interval'), cache=None):
    """Served 'pitch x interval' n-gram for one maqam (cache: dict reused across calls)."""
    cache = {} if cache is None else cache
    scorers = []
    for rep in reps:
        if rep not in cache:
            cache[rep] = load(folder, rep, vocabulary)
        space, models = cache[rep]
        scorers.append(MotionScorer(space, models[maqam], maqam))
    return ProductScorer(scorers)


def load(folder, rep, vocabulary):
    folder = Path(folder)
    with gzip.open(folder / f'{rep}_space.json.gz', 'rt', encoding='utf-8') as handle:
        state = json.load(handle)
    space = MotionSpace(rep, vocabulary, state['intervals'], state['emissions'])
    models = {m: N.load(folder / f'{rep}_{m.lower()}_order{state["order"]}.json.gz') for m in P.MAQAMS}
    return space, models


# -------------------------------------------------------------- mitigation: product of experts

class ProductScorer:
    """Geometric mean of several scorers' event distributions, renormalised (equal weights, fixed a priori).

    Motivation (validation finding): the interval n-gram models local motion well but has no absolute
    pitch anchor, so free generation leaves the maqam's pitch classes; the pitch n-gram keeps the scale.
    P(e | h) ∝ prod_k P_k(e | h)^(1/K).
    """

    kind = 'motion_product'

    def __init__(self, scorers):
        self.scorers = list(scorers)

    def __call__(self, history):
        logs = np.mean([s(history) for s in self.scorers], axis=0)
        finite = np.isfinite(logs)
        out = np.full(logs.shape, -np.inf)
        top = logs[finite].max()
        z = np.log(np.exp(logs[finite] - top).sum()) + top
        out[finite] = logs[finite] - z
        return out


def evaluate_scorer(scorer_for, space, performances):
    """Teacher-forced common metrics for any scorer factory scorer_for(maqam) (history = original ids)."""
    rows = []
    bos = space.orig[P.BOS]
    for perf in performances:
        scorer = scorer_for(perf['maqam'])
        tokens = perf['tokens'] + [P.EOS]
        ids, prev = [bos], None
        for position, target in enumerate(tokens):
            logits = np.asarray(scorer(ids), dtype=float)        # LSTM scorers return raw logits: normalise
            finite = np.isfinite(logits)
            top = logits[finite].max()
            dist = np.where(finite, np.exp(logits - top), 0.0)
            dist /= dist.sum()
            rows.append({'performance_id': perf['performance_id'], 'maqam': perf['maqam'],
                         'dataset_group': perf['dataset_group'], 'position': position + 1, 'target': target,
                         **target_rows(dist, target, prev, space)})
            if target == P.EOS:
                break
            _, prev = space.encode([target], prev) if space.rep != 'pitch' else (None, _chain(target, prev))
            ids.append(space.orig[target])
    return rows


def _chain(token, prev):
    note = split_note(token)
    if note is None:
        return None if token == P.BREAK else prev
    return None if note[0] == 'UNK' else note[0]
