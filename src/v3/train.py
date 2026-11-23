"""GPU-compatible, resumable training for taqasim_v3 (also runs on CPU for smoke tests).

    python -m src.v3.train --data data/processed/taqasim_v3 --config configs/taqasim_v3/experiments/v3_main.json --out models/v3/v3_main

* Verifies every data file against v3_manifest.json before training.
* Trains on random windows of training performances with optional time-stretch
  augmentation and maqam x dataset-group balanced sampling.
* Validation (no augmentation, original tempo) is exact: full performances with the
  LSTM state carried across chunks. Selection metric: validation bits per EVENT.
* Writes last.pt (full state, every `save_every_steps` and every epoch) so a Colab
  disconnect loses at most a few minutes; re-running the same command resumes exactly.
* best.pt holds CPU float32 weights + metadata and loads with torch.load(weights_only=True).
"""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from src.v3 import representation as V
from src.v3.model import V3Config, V3LSTM, bits, parameter_count, save


@dataclass
class TrainConfig:
    name: str = 'v3_main'
    seed: int = 42
    batch_size: int = 64
    window: int = 256
    steps_per_epoch: int = 300
    max_epochs: int = 60
    patience: int = 8
    min_delta_bits: float = 0.002
    learning_rate: float = 2e-3
    weight_decay: float = 0.01
    warmup_steps: int = 300
    gradient_clip: float = 1.0
    balance: str = 'maqam_group'          # 'event' | 'performance' | 'maqam_group'
    stretch_probability: float = 0.7
    stretch_range: list = field(default_factory=lambda: [0.7, 3.0])  # log-uniform; >1 = slower
    save_every_steps: int = 100
    eval_chunk: int = 512
    amp: bool = True                      # used only on CUDA
    max_validation_performances: int = 0  # 0 = all (smoke tests may limit)
    # Modulation-aware sampling (0 = off; identical to earlier runs, including random draws).
    # Each window is chosen among `modulation_candidates` random windows with weight
    # 1 + modulation_oversample * (share of the window's notes in its maqam's less-common classes,
    # i.e. classes under `rare_class_threshold` of that maqam's TRAINING notes).
    modulation_oversample: float = 0.0
    modulation_candidates: int = 4
    rare_class_threshold: float = 0.02


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ data

def load_package(data_dir):
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / 'v3_manifest.json').read_text(encoding='utf-8'))
    for name, expected in manifest['files'].items():
        actual = sha256((data_dir / name).read_bytes())
        if actual != expected:
            raise RuntimeError(f'{name} does not match v3_manifest.json (expected {expected[:12]}, got {actual[:12]})')
    if manifest.get('test_performances_included') != 0:
        raise RuntimeError('The v3 package must not contain test performances')
    vocabulary = json.loads((data_dir / 'v3_vocabulary.json').read_text(encoding='utf-8'))
    splits = {}
    for split in ('train', 'validation'):
        rows = [json.loads(line) for line in (data_dir / f'v3_{split}.jsonl').read_text(encoding='utf-8').splitlines()]
        if any(r['split'] != split for r in rows):
            raise RuntimeError(f'v3_{split}.jsonl contains a performance from another split')
        for r in rows:
            r['arrays'] = V.performance_arrays(r)
        splits[split] = rows
    if {r['performance_id'] for r in splits['train']} & {r['performance_id'] for r in splits['validation']}:
        raise RuntimeError('Train and validation performances overlap')
    return {'vocabulary': vocabulary, 'train': splits['train'], 'validation': splits['validation'],
            'manifest_sha256': sha256((data_dir / 'v3_manifest.json').read_bytes()),
            'vocabulary_sha256': manifest['files']['v3_vocabulary.json']}


def sampling_weights(performances, balance):
    events = np.array([len(p['arrays']['kind']) for p in performances], dtype=float)
    if balance == 'event':
        weights = events
    elif balance == 'performance':
        weights = np.ones(len(performances))
    elif balance == 'maqam_group':
        cells = defaultdict(list)
        for i, p in enumerate(performances):
            cells[(p['maqam'], p['dataset_group'])].append(i)
        weights = np.zeros(len(performances))
        for members in cells.values():  # each cell gets equal total mass, shared by events
            weights[members] = events[members] / events[members].sum()
    else:
        raise ValueError(f'Unknown balance mode {balance}')
    return weights / weights.sum()


def rare_classes(performances, threshold):
    """Per maqam: pitch classes (offset mod 12) under `threshold` of that maqam's training notes."""
    out = {}
    for maqam in V.MAQAM_TO_ID:
        counts = np.zeros(12)
        for p in performances:
            if p['maqam'] == maqam:
                a = p['arrays']
                np.add.at(counts, a['pitch'][a['kind'] == 0] % 12, 1)
        out[maqam] = np.flatnonzero(counts / max(1, counts.sum()) < threshold) if counts.sum() else np.array([], int)
    return out


class WindowSampler:
    def __init__(self, performances, vocab, stats, config, rng):
        self.performances, self.vocab, self.stats, self.config, self.rng = performances, vocab, stats, config, rng
        self.weights = sampling_weights(performances, config.balance)
        self.pad = vocab[V.PAD]
        self.rare = rare_classes(performances, config.rare_class_threshold)
        if config.modulation_oversample < 0 or config.modulation_candidates < 1:
            raise ValueError('modulation_oversample must be >= 0 and modulation_candidates >= 1')

    def stretch(self):
        if self.rng.random() >= self.config.stretch_probability:
            return 1.0
        low, high = self.config.stretch_range
        return float(math.exp(self.rng.uniform(math.log(low), math.log(high))))

    def window_rare_share(self, p, start, end):
        a = p['arrays']
        notes = a['pitch'][start:end][a['kind'][start:end] == 0] % 12
        return float(np.isin(notes, self.rare[p['maqam']]).mean()) if len(notes) else 0.0

    def draw_window(self):
        c = self.config
        p = self.performances[self.rng.choice(len(self.performances), p=self.weights)]
        n = len(p['arrays']['kind'])
        start = int(self.rng.integers(0, max(1, n - c.window // 2)))
        return p, start, min(n, start + c.window)

    def choose_window(self):
        if self.config.modulation_oversample == 0:
            return self.draw_window()
        candidates = [self.draw_window() for _ in range(self.config.modulation_candidates)]
        weights = np.array([1 + self.config.modulation_oversample * self.window_rare_share(*w) for w in candidates])
        return candidates[int(self.rng.choice(len(candidates), p=weights / weights.sum()))]

    def batch(self):
        c = self.config
        tokens = np.full((c.batch_size, c.window + 1), self.pad, dtype=np.int64)
        tempo = np.zeros((c.batch_size, c.window + 1), dtype=np.int64)
        maqam = np.zeros(c.batch_size, dtype=np.int64)
        for row in range(c.batch_size):
            p, start, end = self.choose_window()
            n = len(p['arrays']['kind'])
            ids, tempos = V.encode(p['arrays'], self.vocab, self.stats, self.stretch(), start, end,
                                   bos=start == 0, eos=end == n)
            ids, tempos = ids[:c.window + 1], tempos[:c.window + 1]
            tokens[row, :len(ids)], tempo[row, :len(ids)] = ids, tempos
            maqam[row] = V.MAQAM_TO_ID[p['maqam']]
        return tokens, tempo, maqam


# ------------------------------------------------------------------ evaluation

@torch.inference_mode()
def evaluate(model, performances, vocab, stats, device, chunk=512):
    """Exact per-token NLL on whole performances (BOS + events + EOS), state carried across chunks."""
    model.eval()
    kinds = V.token_kinds(vocab)
    eos = vocab[V.EOS]
    totals = defaultdict(float)
    counts = defaultdict(int)
    for p in performances:
        ids, tempo = V.encode(p['arrays'], vocab, stats, 1.0, bos=True, eos=True)
        maqam = torch.tensor([V.MAQAM_TO_ID[p['maqam']]], device=device)
        state, nll = None, []
        for s in range(0, len(ids) - 1, chunk):
            x = torch.tensor(ids[None, s:s + chunk], device=device)
            t = torch.tensor(tempo[None, s:s + chunk], device=device)
            y = torch.tensor(ids[s + 1:s + 1 + chunk], device=device)
            logits, state = model(x[:, :len(y)], t[:, :len(y)], maqam, state)
            nll.append(nn.functional.cross_entropy(logits[0].float(), y, reduction='none').cpu().numpy())
        nll = np.concatenate(nll)
        targets = ids[1:]
        target_kinds = kinds[targets]
        events = int(np.sum((target_kinds >= 2) | (targets == eos)))  # a note ends at its duration token
        for scope in ('all', f"maqam/{p['maqam']}", f"group/{p['dataset_group']}"):
            totals[scope + '|nll'] += float(nll.sum())
            counts[scope + '|events'] += events
            totals[scope + '|pitch'] += float(nll[target_kinds == 1].sum())
            counts[scope + '|notes'] += int(np.sum(target_kinds == 1))
            totals[scope + '|duration'] += float(nll[target_kinds == 2].sum())
    result = {}
    for scope in sorted({k.split('|')[0] for k in totals}):
        result[scope] = {'bits_per_event': bits(totals[scope + '|nll'] / counts[scope + '|events']),
                         'pitch_bits_per_note': bits(totals[scope + '|pitch'] / counts[scope + '|notes']),
                         'duration_bits_per_note': bits(totals[scope + '|duration'] / counts[scope + '|notes']),
                         'events': counts[scope + '|events'], 'notes': counts[scope + '|notes']}
    return result


# ------------------------------------------------------------------ training

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def learning_rate(step, config, total_steps):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = min(1.0, (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps))
    return config.learning_rate * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def environment(device):
    info = {'python': sys.version.split()[0], 'torch': torch.__version__, 'platform': platform.platform(), 'device': str(device)}
    if device.type == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
    return info


# Fields added after the first Colab runs; left out of the resume signature at their defaults
# so checkpoints written by the earlier code can still be resumed.
LATER_DEFAULTS = {'modulation_oversample': 0.0, 'modulation_candidates': 4, 'rare_class_threshold': 0.02}


def resume_signature(config):
    values = asdict(config)
    return {k: v for k, v in values.items() if not (k in LATER_DEFAULTS and v == LATER_DEFAULTS[k])}


def train(data_dir, train_config, model_config, out_dir, device=None, log=print):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    package = load_package(data_dir)
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    model_config = V3Config(**{**asdict(model_config), 'vocab_size': len(vocab), 'pad_id': vocab[V.PAD],
                               'bos_id': vocab[V.BOS]})
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    seed_everything(train_config.seed)
    model = V3LSTM(model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.learning_rate, weight_decay=train_config.weight_decay)
    use_amp = train_config.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    rng = np.random.default_rng(train_config.seed)
    validation = package['validation']
    if train_config.max_validation_performances:  # smoke tests: alternate maqams so both are measured
        by_maqam = [[p for p in validation if p['maqam'] == m] for m in ('Bayati', 'Rast')]
        mixed = [p for pair in zip(*by_maqam) for p in pair]
        validation = mixed[:train_config.max_validation_performances]
    signature = {'train_config': resume_signature(train_config), 'model_config': asdict(model_config),
                 'manifest_sha256': package['manifest_sha256']}
    step, history, best, stale = 0, [], math.inf, 0
    if (out / 'last.pt').exists():
        state = torch.load(out / 'last.pt', map_location=device, weights_only=False)
        if state['signature'] != signature:
            raise RuntimeError(f'{out}/last.pt was made with a different config or data; use a new --out directory')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if use_amp and state['scaler']:
            scaler.load_state_dict(state['scaler'])
        elif state['scaler']:
            log('Resuming a GPU (mixed-precision) run without CUDA: continuing in float32 on this device')
        rng.bit_generator.state = state['numpy_rng']
        torch.set_rng_state(state['torch_rng'].cpu())
        if device.type == 'cuda' and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        step, history, best, stale = state['step'], state['history'], state['best'], state['stale']
        log(f'Resumed at step {step} (epoch {step // train_config.steps_per_epoch}), best {best:.4f} bits/event')
    sampler = WindowSampler(package['train'], vocab, stats, train_config, rng)
    total_steps = train_config.max_epochs * train_config.steps_per_epoch
    criterion = nn.CrossEntropyLoss(ignore_index=vocab[V.PAD])
    metadata = {'version': V.VERSION, 'vocabulary_sha256': package['vocabulary_sha256'],
                'manifest_sha256': package['manifest_sha256'], 'train_config': asdict(train_config),
                'test_set_used': False, 'training_performances': len(package['train'])}

    def checkpoint():
        torch.save({'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(), 'numpy_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None,
                    'step': step, 'history': history, 'best': best, 'stale': stale}, out / 'last.tmp')
        (out / 'last.tmp').replace(out / 'last.pt')  # atomic: an interrupted save never corrupts last.pt

    epoch_loss, epoch_tokens, started = 0.0, 0, time.perf_counter()
    while step < total_steps and stale < train_config.patience:
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(step, train_config, total_steps)
        tokens, tempo, maqam = sampler.batch()
        x = torch.from_numpy(tokens[:, :-1]).to(device)
        y = torch.from_numpy(tokens[:, 1:]).to(device)
        t = torch.from_numpy(tempo[:, :-1]).to(device)
        m = torch.from_numpy(maqam).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, _ = model(x, t, m)
            loss = criterion(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite training loss')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), train_config.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        valid = int((y != vocab[V.PAD]).sum())
        epoch_loss += loss.item() * valid
        epoch_tokens += valid
        step += 1
        if step % train_config.steps_per_epoch == 0:
            result = evaluate(model, validation, vocab, stats, device, train_config.eval_chunk)
            score = result['all']['bits_per_event']
            row = {'epoch': step // train_config.steps_per_epoch, 'step': step,
                   'train_bits_per_token': bits(epoch_loss / max(1, epoch_tokens)), 'validation': result,
                   'learning_rate': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - started}
            history.append(row)
            improved = score < best - train_config.min_delta_bits
            if score < best:
                best = score
                save(model, out / 'best.pt', {**metadata, 'epoch': row['epoch'], 'step': step, 'validation': result})
            stale = 0 if improved else stale + 1
            per_maqam = ''.join(f"{m} {result[f'maqam/{m}']['bits_per_event']:.4f}  "
                                for m in ('Bayati', 'Rast') if f'maqam/{m}' in result)
            log(f"epoch {row['epoch']:3d}  train {row['train_bits_per_token']:.4f} bits/token  "
                f"val {score:.4f} bits/event  pitch {result['all']['pitch_bits_per_note']:.4f}  {per_maqam}"
                f"{row['seconds']:.0f}s{'  *best*' if score == best else ''}")
            epoch_loss, epoch_tokens, started = 0.0, 0, time.perf_counter()
            checkpoint()
            (out / 'history.json').write_text(json.dumps(history, indent=1) + '\n', encoding='utf-8')
        elif step % train_config.save_every_steps == 0:
            checkpoint()
    checkpoint()
    report = {'name': train_config.name, 'model_config': asdict(model_config), 'train_config': asdict(train_config),
              'parameters': parameter_count(model), 'steps': step, 'epochs': step // train_config.steps_per_epoch,
              'stopped_early': stale >= train_config.patience, 'best_bits_per_event': best,
              'best_epoch': min(history, key=lambda r: r['validation']['all']['bits_per_event'])['epoch'] if history else None,
              'environment': environment(device), 'vocabulary_sha256': package['vocabulary_sha256'],
              'manifest_sha256': package['manifest_sha256'], 'test_set_used': False,
              'note': 'v3 bits/event are not comparable with v1/v2 bits/event (different, finer event information). '
                      'Compare pitch_bits_per_note and generation/listening results instead (src/v3/evaluate.py).'}
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report


def read_config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    train_keys = {f.name for f in fields(TrainConfig)}
    model_keys = {f.name for f in fields(V3Config)}
    unknown = set(data.get('train', {})) - train_keys | set(data.get('model', {})) - model_keys
    if unknown:
        raise ValueError(f'Unknown config keys: {sorted(unknown)}')
    return TrainConfig(**data.get('train', {})), V3Config(**data.get('model', {}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/processed/taqasim_v3')
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device')
    args = parser.parse_args()
    tc, mc = read_config(args.config)
    print(json.dumps(train(args.data, tc, mc, args.out, args.device), indent=1))
