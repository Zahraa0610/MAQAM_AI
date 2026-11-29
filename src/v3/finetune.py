"""Fine-tune an existing v3 checkpoint with teacher forcing (control) or scheduled sampling (Bengio et al., 2015).

    python -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_teacher_forcing.json
    python -m src.v3.finetune --config configs/taqasim_v3/finetune/v3_finetune_scheduled_sampling.json

Both modes start from the SAME pinned checkpoint (SHA-256 checked), use the SAME data stream (window choice,
time stretch, balance: the numpy generator is seeded identically and scheduled sampling draws its random numbers
from a separate torch generator), the same optimizer, learning-rate schedule and budget. With a zero
substitution probability a scheduled-sampling step runs the exact teacher-forcing code, so the two runs are
identical until the first epoch with a non-zero probability.

Scheduled sampling, as implemented here (docs/v3_scheduled_sampling.md explains every choice):
* Sequential, not two-pass: the window is unrolled one token at a time, and a substituted input is drawn from
  the model's OWN predictive distribution given the already-mixed history, as during generation. Gradients
  flow through the LSTM state; the sampled token itself is a constant (standard practice).
* Kind-preserving: only PITCH inputs are ever replaced, and only by another pitch token (never P:UNK). The event
  structure (which events are notes, rests or phrase breaks), every duration token and therefore every tempo
  condition stay exactly as in the data, so the token grammar holds and the causal tempo input is unchanged.
* Prompt-like prefix: the first `ss_prefix_events` events of each window are always ground truth (the 32-event
  prompt of generation).
* Inconsistent targets: the loss on the duration token that directly follows a substituted pitch is masked
  (that target describes how long the musician held a DIFFERENT note). All other targets are kept, which is what
  teaches recovery: "after your own deviation, continue as the musician did".
* Never sees the future: the token substituted at position i is sampled from the logits at position i-1, which
  depend only on inputs 0..i-1 (tests/test_v3_finetune.py checks this by perturbing future inputs).

Outputs (in a NEW folder; the base checkpoint is never written): epoch_<k>.pt (CPU weights after each epoch),
final.pt (weights after the fixed budget: no validation-based selection), last.pt (full resumable state,
atomic writes), history.json, report.json.
"""

import argparse
from dataclasses import asdict, dataclass, field, fields, replace
import hashlib
import json
import math
from pathlib import Path
import time
import zlib

import numpy as np
import torch
from torch import nn

from src.v3 import drift as DR
from src.v3 import representation as V
from src.v3 import train as TR
from src.v3.model import bits, generate, load, save

MODES = ('teacher_forcing', 'scheduled_sampling')


@dataclass
class FinetuneConfig:
    name: str = 'v3_finetune'
    mode: str = 'teacher_forcing'
    base_checkpoint: str = 'models/v3/v3_stretch_moderate_s42/best.pt'
    base_checkpoint_sha256: str = ''
    seed: int = 42
    batch_size: int = 32
    window: int = 256
    steps_per_epoch: int = 100          # one "epoch" = 100 steps, as in the original v3 training
    epochs: int = 5
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 50              # best.pt has no optimizer state: AdamW moments start from zero
    min_lr_ratio: float = 0.1           # cosine decay to 10% of the peak by the end of the budget
    gradient_clip: float = 1.0
    # Scheduled sampling: probability, per epoch, that an eligible pitch INPUT is replaced by the model's own sample.
    ss_schedule: list = field(default_factory=lambda: [0.0, 0.05, 0.10, 0.15, 0.20])
    ss_prefix_events: int = 32
    ss_temperature: float = 1.0
    ss_mask_substituted_duration_loss: bool = True
    save_every_steps: int = 50
    eval_chunk: int = 512
    amp: bool = True                    # used only on CUDA
    max_validation_performances: int = 0
    probe_tasks: int = 106              # free-running drift probe per epoch (0 = off); validation tasks only
    probe_events: int = 32


# ------------------------------------------------------------------ configuration

def read_config(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    values = data.get('finetune', {})
    unknown = set(values) - {f.name for f in fields(FinetuneConfig)}
    if unknown:
        raise ValueError(f'Unknown fine-tuning config keys: {sorted(unknown)}')
    config = FinetuneConfig(**values)
    validate(config)
    return config


def validate(config):
    if config.mode not in MODES:
        raise ValueError(f'mode must be one of {MODES}')
    if len(config.ss_schedule) != config.epochs:
        raise ValueError('ss_schedule needs exactly one probability per epoch')
    if any(not 0 <= p < 1 for p in config.ss_schedule):
        raise ValueError('scheduled-sampling probabilities must be in [0, 1)')
    if config.mode == 'teacher_forcing' and any(config.ss_schedule):
        raise ValueError('the teacher-forcing control must have an all-zero ss_schedule')
    if config.ss_temperature <= 0 or config.ss_prefix_events < 0:
        raise ValueError('ss_temperature must be > 0 and ss_prefix_events >= 0')


def matched_fields(a, b):
    """Fields in which two fine-tuning configs differ (the control and the treatment may differ only in
    name, mode and ss_schedule; seed pairs may also differ in name/seed)."""
    return {k for k, v in asdict(a).items() if v != getattr(b, k)}


def substitution_probability(config, step):
    if config.mode != 'scheduled_sampling':
        return 0.0
    return float(config.ss_schedule[min(step // config.steps_per_epoch, config.epochs - 1)])


def learning_rate(config, step, total_steps):
    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps
    progress = min(1.0, (step - config.warmup_steps) / max(1, total_steps - config.warmup_steps))
    floor = config.min_lr_ratio
    return config.learning_rate * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ------------------------------------------------------------------ scheduled sampling core

def vocabulary_tensors(vocab, device):
    kinds = torch.as_tensor(V.token_kinds(vocab), dtype=torch.long, device=device)
    is_pitch = kinds == 1
    sample_support = is_pitch.clone()
    sample_support[vocab['P:UNK']] = False          # generation never emits UNK, so neither does sampling here
    event_end = (kinds == 2) | (kinds == 3) | (kinds == 4)
    return {'kinds': kinds, 'is_pitch': is_pitch, 'sample_support': sample_support, 'event_end': event_end}


def eligible_positions(x, tensors, prefix_events):
    """[B, T] bool: input positions holding a ground-truth pitch token after the first `prefix_events` events."""
    ends = tensors['event_end'][x].long()
    completed_before = torch.cumsum(ends, dim=1) - ends
    eligible = tensors['is_pitch'][x] & (completed_before >= prefix_events)
    eligible[:, 0] = False
    return eligible


def scheduled_forward(model, x, tempo, maqam, probability, tensors, generator, prefix_events=32, temperature=1.0):
    """Sequential forward pass with scheduled sampling of pitch inputs.

    x, tempo: [B, T] ground-truth inputs and their causal tempo ids; maqam: [B].
    Returns logits [B, T, V], substituted [B, T] (input positions replaced) and changed [B, T] (replaced by a
    DIFFERENT pitch than the musician's). The substitution decision for every position is drawn up front from
    `generator` (one uniform per position), so random-number use does not depend on the model's outputs."""
    batch, steps = x.shape
    coins = torch.rand((batch, steps), generator=generator, device=x.device) < probability
    candidates = coins & eligible_positions(x, tensors, prefix_events)
    substituted = torch.zeros_like(candidates)
    changed = torch.zeros_like(candidates)
    state, previous, outputs = None, None, []
    for i in range(steps):
        token = x[:, i]
        rows = candidates[:, i]
        if i > 0 and bool(rows.any()):
            with torch.no_grad():
                logits = previous[rows].detach().float() / temperature
                logits = logits.masked_fill(~tensors['sample_support'], float('-inf'))
                sample = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator).squeeze(1)
            token = token.clone()
            changed[rows, i] = sample != token[rows]
            token[rows] = sample
            substituted[:, i] = rows
        out, state = model(token[:, None], tempo[:, i:i + 1], maqam, state)
        previous = out[:, 0]
        outputs.append(out)
    return torch.cat(outputs, dim=1), substituted, changed


def masked_targets(y, substituted, pad_id, enabled=True):
    """Ignore the loss on the target right after a substituted pitch input (that note's human duration)."""
    return y.masked_fill(substituted, pad_id) if enabled else y


# ------------------------------------------------------------------ free-running probe (validation only)

def probe(model, package, tasks, characteristic, profiles, n_tasks, events, device):
    """Free-running generation on validation tasks (T=1, +/-12 guard, tempo lock, fixed rng per task):
    mean drift measures per maqam. Monitoring only; never used to select a checkpoint."""
    if not n_tasks:
        return None
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    by_id = {p['performance_id']: p for p in package['validation']}
    rows = {'Bayati': [], 'Rast': []}
    model.eval()
    for task in sorted(tasks, key=lambda t: t['task_id'])[:n_tasks]:
        p = by_id[task['performance_id']]
        a = p['arrays']
        ids, tempo = V.encode(a, vocab, stats, 1.0, task['prompt_start'], task['cut'], bos=task['prompt_start'] == 0)
        prompt_events = DR.arrays_to_events(a, task['prompt_start'], task['cut'])
        offsets = DR.pitches(prompt_events)
        rng = np.random.default_rng([7, zlib.crc32(task['task_id'].encode())])
        g = generate(model, ids, tempo, p['maqam'], vocab, events, rng, tempo_mode='lock', stats=stats,
                     register=(min(offsets) - 12, max(offsets) + 12))
        rows[p['maqam']].append(DR.continuation_measures(prompt_events, DR.events(g['tokens']),
                                                         characteristic[p['maqam']], profiles[p['maqam']]))
    keys = ('characteristic_share', 'characteristic_share_late', 'pc_tvd_training', 'repeated_pitch_4gram',
            'longest_pitch_loop', 'outside_prompt_register', 'abs_register_drift_late', 'large_leap_fraction')
    out = {}
    for maqam, rs in rows.items():
        if rs:
            out[maqam] = {k: float(np.mean([r[k] for r in rs if r[k] is not None])) for k in keys}
            out[maqam]['tasks'] = len(rs)
    return out


# ------------------------------------------------------------------ training

def finetune(data_dir, config, out_dir, device=None, log=print, root='.'):
    validate(config)
    root = Path(root)
    out = Path(out_dir)
    base = root / config.base_checkpoint
    if out.resolve() == base.parent.resolve() or (out / 'best.pt').exists():
        raise RuntimeError(f'{out} holds an existing trained run; fine-tuning always writes to a new folder')
    if not config.base_checkpoint_sha256:
        raise ValueError('pin base_checkpoint_sha256 in the config')
    actual = sha256_file(base)
    if actual != config.base_checkpoint_sha256:
        raise RuntimeError(f'base checkpoint {base} has SHA-256 {actual[:12]}, config pins {config.base_checkpoint_sha256[:12]}')
    package = TR.load_package(data_dir)
    vocab, stats = package['vocabulary']['token_to_id'], package['vocabulary']['stats']
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model, base_meta = load(base, device=device, expected_vocabulary_sha256=package['vocabulary_sha256'])
    if base_meta.get('test_set_used') is not False:
        raise RuntimeError('base checkpoint does not declare test_set_used = false')
    out.mkdir(parents=True, exist_ok=True)
    TR.seed_everything(config.seed)
    # Data distribution exactly as in the base run (balance, time-stretch, modulation sampling), new batch shape.
    base_train = TR.TrainConfig(**base_meta['train_config'])
    data_config = replace(base_train, batch_size=config.batch_size, window=config.window)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    use_amp = config.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    rng = np.random.default_rng(config.seed)
    ss_generator = torch.Generator(device=device)
    ss_generator.manual_seed(config.seed + 1_000_003)   # separate stream: data windows identical across modes
    validation = package['validation']
    if config.max_validation_performances:
        by_maqam = [[p for p in validation if p['maqam'] == m] for m in ('Bayati', 'Rast')]
        validation = [p for pair in zip(*by_maqam) for p in pair][:config.max_validation_performances]
    tasks_path = Path(data_dir) / 'v3_validation_tasks.json'
    tasks = json.loads(tasks_path.read_text(encoding='utf-8'))['tasks'] if config.probe_tasks else []
    characteristic = {m: set(int(c) for c in cs) for m, cs in TR.rare_classes(package['train'], 0.025).items()}
    profiles = DR.training_profiles(package['train'])
    tensors = vocabulary_tensors(vocab, device)
    pad = vocab[V.PAD]
    signature = {'config': asdict(config), 'base_sha256': actual, 'manifest_sha256': package['manifest_sha256']}
    metadata = {'version': V.VERSION, 'vocabulary_sha256': package['vocabulary_sha256'],
                'manifest_sha256': package['manifest_sha256'], 'train_config': asdict(config),
                'base_checkpoint': config.base_checkpoint, 'base_checkpoint_sha256': actual,
                'base_train_config': base_meta['train_config'], 'finetune_mode': config.mode,
                'selection': 'fixed budget: weights after the last epoch (no validation-based selection)',
                'test_set_used': False, 'training_performances': len(package['train'])}
    total_steps = config.epochs * config.steps_per_epoch
    step, history, resumed_totals = 0, [], None
    if (out / 'last.pt').exists():
        state = torch.load(out / 'last.pt', map_location=device, weights_only=False)
        if state['signature'] != signature:
            raise RuntimeError(f'{out}/last.pt was made with a different config, base checkpoint or data; use a new folder')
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
        if state.get('ss_generator') is not None and state.get('ss_generator_device') == device.type:
            ss_generator.set_state(state['ss_generator'].cpu())
        elif state.get('ss_generator') is not None:
            log('Resuming on a different device type: the scheduled-sampling random stream restarts from its seed')
        step, history = state['step'], state['history']
        resumed_totals = state.get('totals')
        log(f'Resumed at step {step} (epoch {step // config.steps_per_epoch} of {config.epochs})')
    sampler = TR.WindowSampler(package['train'], vocab, stats, data_config, rng)
    criterion = nn.CrossEntropyLoss(ignore_index=pad)

    def checkpoint():
        torch.save({'signature': signature, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scaler': scaler.state_dict(), 'numpy_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                    'cuda_rng': torch.cuda.get_rng_state() if device.type == 'cuda' else None,
                    'ss_generator': ss_generator.get_state(), 'ss_generator_device': device.type,
                    'step': step, 'history': history, 'totals': totals}, out / 'last.tmp')
        (out / 'last.tmp').replace(out / 'last.pt')

    if step == 0 and not history:   # epoch 0 = the base checkpoint itself, for the curves
        result = TR.evaluate(model, validation, vocab, stats, device, config.eval_chunk)
        history.append({'epoch': 0, 'step': 0, 'ss_probability': None, 'validation': result,
                        'probe': probe(model, package, tasks, characteristic, profiles, config.probe_tasks,
                                       config.probe_events, device)})
        log(f"epoch   0  (base)  val {result['all']['bits_per_event']:.4f} bits/event  pitch "
            f"{result['all']['pitch_bits_per_note']:.4f}")
    totals = resumed_totals or {'loss': 0.0, 'tokens': 0, 'eligible': 0, 'substituted': 0, 'changed': 0}
    started = time.perf_counter()
    while step < total_steps:
        model.train()
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(config, step, total_steps)
        probability = substitution_probability(config, step)
        tokens, tempo, maqam = sampler.batch()
        x = torch.from_numpy(tokens[:, :-1]).to(device)
        y = torch.from_numpy(tokens[:, 1:]).to(device)
        t = torch.from_numpy(tempo[:, :-1]).to(device)
        m = torch.from_numpy(maqam).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            if probability > 0:
                logits, substituted, changed = scheduled_forward(model, x, t, m, probability, tensors, ss_generator,
                                                                 config.ss_prefix_events, config.ss_temperature)
            else:
                logits, _ = model(x, t, m)
                substituted = changed = torch.zeros_like(x, dtype=torch.bool)
            target = masked_targets(y, substituted, pad, config.ss_mask_substituted_duration_loss)
            loss = criterion(logits.float().reshape(-1, logits.shape[-1]), target.reshape(-1))
        if not torch.isfinite(loss):
            raise RuntimeError(f'Non-finite training loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        valid = int((target != pad).sum())
        totals['loss'] += loss.item() * valid
        totals['tokens'] += valid
        totals['eligible'] += int(eligible_positions(x, tensors, config.ss_prefix_events).sum())
        totals['substituted'] += int(substituted.sum())
        totals['changed'] += int(changed.sum())
        step += 1
        if step % config.steps_per_epoch == 0:
            epoch = step // config.steps_per_epoch
            result = TR.evaluate(model, validation, vocab, stats, device, config.eval_chunk)
            row = {'epoch': epoch, 'step': step, 'ss_probability': probability,
                   'train_bits_per_token': bits(totals['loss'] / max(1, totals['tokens'])),
                   'substitution_rate': totals['substituted'] / max(1, totals['eligible']),
                   'changed_rate': totals['changed'] / max(1, totals['eligible']),
                   'learning_rate': optimizer.param_groups[0]['lr'], 'validation': result,
                   'probe': probe(model, package, tasks, characteristic, profiles, config.probe_tasks,
                                  config.probe_events, device),
                   'seconds': time.perf_counter() - started}
            history.append(row)
            save(model, out / f'epoch_{epoch}.pt', {**metadata, 'epoch': epoch, 'step': step, 'validation': result})
            bayati = (row['probe'] or {}).get('Bayati', {})
            log(f"epoch {epoch:3d}  p={probability:.2f} (inputs changed {100 * row['changed_rate']:.1f}%)  "
                f"train {row['train_bits_per_token']:.4f} bits/token  val {result['all']['bits_per_event']:.4f} bits/event  "
                f"pitch {result['all']['pitch_bits_per_note']:.4f}"
                + (f"  probe Bayati colour {100 * bayati['characteristic_share']:.1f}% "
                   f"(late {100 * bayati['characteristic_share_late']:.1f}%)" if bayati else '')
                + f"  {row['seconds']:.0f}s")
            totals = {k: 0 if isinstance(v, int) else 0.0 for k, v in totals.items()}
            started = time.perf_counter()
            checkpoint()
            (out / 'history.json').write_text(json.dumps(history, indent=1) + '\n', encoding='utf-8')
        elif step % config.save_every_steps == 0:
            checkpoint()
    checkpoint()
    final = history[-1]
    save(model, out / 'final.pt', {**metadata, 'epoch': final['epoch'], 'step': step, 'validation': final['validation']})
    report = {'name': config.name, 'mode': config.mode, 'config': asdict(config), 'steps': step,
              'epochs': step // config.steps_per_epoch, 'base_checkpoint': config.base_checkpoint,
              'base_checkpoint_sha256': actual, 'base_validation': history[0]['validation']['all'],
              'final_validation': final['validation']['all'], 'environment': TR.environment(device),
              'vocabulary_sha256': package['vocabulary_sha256'], 'manifest_sha256': package['manifest_sha256'],
              'selection': metadata['selection'], 'test_set_used': False,
              'note': 'Validation loss is teacher-forced; it does not measure generation quality. '
                      'Evaluate with python -m src.v3.finetune_evaluate.'}
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n', encoding='utf-8')
    return report


def export_runs(runs_dir, names, target, configs_dir='configs/taqasim_v3/finetune', vocabulary_sha256=None):
    """ZIP finished runs for src.v3.import_runs: <run>/{final.pt, report.json, history.json, config.json} plus
    EXPORT_MANIFEST.json (SHA-256 of every file). last.pt and per-epoch weights stay on Drive."""
    import zipfile
    runs_dir, target = Path(runs_dir), Path(target)
    entries, exported, skipped = {}, [], []
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            run = runs_dir / name
            if not (run / 'report.json').exists() or not (run / 'final.pt').exists():
                skipped.append(name)
                continue
            _, meta = load(run / 'final.pt', device='cpu', expected_vocabulary_sha256=vocabulary_sha256)
            if meta.get('test_set_used') is not False or meta['train_config']['name'] != name:
                raise RuntimeError(f'{name}: unexpected checkpoint metadata')
            files = {f'{name}/{f}': run / f for f in ('final.pt', 'report.json', 'history.json')}
            files[f'{name}/config.json'] = Path(configs_dir) / f'{name}.json'
            for arcname, path in files.items():
                archive.write(path, arcname)
                entries[arcname] = sha256_file(path)
            exported.append(name)
        archive.writestr('EXPORT_MANIFEST.json', json.dumps(
            {'kind': 'v3_finetune', 'files': entries, 'vocabulary_sha256': meta['vocabulary_sha256'] if exported else None,
             'test_set_used': False}, indent=1, sort_keys=True))
    return {'zip': str(target), 'exported': exported, 'skipped': skipped}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/processed/taqasim_v3')
    parser.add_argument('--config', required=True)
    parser.add_argument('--out', help='default: models/v3/<config name>')
    parser.add_argument('--device')
    args = parser.parse_args()
    cfg = read_config(args.config)
    print(json.dumps(finetune(args.data, cfg, args.out or f'models/v3/{cfg.name}', args.device), indent=1))
