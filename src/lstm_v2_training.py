"""Phase 2 targeted retraining on the UNCHANGED frozen taqasim_v1 tokens.

Why: models/lstm_v1 stopped at its 16-epoch cap while validation loss was still
falling (best epoch 15 of 16), so it never reached early stopping. This module
asks the smallest informative questions first:

  lstm_v2_long  identical architecture/vocabulary/seed; only the epoch budget grows
  lstm_v2_h256  one capacity ablation (hidden 256, dropout 0.3), same budget

Nothing about preprocessing, vocabulary or splits changes, so v1 and v2 are
directly comparable on the same validation targets. Outputs go to
models/lstm_v2/<run>/; models/lstm_v1 is never written. No test data is read.

Run from the repository root:
    python -m src.lstm_v2_training lstm_v2_long
    python -m src.lstm_v2_training lstm_v2_h256
"""

from dataclasses import asdict
import json
import platform
import sys
import time
from pathlib import Path

import torch

from src import lstm_training as L
from src import taqasim as T
from src.lstm_model import MaqamLSTM, ModelConfig

OUTPUT = Path('models/lstm_v2')
RUNS = {
    'lstm_v2_long': (ModelConfig(), L.TrainingConfig(max_epochs=40, patience=4)),
    'lstm_v2_h256': (ModelConfig(hidden_dim=256, dropout=0.3), L.TrainingConfig(max_epochs=40, patience=4)),
}


def protected_hashes(root):
    root = Path(root)
    hashes = L.snapshot_inputs(root)
    for p in sorted((root / 'models/lstm_v1').rglob('*')):
        if p.is_file():
            hashes[p.relative_to(root).as_posix()] = T.sha256(p.read_bytes())
    return hashes


def run(name, root='.'):
    root = Path(root).resolve()
    model_config, training_config = RUNS[name]
    out = root / OUTPUT / name
    if (out / 'report.json').exists():
        raise RuntimeError(f'{out} already has a finished report; use a new run name instead of overwriting')
    before = protected_hashes(root)
    data = L.load_frozen_data(root)
    L.seed_everything(training_config.seed, training_config.threads)
    model = MaqamLSTM(model_config)
    started = time.perf_counter()
    model, history, metadata = L.train_model(model, data['train'], data['validation'], out, training_config,
                                             data['vocabulary_sha256'], resume=True)
    rows = L.evaluate(model, data['validation'])
    report = {
        'run': name, 'question': __doc__.split('asks the smallest informative questions first:')[1].split('Nothing')[0].strip(),
        'model_config': asdict(model_config), 'training_config': asdict(training_config),
        'parameters': sum(p.numel() for p in model.parameters()),
        'epochs_run': len(history), 'best_epoch': metadata['epoch'],
        'stopped_early': len(history) < training_config.max_epochs,
        'validation': L.grouped_metrics(rows), 'history': history,
        'wall_seconds_this_session': time.perf_counter() - started,
        'environment': {'python': sys.version, 'torch': torch.__version__, 'platform': platform.platform(),
                        'device': 'cpu', 'threads': training_config.threads, 'deterministic_algorithms': True},
        'vocabulary_sha256': data['vocabulary_sha256'], 'representation': 'taqasim_v1 (unchanged, 374 tokens)',
        'training_performances': len(data['train'].performances), 'test_set_used': False,
    }
    after = protected_hashes(root)
    if before != after:
        raise RuntimeError('A protected input or the v1 checkpoint changed during training')
    report['protected_inputs_unchanged'] = len(before)
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    result = run(sys.argv[1])
    overall = next(r for r in result['validation'] if r['group'] == 'all' and r['weighting'] == 'token')
    print(json.dumps({'run': result['run'], 'best_epoch': result['best_epoch'], 'epochs_run': result['epochs_run'],
                      'perplexity': overall['perplexity'], 'accuracy': overall['accuracy'],
                      'top5_accuracy': overall['top5_accuracy']}, indent=2))
