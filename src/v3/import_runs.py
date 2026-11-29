"""Safely import Colab-trained v3 runs (Notebook 07, Step 8 export) into models/v3/.

    python -m src.v3.import_runs dist/maqam_v3_round2_runs.zip            # import
    python -m src.v3.import_runs dist/maqam_v3_round2_runs.zip --dry-run  # check only
    python -m src.v3.import_runs dist/maqam_v3_finetune_runs.zip --configs configs/taqasim_v3/finetune   # fine-tuned runs

Guarantees:
* never overwrites: refuses a run whose folder already exists in models/v3/, and refuses the
  round-1 names (v3_main, v3_no_tempo, v3_no_stretch) outright;
* every file must be listed in EXPORT_MANIFEST.json with a matching SHA-256, and nothing
  else may be in the ZIP (no paths outside <run>/<file>);
* each run's config.json must be byte-identical to the local <configs>/<run>.json (default
  configs/taqasim_v3/experiments; fine-tuned runs use configs/taqasim_v3/finetune);
* the weights (best.pt, or final.pt for fixed-budget fine-tuned runs) must load on CPU with weights_only=True, match the local v3 vocabulary
  fingerprint and report test_set_used = False.
Files are first extracted into a temporary folder and moved into place only after all checks pass.
"""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
import zipfile

from src.v3.model import load

PROTECTED = {'v3_main', 'v3_no_tempo', 'v3_no_stretch'}
ALLOWED_FILES = {'best.pt', 'final.pt', 'report.json', 'history.json', 'config.json'}
WEIGHTS = ('best.pt', 'final.pt')
DATA_MANIFEST = Path('data/processed/taqasim_v3/v3_manifest.json')
CONFIGS = Path('configs/taqasim_v3/experiments')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check_zip(archive, configs=CONFIGS, data_manifest=DATA_MANIFEST):
    """Validate the export; returns {run: {file: bytes}}. Raises ValueError on any problem."""
    names = archive.namelist()
    if 'EXPORT_MANIFEST.json' not in names:
        raise ValueError('EXPORT_MANIFEST.json missing: not a Notebook 07 export')
    manifest = json.loads(archive.read('EXPORT_MANIFEST.json'))
    if manifest.get('test_set_used') is not False:
        raise ValueError('export does not declare test_set_used = false')
    vocabulary_sha = json.loads(Path(data_manifest).read_text(encoding='utf-8'))['files']['v3_vocabulary.json']
    if manifest.get('vocabulary_sha256') != vocabulary_sha:
        raise ValueError('export was trained with a different v3 vocabulary')
    members = [n for n in names if n != 'EXPORT_MANIFEST.json' and not n.endswith('/')]
    if set(members) != set(manifest['files']):
        raise ValueError(f'ZIP contents and manifest differ: {sorted(set(members) ^ set(manifest["files"]))}')
    runs = {}
    for name in members:
        path = PurePosixPath(name)
        if path.is_absolute() or len(path.parts) != 2 or '..' in path.parts or path.parts[1] not in ALLOWED_FILES:
            raise ValueError(f'unexpected path in export: {name}')
        data = archive.read(name)
        if sha256(data) != manifest['files'][name]:
            raise ValueError(f'{name}: SHA-256 mismatch (corrupted download?)')
        runs.setdefault(path.parts[0], {})[path.parts[1]] = data
    for run, files in runs.items():
        if run in PROTECTED:
            raise ValueError(f'{run} is a round-1 run; it is never imported over the existing one')
        if sum(w in files for w in WEIGHTS) != 1 or 'config.json' not in files:
            raise ValueError(f'{run}: config.json and exactly one of best.pt / final.pt are required')
        local = Path(configs) / f'{run}.json'
        if not local.is_file() or local.read_bytes() != files['config.json']:
            raise ValueError(f'{run}: config differs from local {local} (or is missing)')
    return runs, vocabulary_sha


def import_runs(zip_path, dest='models/v3', dry_run=False, configs=CONFIGS, data_manifest=DATA_MANIFEST):
    dest = Path(dest)
    with zipfile.ZipFile(zip_path) as archive:
        runs, vocabulary_sha = check_zip(archive, configs, data_manifest)
    existing = [run for run in runs if (dest / run).exists()]
    if existing:
        raise ValueError(f'refusing to overwrite existing run folders: {existing}')
    summary = {}
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest, prefix='.import_') as tmp:
        for run, files in sorted(runs.items()):
            staging = Path(tmp) / run
            staging.mkdir()
            for name, data in files.items():
                (staging / name).write_bytes(data)
            weights = next(w for w in WEIGHTS if w in files)
            model, meta = load(staging / weights, device='cpu', expected_vocabulary_sha256=vocabulary_sha)
            if meta.get('test_set_used') is not False:
                raise ValueError(f'{run}: checkpoint metadata does not declare test_set_used = false')
            if meta['train_config']['name'] != run:
                raise ValueError(f"{run}: checkpoint was trained as {meta['train_config']['name']!r}")
            summary[run] = {'best_epoch': meta['epoch'], 'bits_per_event': meta['validation']['all']['bits_per_event'],
                            'pitch_bits_per_note': meta['validation']['all']['pitch_bits_per_note']}
        if not dry_run:
            for run in sorted(runs):
                shutil.move(str(Path(tmp) / run), str(dest / run))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('zip')
    parser.add_argument('--dest', default='models/v3')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--configs', default=str(CONFIGS), help='folder holding <run>.json (configs/taqasim_v3/finetune for fine-tuned runs)')
    args = parser.parse_args()
    result = import_runs(args.zip, args.dest, args.dry_run, configs=args.configs)
    for run, s in result.items():
        print(f"{run:25s} best epoch {s['best_epoch']:3d}  {s['bits_per_event']:.4f} bits/event  "
              f"pitch {s['pitch_bits_per_note']:.4f} bits/note  {'(checked only)' if args.dry_run else '-> ' + args.dest + '/' + run}")
