"""Create dist/maqam_v3_finetune_bundle.zip: everything Notebook 08 needs for the fine-tuning experiment.

Contents: the v3 training code (numpy/torch only) including finetune.py and drift.py, the fine-tuning configs,
the taqasim_v3 data package (training + validation only; the frozen test set is never included) and the pinned
base checkpoint models/v3/v3_stretch_moderate_s42/best.pt. BUNDLE_MANIFEST.json records SHA-256 hashes that the
notebook verifies after unzipping. The bundle contains private derived data: keep it in your own Drive.

    python -m src.v3.package_finetune
"""

import hashlib
import json
from pathlib import Path
import zipfile

from src.v3.finetune import read_config, sha256_file
from src.v3.train import load_package

CODE = ['src/__init__.py', 'src/v3/__init__.py', 'src/v3/representation.py', 'src/v3/model.py', 'src/v3/train.py',
        'src/v3/finetune.py', 'src/v3/drift.py']
CONFIGS = 'configs/taqasim_v3/finetune'
DATA = 'data/processed/taqasim_v3'
OUTPUT = Path('dist/maqam_v3_finetune_bundle.zip')
PURPOSE = 'v3 fine-tuning: v3_finetune_teacher_forcing vs v3_finetune_scheduled_sampling (+ optional seed-43 pair)'


def run(root='.', data=DATA, output=OUTPUT):
    root = Path(root).resolve()
    package = load_package(root / data)   # refuses tampered data or any test performance
    configs = sorted((root / CONFIGS).glob('*.json'))
    bases = {read_config(c).base_checkpoint: read_config(c).base_checkpoint_sha256 for c in configs}
    for path, expected in bases.items():
        if sha256_file(root / path) != expected:
            raise RuntimeError(f'{path} does not match the SHA-256 pinned in the configs')
    files = [f for f in CODE if (root / f).is_file()] + [c.relative_to(root).as_posix() for c in configs]
    files += sorted(p.relative_to(root).as_posix() for p in (root / data).iterdir() if p.is_file())
    files += sorted(bases)
    manifest = {'purpose': PURPOSE, 'files': {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files},
                'base_checkpoints': bases, 'train_performances': len(package['train']),
                'validation_performances': len(package['validation']), 'test_performances_included': 0,
                'data_manifest_sha256': package['manifest_sha256']}
    out = root / output
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for f in files:
            archive.write(root / f, f)
        archive.writestr('BUNDLE_MANIFEST.json', json.dumps(manifest, indent=1, sort_keys=True))
    return {'bundle': str(out), 'bytes': out.stat().st_size, 'files': len(files) + 1,
            'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default=DATA)
    parser.add_argument('--output', default=str(OUTPUT))
    args = parser.parse_args()
    print(json.dumps(run('.', args.data, Path(args.output)), indent=1))
