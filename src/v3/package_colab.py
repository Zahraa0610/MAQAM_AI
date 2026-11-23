"""Create dist/maqam_v3_colab_bundle.zip: everything Notebook 07 needs, nothing else.

Contents: the self-contained v3 training code (numpy/torch only), the experiment
configs, and the taqasim_v3 data package (training + validation performances only;
the frozen test set is never included). BUNDLE_MANIFEST.json records SHA-256 hashes
that the notebook verifies after unzipping.

    python -m src.v3.build            # if data/processed/taqasim_v3 is missing or stale
    python -m src.v3.package_colab
"""

import hashlib
import json
from pathlib import Path
import zipfile

from src.v3.train import load_package

CODE = ['src/v3/__init__.py', 'src/v3/representation.py', 'src/v3/model.py', 'src/v3/train.py']
CONFIGS = 'configs/taqasim_v3'
DATA = 'data/processed/taqasim_v3'
OUTPUT = Path('dist/maqam_v3_colab_bundle.zip')
PURPOSE = ('v3 round 2: v3_main_s43, v3_modulation_s42/s43, v3_stretch_moderate_s42/s43 '
           '(round-1 configs kept for reproducibility)')


def run(root='.', data=DATA, output=OUTPUT):
    root = Path(root).resolve()
    package = load_package(root / data)  # refuses tampered data or any test performance
    files = CODE + sorted(p.relative_to(root).as_posix() for p in (root / CONFIGS).rglob('*.json'))
    files += sorted(p.relative_to(root).as_posix() for p in (root / data).iterdir() if p.is_file())
    manifest = {'purpose': PURPOSE,
                'files': {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in files},
                'train_performances': len(package['train']), 'validation_performances': len(package['validation']),
                'test_performances_included': 0, 'data_manifest_sha256': package['manifest_sha256']}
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
