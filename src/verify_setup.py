"""Reviewer setup check: environment, required artifacts (with SHA-256) and what each experiment needs.

    python -m src.verify_setup            # check against docs/REVIEWER_ARTIFACT_MANIFEST.json
    python -m src.verify_setup --write    # (maintainers) regenerate the manifest from the local copy

Nothing is downloaded or modified. Each missing artifact is reported with how to obtain or rebuild it.
"""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

MANIFEST = Path('docs/REVIEWER_ARTIFACT_MANIFEST.json')

ARTIFACTS = [
    # path, how to obtain, licence status, needed for
    ('data/raw/taqasim/taqasim_midi.zip', 'public download (README step 2): urllib from src.taqasim.ARCHIVE_URL', 'no explicit licence (public GitHub repo)', ['preprocessing', 'pitch-bend study']),
    ('data/processed/taqasim_v1/performances.jsonl', 'python -m src.taqasim_preprocessing (verifies frozen manifests)', 'derived from the dataset; not redistributed', ['everything']),
    ('data/processed/taqasim_v1/vocabulary.json', 'python -m src.taqasim_preprocessing', 'derived', ['everything']),
    ('data/processed/taqasim_v1/artifact_manifest.json', 'python -m src.taqasim_preprocessing', 'derived', ['everything']),
    ('data/processed/taqasim_v1/train_examples.jsonl', 'python -m src.taqasim_preprocessing', 'derived', ['LSTM training / scoring']),
    ('data/processed/taqasim_v1/validation_examples.jsonl', 'python -m src.taqasim_preprocessing', 'derived', ['LSTM scoring']),
    ('models/lstm_v1/best.pt', 'private team ZIP (src.team_transfer) or Notebook 06 retraining (~35 min CPU)', 'derived checkpoint; private', ['website default', 'final evaluation', 'studies']),
    ('models/lstm_v2/lstm_v2_long/best.pt', 'private team ZIP or python -m src.lstm_v2_training lstm_v2_long', 'derived checkpoint; private', ['website', 'final evaluation']),
    ('models/ngram_v1/rast_order4.json.gz', 'private team ZIP or Notebook 05 (seconds)', 'derived', ['website', 'final evaluation']),
    ('models/ngram_v1/bayati_order4.json.gz', 'private team ZIP or Notebook 05', 'derived', ['website', 'final evaluation']),
    ('models/ngram_v1/metadata.json', 'private team ZIP or Notebook 05', 'derived', ['website status']),
    ('models/playback_duration_v1/decoder_profile.json', 'private team ZIP', 'derived (training medians)', ['website', 'pitch-bend study']),
    ('models/motion_ngram_v1/selection/models/metadata.json', 'python -m src.motion_study select (about 2 min CPU)', 'derived', ['website (pitch x interval n-gram)', 'final evaluation']),
    ('models/motion_ngram_v1/selection/models/pitch_space.json.gz', 'python -m src.motion_study select', 'derived', ['website', 'final evaluation']),
    ('models/motion_ngram_v1/selection/models/interval_space.json.gz', 'python -m src.motion_study select', 'derived', ['website', 'final evaluation']),
    ('models/pitchbend_v1/expression_profile.json', 'python -m src.pitchbend_study (needs the raw ZIP)', 'derived (training statistics)', ['website vibrato toggle']),
    ('models/v3/v3_main/best.pt', 'private team ZIP (Colab-trained)', 'derived checkpoint; private', ['website (experimental v3)']),
    ('models/v3/v3_stretch_moderate_s42/best.pt', 'private team ZIP (Colab-trained)', 'derived checkpoint; private', ['website default (MAQAM AI - LSTM)', 'final selection study']),
    ('data/processed/taqasim_v3/v3_vocabulary.json', 'python -m src.v3.build', 'derived', ['website (experimental v3)']),
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write():
    entries = []
    for path, how, licence, needed in ARTIFACTS:
        p = Path(path)
        entries.append({'path': path, 'sha256': sha256(p) if p.exists() else None, 'bytes': p.stat().st_size if p.exists() else None,
                        'obtain': how, 'licence': licence, 'needed_for': needed})
    MANIFEST.write_text(json.dumps({'note': 'Expected local artifacts for reproducing MAQAM AI. Private files are never committed; '
                                            'see docs/REVIEWER_GUIDE.md for lawful access.', 'artifacts': entries}, indent=2) + '\n', encoding='utf-8')
    print(f'wrote {MANIFEST} ({len(entries)} artifacts)')


def check():
    ok = True
    print(f'Python {platform.python_version()} ({sys.executable})', '' if sys.version_info >= (3, 10) else '  <-- needs 3.10+')
    ok &= sys.version_info >= (3, 10)
    for module in ('numpy', 'torch', 'mido', 'matplotlib', 'fastapi', 'pydantic'):
        try:
            m = importlib.import_module(module)
            print(f'  ok   {module} {getattr(m, "__version__", "")}')
        except ImportError:
            print(f'  MISSING {module}: pip install -r requirements.txt (backend: app/backend/requirements-dev.txt)')
            ok = False
    node = shutil.which('node')
    print(f"  node {subprocess.run([node, '--version'], capture_output=True, text=True).stdout.strip() if node else 'MISSING (website only; needs 20.19+ or 22.12+)'}")
    manifest = json.loads(MANIFEST.read_text(encoding='utf-8'))['artifacts']
    print('\nArtifacts:')
    for e in manifest:
        p = Path(e['path'])
        if not p.exists():
            print(f"  MISSING  {e['path']}\n           obtain: {e['obtain']} | needed for: {', '.join(e['needed_for'])}")
            ok = False
        elif e['sha256'] and sha256(p) != e['sha256']:
            raw = p.read_bytes()
            if hashlib.sha256(raw.replace(bytes([13, 10]), bytes([10]))).hexdigest() == e['sha256']:
                print(f"  ok       {e['path']} (identical content; Windows line endings)")
            elif p.suffix == '.gz' and 'motion_study' in e['obtain']:
                # gzip stores a build timestamp in its header, so a rebuilt file never has the reviewed hash
                print(f"  REBUILT  {e['path']} (gzip timestamp makes the hash differ; check that `python -m src.motion_study "
                      "select` reports pitch N=4 4.6985 and interval N=4 4.3758 bits/event)")
            else:
                print(f"  DIFFERS  {e['path']} (hash differs from the reviewed version; results may not match)")
                ok = False
        else:
            print(f"  ok       {e['path']}")
    print('\nAll required artifacts present and identical.' if ok else '\nSome checks failed; see the lines above.')
    return ok


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    write() if args.write else sys.exit(0 if check() else 1)
