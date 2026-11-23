"""Private model-transfer ZIPs for a teammate: trained checkpoints plus the metadata needed to load them.

    python -m src.team_transfer models  --output dist/MAQAM_AI_models_for_Aya.zip
    python -m src.team_transfer code    --output dist/MAQAM_AI_code_snapshot.zip

`models` packs an explicit allow-list (paths keep their project-relative folders, so the ZIP is
unpacked at the repository root). `code` packs the files Git would track (tracked + untracked but
not ignored), which is the working tree including changes that are not committed yet.

Both refuse raw datasets, processed training data, private listening answer keys and share
manifests, secrets, audio and resume-only training state, and write SHA-256 hashes for every file
into TRANSFER_MANIFEST_<kind>.json. Nothing is read from or written to the frozen test set.
"""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]

V3_RUNS = ['v3_main', 'v3_no_tempo', 'v3_no_stretch', 'v3_main_s43', 'v3_modulation_s42', 'v3_modulation_s43',
           'v3_stretch_moderate_s42', 'v3_stretch_moderate_s43']
V3_RUN_FILES = ['best.pt', 'last.pt', 'report.json', 'history.json', 'config.json',
                'evaluation/comparison.json', 'evaluation/COMPARISON.md', 'evaluation/generation_records.jsonl']

MODEL_FILES = [
    # Website models (app/backend/inference_config.json) and the metadata the backend verifies.
    'models/lstm_v1/best.pt', 'models/lstm_v1/report.json', 'models/lstm_v1/history.json',
    'models/lstm_v1/validation_metrics.json', 'models/lstm_v1/diagnostics_summary.json',
    'models/lstm_v1/verified_input_hashes.json', 'models/lstm_v1/loss_curves.png',
    # LSTM v1 validation outputs that later studies and tests read.
    'models/lstm_v1/validation_generations.json', 'models/lstm_v1/validation_predictions.jsonl',
    'models/lstm_v1/diagnostics_per_task.json', 'models/lstm_v1/greedy_diagnostics.json',
    'models/lstm_v1/input_snapshot.json',
    # Full resumable training state (optimizer/RNG), where it exists locally.
    'models/lstm_v1/training_state.pt', 'models/lstm_v1/recovery_start.pt', 'models/lstm_v1/recovery_history.json',
    'models/lstm_v2/lstm_v2_long/training_state.pt',
    # Paused capacity ablation (2 epochs done); resumes with `python -m src.lstm_v2_training lstm_v2_h256`.
    'models/lstm_v2/lstm_v2_h256/best.pt', 'models/lstm_v2/lstm_v2_h256/history.json',
    'models/lstm_v2/lstm_v2_h256/training_state.pt',
    'models/lstm_v2/lstm_v2_long/best.pt', 'models/lstm_v2/lstm_v2_long/report.json',
    'models/lstm_v2/lstm_v2_long/history.json', 'models/lstm_v2/lstm_v2_long/paired_comparison_vs_v1.json',
    'models/ngram_v1/rast_order4.json.gz', 'models/ngram_v1/bayati_order4.json.gz', 'models/ngram_v1/metadata.json',
    'models/playback_duration_v1/decoder_profile.json', 'models/playback_duration_v1/report.json',
    # Frozen vocabularies the checkpoints are fingerprinted against (token lists, not training data).
    'data/processed/taqasim_v1/vocabulary.json',
    'data/processed/taqasim_v3/v3_vocabulary.json', 'data/processed/taqasim_v3/v3_manifest.json',
    # Validation-only results that the v3 evaluation/comparison scripts read.
    'models/rhythm_study_v1/records.jsonl', 'models/rhythm_study_v1/summary.json', 'models/rhythm_study_v1/REPORT.md',
    'models/v3/baselines/records.jsonl',
    'models/v3/diagnostics/bayati_diagnostics.json', 'models/v3/diagnostics/BAYATI_DIAGNOSTICS.md',
    'models/v3/comparison/compare.json', 'models/v3/comparison/COMPARE.md',
    'models/v3/ablation_comparison/ablation.json', 'models/v3/ablation_comparison/ABLATION.md',
    'models/v3/comparison_round2/compare.json', 'models/v3/comparison_round2/COMPARE.md',
] + [f'models/v3/{run}/{name}' for run in V3_RUNS for name in V3_RUN_FILES]

REQUIRED = {'models/lstm_v1/best.pt', 'models/lstm_v1/report.json', 'models/ngram_v1/metadata.json',
            'models/playback_duration_v1/decoder_profile.json', 'data/processed/taqasim_v1/vocabulary.json',
            'data/processed/taqasim_v3/v3_vocabulary.json'} | {f'models/v3/{run}/best.pt' for run in V3_RUNS}

FORBIDDEN = re.compile(r'(^|/)(data/raw|\.env|\.venv|node_modules|\.git)(/|$)|PRIVATE|answer_key|share_manifest'
                       r'|listening_package|listening_round2|listening_eval|ratings|\.wav$|\.zip$|\.rar$|\.pem$|\.key$|secret|credential|token\.json', re.I)
# Processed training data may only contribute the vocabulary/manifest files listed above.
PROCESSED_ALLOWED = {'data/processed/taqasim_v1/vocabulary.json', 'data/processed/taqasim_v3/v3_vocabulary.json',
                     'data/processed/taqasim_v3/v3_manifest.json'}
SECRET_TEXT = re.compile(rb'(sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}'
                         rb'|-----BEGIN [A-Z ]*PRIVATE KEY-----|hf_[A-Za-z0-9]{30,})')


CODE_FORBIDDEN = re.compile(r'(^|/)(data|models|dist|\.venv|venv|node_modules|\.git)/|(^|/)\.env|PRIVATE|answer_key'
                            r'|\.pem$|\.key$|\.wav$|\.pt$|\.zip$|\.rar$', re.I)


def check_code(path):
    if CODE_FORBIDDEN.search(path):
        raise ValueError(f'refusing to pack {path} in the code snapshot')


def check(path):
    if FORBIDDEN.search(path):
        raise ValueError(f'refusing to pack {path}: private, raw, secret or resume-only file')
    if path.startswith('data/') and path not in PROCESSED_ALLOWED and not path.startswith('data/README'):
        raise ValueError(f'refusing to pack {path}: dataset files are not shared, only frozen vocabularies')


def code_files():
    out = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout.splitlines()
    files = sorted(p for p in out if (ROOT / p).is_file())
    return [p for p in files if not (p.endswith('.zip') or p.endswith('.rar'))]


def build(kind, output):
    output = Path(output)
    if output.exists():
        raise ValueError(f'{output} exists; refusing to overwrite (choose a new name or delete it yourself)')
    if kind == 'models':
        files = [p for p in MODEL_FILES if (ROOT / p).is_file()]
        missing = sorted(REQUIRED - set(files))
        if missing:
            raise ValueError(f'required files missing: {missing}')
        skipped = sorted(set(MODEL_FILES) - set(files))
    else:
        files, skipped = code_files(), []
    hashes = {}
    for path in files:
        (check if kind == 'models' else check_code)(path)
        data = (ROOT / path).read_bytes()
        if not path.endswith(('.pt', '.png', '.gz')) and SECRET_TEXT.search(data):
            raise ValueError(f'refusing to pack {path}: looks like it contains a secret')
        hashes[path] = hashlib.sha256(data).hexdigest()
    manifest = {'kind': kind, 'created': dt.datetime.now().isoformat(timespec='seconds'),
                'unpack_at': 'the repository root (the folder that contains src/ and app/)',
                'test_set_used': False, 'files': hashes, 'not_present_locally': skipped,
                'excluded': 'raw datasets, processed training data, private listening answer keys and share '
                            'manifests, secrets, audio',
                'resume_state_note': 'LSTM v1/v2 resume state is included. v3 last.pt files were never downloaded '
                                     'from Colab; they stay in MyDrive/MAQAM_AI_v3/runs/<run>/last.pt.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix('.partial')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in files:
            z.write(ROOT / path, path)
        z.writestr(f'TRANSFER_MANIFEST_{kind}.json', json.dumps(manifest, indent=1))
    with zipfile.ZipFile(tmp) as z:  # verify what was written
        names = set(z.namelist()) - {f'TRANSFER_MANIFEST_{kind}.json'}
        assert names == set(hashes), 'ZIP contents differ from the manifest'
        for path in names:
            assert hashlib.sha256(z.read(path)).hexdigest() == hashes[path], path
    tmp.rename(output)
    return manifest


def verify(archive, root=ROOT):
    """Check an unpacked or packed transfer against its manifest (for the receiver)."""
    with zipfile.ZipFile(archive) as z:
        manifest = json.loads(z.read(next(n for n in z.namelist() if n.startswith('TRANSFER_MANIFEST'))))
        bad = [p for p, h in manifest['files'].items() if hashlib.sha256(z.read(p)).hexdigest() != h]
    clash = [p for p, h in manifest['files'].items()
             if (Path(root) / p).is_file() and hashlib.sha256((Path(root) / p).read_bytes()).hexdigest() != h]
    return manifest, bad, clash


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('kind', choices=['models', 'code', 'verify'])
    parser.add_argument('--output', help='ZIP to write (models/code) or to check (verify)')
    args = parser.parse_args()
    if args.kind == 'verify':
        manifest, bad, clash = verify(args.output)
        print(f"{len(manifest['files'])} files; corrupt: {bad or 'none'}; "
              f"would replace different local files: {clash or 'none'}")
    else:
        manifest = build(args.kind, args.output)
        size = Path(args.output).stat().st_size / 1e6
        print(f"{args.output}: {len(manifest['files'])} files, {size:.1f} MB")
        if manifest['not_present_locally']:
            print('not present locally (skipped):', ', '.join(manifest['not_present_locally']))
