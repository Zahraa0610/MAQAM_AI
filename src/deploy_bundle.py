"""Pack the PRIVATE runtime artifacts the hosted studio needs into one ZIP (never commit or publish it).

The Taqasim dataset has no explicit licence, so checkpoints and processed data stay out of the public GitHub
repository. For the hosted demo they are uploaded to a PRIVATE repository and fetched at container start
(deploy/start.sh) with a read-only token. Validation and test performances are removed: the server only needs
the training pitch-class statistics, so held-out data never leaves the team's machines.

    python -m src.deploy_bundle            ->  dist/maqam_deploy_artifacts.zip (+ .sha256)
"""

import hashlib
import io
import json
from pathlib import Path
import zipfile

OUT = Path('dist/maqam_deploy_artifacts.zip')
FILES = [
    'data/processed/taqasim_v1/vocabulary.json',
    'data/processed/taqasim_v3/v3_vocabulary.json',
    'models/lstm_v1/best.pt', 'models/lstm_v1/report.json',
    'models/lstm_v2/lstm_v2_long/best.pt', 'models/lstm_v2/lstm_v2_long/report.json',
    'models/v3/v3_main/best.pt', 'models/v3/v3_main/report.json',
    'models/v3/v3_stretch_moderate_s42/best.pt', 'models/v3/v3_stretch_moderate_s42/report.json',
    'models/ngram_v1/rast_order4.json.gz', 'models/ngram_v1/bayati_order4.json.gz', 'models/ngram_v1/metadata.json',
    'models/playback_duration_v1/decoder_profile.json',
    'models/motion_ngram_v1/selection/models/metadata.json',
    'models/motion_ngram_v1/selection/models/pitch_space.json.gz',
    'models/motion_ngram_v1/selection/models/pitch_rast_order4.json.gz',
    'models/motion_ngram_v1/selection/models/pitch_bayati_order4.json.gz',
    'models/motion_ngram_v1/selection/models/interval_space.json.gz',
    'models/motion_ngram_v1/selection/models/interval_rast_order4.json.gz',
    'models/motion_ngram_v1/selection/models/interval_bayati_order4.json.gz',
    'models/pitchbend_v1/expression_profile.json',
]


def build():
    missing = [f for f in FILES if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(f'Missing artifacts: {missing}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    perf = Path('data/processed/taqasim_v1/performances.jsonl').read_text(encoding='utf-8').splitlines()
    train = [line for line in perf if json.loads(line)['split'] == 'train']
    manifest = json.loads(Path('data/processed/taqasim_v1/artifact_manifest.json').read_text(encoding='utf-8'))
    manifest['performances.jsonl'] = hashlib.sha256(('\n'.join(train) + '\n').encode()).hexdigest()
    manifest['deploy_note'] = 'performances.jsonl trimmed to the 139 training performances for the hosted demo'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            z.write(f, f)
        z.writestr('data/processed/taqasim_v1/performances.jsonl', '\n'.join(train) + '\n')
        z.writestr('data/processed/taqasim_v1/artifact_manifest.json', json.dumps(manifest, indent=2) + '\n')
    data = buffer.getvalue()
    OUT.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    OUT.with_suffix('.zip.sha256').write_text(digest + '\n')
    print(f'{OUT} {len(data) / 1e6:.1f} MB, {len(FILES) + 2} files, sha256 {digest}')
    return digest


if __name__ == '__main__':
    build()
