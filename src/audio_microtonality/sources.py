"""Provenance, safe loading and the test-split guard for the audio-microtonality experiment.

Every external source is pinned (commit or SHA-256) and lives under data/raw/external/ (git-ignored).
Nothing is redistributed. Licences as verified on 2026-12-02 are recorded in SOURCES below and in
docs/AUDIO_MICROTONALITY_FEASIBILITY.md.
"""

import csv
import hashlib
import io
import json
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EXTERNAL = ROOT / 'data' / 'raw' / 'external'
OUT = ROOT / 'models' / 'audio_microtonality'
SPLIT_FREEZE = ROOT / 'configs' / 'taqasim_v1' / 'split_freeze.json'

MAQAMNET_COMMIT = 'a6554e4f4cfa0ed741fffddfb6b7ccdc291ba5e8'
MAQAMNET_DIR = EXTERNAL / f'maqamnet_{MAQAMNET_COMMIT}'
MOCAP_ZIP = EXTERNAL / 'taqasim_mocap' / 'stimuli mp3 midi and nmat.zip'
MOCAP_ZIP_SHA256 = '9fcf5330160c4f1c1acb19a74c66c876fa164e7b3fbf196ddd7611445b1ba26f'

SOURCES = {
    'taqasim_mocap_stimuli': {
        'url': 'https://github.com/FadiGhawanmeh/TaqasimMocap (stimuli mp3 midi and nmat.zip)',
        'sha256': MOCAP_ZIP_SHA256,
        'licence': 'none stated (repository has no LICENSE); treat as all rights reserved, research inspection only',
        'contents': 'FullStimulus.mp3 (520 s) + FullStimulusMIDI.mid (392 s) + pilotStimulus.mp3 (321 s); '
                    'a perception stimulus for thesis Chapter 4, not part of the Taqasim MIDI dataset'},
    'maqamnet_oud_histograms': {
        'url': f'https://github.com/Music-Intelligence-Lab/maqamnet/tree/{MAQAMNET_COMMIT}/data/arabic_oud',
        'licence': 'repository MIT (code); derived histograms of commercial recordings, audio not distributed; '
                   'used for analysis only, not redistributed',
        'contents': '24 Rast + 17 Bayati solo oud taqasim: octave-wrapped pitch-class histograms, 5 cents/bin, '
                    'reference 110 Hz; no tonic annotation, no time-resolved contour'},
    'maqamnet_cairo1932_pitch': {
        'url': f'https://github.com/Music-Intelligence-Lab/maqamnet/tree/{MAQAMNET_COMMIT}/data/cairo_congress',
        'licence': 'repository MIT; derived from ORD-CC32 (Bozkurt et al.); used for analysis only, not redistributed',
        'contents': '22 Rast + 30 Bayati tracks (1932 Cairo Congress), frame-level f0, annotated tonic for 41'},
}


# ------------------------------------------------------------------------------------------
# Guard: the frozen Taqasim test performances are sealed for this experiment.
# ------------------------------------------------------------------------------------------

def sealed_test_ids():
    freeze = json.loads(SPLIT_FREEZE.read_text(encoding='utf-8'))
    return {row['performance_id'] for row in freeze['test']} | {row['sha256'] for row in freeze['test']}


def assert_not_test(identifiers):
    """Raise if any performance id or file SHA-256 belongs to the frozen test split."""
    sealed = sealed_test_ids()
    hits = sorted(set(identifiers) & sealed)
    if hits:
        raise PermissionError(f'Frozen Taqasim test performances are sealed for this experiment: {hits[:3]}')


def taqasim_split_of(performance_id):
    freeze = json.loads(SPLIT_FREEZE.read_text(encoding='utf-8'))
    for split in ('test', 'validation'):
        if performance_id in {r['performance_id'] for r in freeze[split]}:
            return split
    return 'train_or_excluded'


# ------------------------------------------------------------------------------------------
# Safe loading
# ------------------------------------------------------------------------------------------

class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that can only rebuild numpy arrays (external pickles can otherwise run code)."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy', 'ndarray'), ('numpy', 'dtype')}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f'blocked global {module}.{name}')
        import numpy
        if name == '_reconstruct':
            try:
                from numpy._core.multiarray import _reconstruct
            except ImportError:  # numpy < 2
                from numpy.core.multiarray import _reconstruct
            return _reconstruct
        return getattr(numpy, name)


def safe_load_numpy_pickle(path):
    return _NumpyOnlyUnpickler(io.BytesIO(Path(path).read_bytes())).load()


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _nfc(s):
    return unicodedata.normalize('NFC', s)


# ------------------------------------------------------------------------------------------
# MaqamNet subsets
# ------------------------------------------------------------------------------------------

def oud_records(maqams=('rast', 'bayat')):
    """Rows for the solo-oud histograms; adds artist and a performance group id."""
    with open(MAQAMNET_DIR / 'arabic_oud' / 'metadata.csv', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        if r['maqam'] not in maqams:
            continue
        maqam, artist = r['filename'].split('--')[:2]
        path = MAQAMNET_DIR / 'arabic_oud' / 'histograms' / f"{r['filename']}.npz"
        out.append({'id': r['filename'], 'maqam': {'bayat': 'Bayati', 'rast': 'Rast'}[r['maqam']],
                    'artist': artist.replace('_', ' '), 'duration_min': float(r['duration_min']),
                    'path': path, 'source': 'oud_commercial'})
    return out


def load_oud_hist(record):
    z = np.load(record['path'], allow_pickle=False)
    return z['pc_hist_240'].astype(float)  # 240 bins x 5 cents, bin 0 = 110 Hz (A)


_SUITE = re.compile(r'\bsuite\b', re.I)


def cairo_records(maqams=('rast', 'bayati')):
    """Cairo 1932 tracks; consecutive 'Suite' tracks are merged into the previous track's group."""
    with open(MAQAMNET_DIR / 'cairo_congress' / 'allfiles_metadata.csv', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    out, group = [], None
    for r in rows:
        title = r['path'].split('/', 1)[-1]
        if not _SUITE.search(title):
            group = _nfc(r['path'])
        if r['mode'] not in maqams:
            continue
        path = MAQAMNET_DIR / 'cairo_congress' / (_nfc(r['path']) + '.pickle')
        tonic = float(r['tonic_Hz']) if r['tonic_Hz'].strip() else None
        out.append({'id': _nfc(r['path']), 'maqam': {'rast': 'Rast', 'bayati': 'Bayati'}[r['mode']],
                    'artist': r['artist'], 'region': r['region'], 'vocal_only': r['vocal-only'] == 'True',
                    'tonic_hz': tonic, 'group': group, 'path': path, 'source': 'cairo1932'})
    return out


CAIRO_FRAME_RATE = 22050 / 256   # MaqamNet: pYIN-style frames, hop 256 at 22.05 kHz (86.13 Hz)


def load_cairo_track(record):
    """Frame-level f0 in Hz, NaN where unvoiced (MaqamNet stores {'pitch_makam' | 'pitch_pyin': array})."""
    data = safe_load_numpy_pickle(record['path'])
    arr = None
    for key in ('pitch_makam', 'pitch_pyin'):
        if isinstance(data, dict) and data.get(key) is not None:
            arr = np.asarray(data[key], dtype=float)
            break
    if arr is None:
        raise ValueError(f"no pitch array in {record['path']}")
    if arr.ndim == 2:
        arr = arr[:, 1] if arr.shape[1] >= 2 else arr[:, 0]
    return np.where(arr > 0, arr, np.nan)
