"""Level E: small multitask recurrent tuning model with a separate cents head (EXPERIMENTAL).

Input: sequences of note events, each = (pitch class rel. tonic 0-11, log-duration bin 0-7, maqam id,
cents target, reliable-target mask). The model reads the events *before* position t plus the written
pitch class of t, and predicts
    (a) the next pitch class            (cross-entropy, auxiliary)
    (b) the duration bin of t           (cross-entropy, auxiliary)
    (c) the cents offset of t           (Huber, masked to reliable half-flat targets)
Total loss = w_pitch * CE_pitch + w_dur * CE_dur + w_cents * Huber_cents / 100.

Taqasim use is gated: `assert_matched_manifest` refuses a note table unless it declares matched
original audio that passed gate G8 (configs/audio_microtonality/go_no_go_v1.json). The cross-corpus
evaluation on Cairo 1932 segments (`run_cairo`) is labelled as a different-corpus result.

Run:  python -m src.audio_microtonality.neural --config configs/audio_microtonality/neural_pilot.json
"""

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.audio_microtonality import sources as S

MAQAM_ID = {'Rast': 0, 'Bayati': 1}
DUR_EDGES = np.log([0.15, 0.22, 0.32, 0.45, 0.65, 0.95, 1.4])   # 8 bins over stable segments


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def assert_matched_manifest(manifest):
    """Refuse Taqasim training unless matched audio passed the pre-registered gates."""
    if manifest.get('corpus') == 'taqasim':
        if not manifest.get('gate_G8_passed') or manifest.get('audio_kind') != 'original_acoustic':
            raise PermissionError('Taqasim cents training needs matched original audio that passed gate G8.')
        S.assert_not_test(manifest.get('performance_ids', []))


def build_model(cfg):
    import torch
    from torch import nn

    class CentsGRU(nn.Module):
        def __init__(self, emb=cfg['emb'], hidden=cfg['hidden'], layers=cfg['layers'], dropout=cfg['dropout']):
            super().__init__()
            self.pc = nn.Embedding(13, emb)         # 12 = start token
            self.dur = nn.Embedding(9, emb // 2)    # 8 = start token
            self.maqam = nn.Embedding(2, 4)
            self.rnn = nn.GRU(emb + emb // 2 + 4, hidden, layers, batch_first=True,
                              dropout=dropout if layers > 1 else 0.0)
            self.cur = nn.Embedding(12, emb)        # written pitch class of the current note
            self.drop = nn.Dropout(dropout)
            self.head_pitch = nn.Linear(hidden, 12)
            self.head_dur = nn.Linear(hidden + emb, 8)
            self.head_cents = nn.Sequential(nn.Linear(hidden + emb + 4, hidden), nn.Tanh(), nn.Linear(hidden, 1))
            # Prior = training-set median cents per (maqam, written pitch class); the head learns a correction.
            # (Run 1 predicted absolute cents from 0 and underfit the ~-45 c scale; see the experiment report.)
            self.register_buffer('prior', torch.zeros(2, 12))

        def forward(self, prev_pc, prev_dur, maqam, cur_pc):
            m = self.maqam(maqam)[:, None, :].expand(-1, prev_pc.size(1), -1)
            h, _ = self.rnn(torch.cat([self.pc(prev_pc), self.dur(prev_dur), m], -1))
            h = self.drop(h)
            c = self.cur(cur_pc)
            prior = self.prior[maqam][:, None, :].expand(-1, cur_pc.size(1), -1).gather(2, cur_pc[..., None]).squeeze(-1)
            return (self.head_pitch(h), self.head_dur(torch.cat([h, c], -1)),
                    prior + self.head_cents(torch.cat([h, c, m], -1)).squeeze(-1))
    return CentsGRU()


def sequences_to_tensors(seqs, device):
    """Pad to the longest sequence. Inputs are shifted right with start tokens."""
    import torch
    L = max(len(s['pc']) for s in seqs)
    B = len(seqs)
    prev_pc = torch.full((B, L), 12, dtype=torch.long)
    prev_dur = torch.full((B, L), 8, dtype=torch.long)
    cur_pc = torch.zeros((B, L), dtype=torch.long)
    dur = torch.full((B, L), -100, dtype=torch.long)
    pc_t = torch.full((B, L), -100, dtype=torch.long)
    cents = torch.zeros((B, L))
    mask = torch.zeros((B, L), dtype=torch.bool)
    maqam = torch.tensor([s['maqam'] for s in seqs], dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s['pc'])
        pcs, ds = torch.tensor(s['pc']), torch.tensor(s['dur'])
        prev_pc[b, 1:n] = pcs[:-1]
        prev_dur[b, 1:n] = ds[:-1]
        cur_pc[b, :n] = pcs
        pc_t[b, :n] = pcs            # next-pitch target at step t is the pitch of t (inputs are shifted)
        dur[b, :n] = ds
        cents[b, :n] = torch.tensor(s['cents'], dtype=torch.float32)
        mask[b, :n] = torch.tensor(s['mask'])
    return [x.to(device) for x in (prev_pc, prev_dur, maqam, cur_pc, pc_t, dur, cents, mask)]


def losses(model, batch, w, huber_delta):
    import torch.nn.functional as F
    prev_pc, prev_dur, maqam, cur_pc, pc_t, dur, cents, mask = batch
    lp, ld, lc = model(prev_pc, prev_dur, maqam, cur_pc)
    ce_p = F.cross_entropy(lp.reshape(-1, 12), pc_t.reshape(-1), ignore_index=-100)
    ce_d = F.cross_entropy(ld.reshape(-1, 8), dur.reshape(-1), ignore_index=-100)
    if mask.any():
        hub = F.huber_loss(lc[mask], cents[mask], delta=huber_delta)
    else:
        hub = lc.sum() * 0.0
    return w['pitch'] * ce_p + w['dur'] * ce_d + w['cents'] * hub / 100.0, (ce_p, ce_d, hub)


def training_prior(seqs):
    """Median cents per (maqam id, pitch class) over masked targets of the TRAINING sequences only."""
    import torch
    acc = defaultdict(list)
    for s in seqs:
        for pc, c, m in zip(s['pc'], s['cents'], s['mask']):
            if m:
                acc[(s['maqam'], pc)].append(c)
    prior = torch.zeros(2, 12)
    for (mq, pc), v in acc.items():
        prior[mq, pc] = float(np.median(v))
    return prior


def chunk(seqs, length):
    out = []
    for s in seqs:
        for i in range(0, len(s['pc']), length):
            part = {k: (v[i:i + length] if isinstance(v, list) else v) for k, v in s.items()}
            if any(part['mask']):
                out.append(part)
    return out


def train(train_seqs, val_seqs, cfg, ckpt_dir=None, log=print):
    """Early stopping on validation cents MAE (reliable targets). Resumable from ckpt_dir/last.pt."""
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(cfg['seed'])
    model = build_model(cfg).to(device)
    model.prior.copy_(training_prior(train_seqs).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    tr = chunk(train_seqs, cfg['chunk'])
    vb = sequences_to_tensors(chunk(val_seqs, cfg['chunk']), device)
    start, best, best_state, bad = 0, math.inf, None, 0
    if ckpt_dir is not None:
        ckpt_dir = Path(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if (ckpt_dir / 'last.pt').exists():
            st = torch.load(ckpt_dir / 'last.pt', map_location=device, weights_only=False)
            model.load_state_dict(st['model'])
            opt.load_state_dict(st['opt'])
            start, best, bad, best_state = st['epoch'] + 1, st['best'], st['bad'], st['best_state']
            random.setstate(st['py_rng'])
            log(f'resumed at epoch {start}')
    rng = random.Random(cfg['seed'])
    for epoch in range(start, cfg['max_epochs']):
        model.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), cfg['batch']):
            loss, _ = losses(model, sequences_to_tensors(tr[i:i + cfg['batch']], device), cfg['loss_weights'],
                             cfg['huber_delta'])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        val_mae = evaluate_mae(model, vb)
        if val_mae < best - 1e-3:
            best, bad = val_mae, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ckpt_dir is not None:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'epoch': epoch, 'best': best,
                        'bad': bad, 'best_state': best_state, 'py_rng': random.getstate(), 'config': cfg},
                       ckpt_dir / 'last.pt')
            if bad == 0:
                torch.save({'model': best_state, 'config': cfg, 'epoch': epoch, 'val_cents_mae': best},
                           ckpt_dir / 'best.pt')
        if bad >= cfg['patience']:
            break
    model.load_state_dict(best_state)
    return model, best


def evaluate_mae(model, batch):
    import torch
    model.eval()
    with torch.no_grad():
        prev_pc, prev_dur, maqam, cur_pc, pc_t, dur, cents, mask = batch
        _, _, lc = model(prev_pc, prev_dur, maqam, cur_pc)
        return float((lc[mask] - cents[mask]).abs().mean())


def predict(model, seqs):
    """Cents prediction for every masked target, in sequence order."""
    import torch
    device = next(model.parameters()).device
    model.eval()
    out = []
    with torch.no_grad():
        for s in seqs:
            b = sequences_to_tensors([s], device)
            _, _, lc = model(b[0], b[1], b[2], b[3])
            out.append([float(x) for x, m in zip(lc[0].cpu().numpy(), s['mask']) if m])
    return out


# ------------------------------------------------------------------------------------------
# Cross-corpus evaluation on Cairo 1932 stable segments
# ------------------------------------------------------------------------------------------

def cairo_sequences():
    """One sequence per recording: every stable segment, cents target only on half-flat windows."""
    from src.audio_microtonality.degree_study import SEG_WINDOWS, segments
    seqs = []
    for r in [r for r in S.cairo_records() if r['tonic_hz']]:
        segs = segments(S.load_cairo_track(r), r['tonic_hz'])
        pcs, durs, cents, mask, keys = [], [], [], [], []
        for s in segs:
            pc_c = s['cents'] % 1200
            hit = None
            for (maqam, deg), (written, lo, hi) in SEG_WINDOWS.items():
                if maqam == r['maqam'] and lo <= pc_c <= hi:
                    hit = (deg, written)
            if hit:
                pc = int(round(hit[1] / 100)) % 12
                cents.append(float(pc_c - hit[1]))
                mask.append(True)
                keys.append(hit[0])
            else:
                pc = int(round(pc_c / 100)) % 12
                cents.append(0.0)
                mask.append(False)
                keys.append(None)
            pcs.append(pc)
            durs.append(int(np.searchsorted(DUR_EDGES, np.log(s['dur']))))
        seqs.append({'id': r['id'], 'group': r['group'], 'artist': r['artist'], 'maqam_name': r['maqam'],
                     'maqam': MAQAM_ID[r['maqam']], 'pc': pcs, 'dur': durs, 'cents': cents, 'mask': mask,
                     'degree': keys})
    return seqs


def run_cairo(cfg, out_dir):
    """Leave-one-artist-out; inner artist hold-out for early stopping and loss-weight choice."""
    import torch
    seqs = cairo_sequences()
    artists = sorted({s['artist'] for s in seqs})
    preds, timing, chosen = [], [], {}
    for k, held in enumerate(artists):
        test = [s for s in seqs if s['artist'] == held]
        pool = [s for s in seqs if s['artist'] != held]
        if not any(any(s['mask']) for s in test):
            continue
        inner_artists = sorted({s['artist'] for s in pool})
        rng = random.Random(cfg['seed'] + k)
        val_artist = rng.choice(inner_artists)
        tr = [s for s in pool if s['artist'] != val_artist]
        va = [s for s in pool if s['artist'] == val_artist]
        if not any(any(s['mask']) for s in va):   # need validation targets
            va_candidates = [a for a in inner_artists if any(any(s['mask']) for s in pool if s['artist'] == a)]
            val_artist = rng.choice(va_candidates)
            tr = [s for s in pool if s['artist'] != val_artist]
            va = [s for s in pool if s['artist'] == val_artist]
        best = None
        for wc in cfg['cents_weight_grid']:
            c = {**cfg, 'loss_weights': {**cfg['loss_weights'], 'cents': wc}}
            t0 = time.time()
            model, val = train(tr, va, c, ckpt_dir=Path(out_dir) / 'folds' / f'{k:02d}_w{wc}')
            timing.append(time.time() - t0)
            if best is None or val < best[1]:
                best = (model, val, wc)
        chosen[held] = best[2]
        t1 = time.time()
        p = predict(best[0], test)
        infer_s = time.time() - t1
        for s, ps in zip(test, p):
            targets = [(c, d) for c, m, d in zip(s['cents'], s['mask'], s['degree']) if m]
            for (c, d), y in zip(targets, ps):
                preds.append({'id': s['id'], 'group': s['group'], 'artist': s['artist'], 'maqam': s['maqam_name'],
                              'degree': d, 'offset_cents': c, 'E': y})
        print(f'fold {k} {held[:25]}: w_cents={best[2]} val_mae={best[1]:.1f} n_test={sum(len(x) for x in p)} '
              f'infer {infer_s * 1000:.0f} ms', flush=True)
    return preds, {'train_seconds_total': float(sum(timing)), 'fits': len(timing), 'chosen_cents_weight': chosen,
                   'device': 'cuda' if torch.cuda.is_available() else 'cpu'}


def main(argv=None):
    ap = argparse.ArgumentParser(description='Level E cents head (cross-corpus Cairo evaluation)')
    ap.add_argument('--config', default=str(S.ROOT / 'configs' / 'audio_microtonality' / 'neural_pilot.json'))
    args = ap.parse_args(argv)
    cfg = json.loads(Path(args.config).read_text(encoding='utf-8'))
    out_dir = S.OUT / 'neural' / cfg['name']
    out_dir.mkdir(parents=True, exist_ok=True)
    preds, cost = run_cairo(cfg, out_dir)
    (out_dir / 'predictions.json').write_text(json.dumps(preds, ensure_ascii=False), encoding='utf-8')
    (out_dir / 'cost.json').write_text(json.dumps(cost, indent=1, ensure_ascii=False), encoding='utf-8')
    e = np.array([p['offset_cents'] - p['E'] for p in preds])
    print(json.dumps({'n': len(preds), 'mae': float(np.abs(e).mean()), 'median_ae': float(np.median(np.abs(e))),
                      'rmse': float(np.sqrt((e ** 2).mean())), **cost}, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
