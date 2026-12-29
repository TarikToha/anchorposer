"""
This script trains AnchorPoser in three stages:

1. denoiser: the Physics-Grounded Denoiser on the training sessions. It also measures the range uncertainty of each
   tag, which the Tag Tracker uses.
2. pretrain: the Room-Anchored Poser on AMASS motions with simulated tag readings.
3. finetune: the Room-Anchored Poser on the denoised readings of the training sessions.

Without an argument it runs all three. The results are checkpoints/denoiser.pt and checkpoints/poser.pt. Every stage
saves its progress under checkpoints/training and continues from there when it is started again. Each step seeds its
own random numbers, so a stopped run ends with the same weights as an uninterrupted one, up to GPU rounding.
"""

import argparse
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from anchor_param import *
from utility.body import ForwardKinematics, rot_z, rotate_6d
from utility.loss import body_losses, pose_losses, total
from utility.metric import validation_error_mm
from models.denoiser import (Denoiser, check_range_sigma, denoise, load_denoiser, losses, make_batch, range_sigma,
                             session_inputs, whole_session)
from models.poser import Poser, features, predict
from models.tracker import add_track
from prepare_amass import SIGMA_FILE, load_clips
from utility.sensor import Session, load_rooms, session_names
from utility.tag_simulator import SensorNoise

TRAINING_DIR = CHECKPOINT_DIR / 'training'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def save_checkpoint(path, checkpoint):
    """Save under a temporary name first, so an interrupted run keeps the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def resume(folder, model, optimizer, scheduler):
    """Load last.pt if there is one. Return the number of finished steps and the best validation result."""
    path = folder / 'last.pt'
    if not path.exists():
        return 0, float('inf')

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])
    print(f"continuing {folder} after step {checkpoint['step']}", flush=True)
    return checkpoint['step'], checkpoint['best']


def save_progress(folder, model, optimizer, scheduler, step, value, best):
    """Save last.pt, and best.pt if the validation result improved. Return the best result so far."""
    if value < best:
        best = value
        save_checkpoint(folder / 'best.pt', {'model': model.state_dict(), 'step': step, 'validation': value})

    save_checkpoint(folder / 'last.pt', {
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'step': step, 'best': best
    })
    return best


def update(model, optimizer, scheduler, loss):
    """Take one optimizer step with clipped gradients."""
    if not torch.isfinite(loss):
        raise RuntimeError(f'the loss is {loss.item()}')

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()


def load_sessions(split):
    """Load the sessions of a split. Training and validation need a reference pose."""
    rooms = load_rooms()
    sessions = [Session(name, rooms) for name in session_names(split)]
    if not sessions or not all(s.has_reference for s in sessions):
        raise SystemExit(f'split {split!r} needs at least one session, and a reference pose for each')

    return sessions


# ---------------------------------------------------------------- Physics-Grounded Denoiser
def denoiser_batch(inputs, streams):
    """Draw random windows of single tags. The first ticks of a window only warm up the network."""
    c, length = DENOISER, DENOISER['window'] + DENOISER['warmup']
    picked = [streams[i] for i in torch.randint(len(streams), (c['batch'],))]
    samples, tags = [inputs[i] for i, _ in picked], [k for _, k in picked]
    start = [int(torch.randint(max(len(s['t_s']) - length, 0) + 1, (1,))) for s in samples]

    batch = make_batch(samples, tags, start, length, device, augment=True)
    counted = batch['inside'].clone()
    for i, first in enumerate(start):
        if first > 0:
            counted[i, :c['warmup']] = False

    return batch, counted


@torch.no_grad()
def validate_denoiser(model, inputs):
    """Return the mean loss over whole sessions."""
    model.eval()
    values = []
    for s in inputs:
        if len(s['t_s']) > 60:
            batch = whole_session(s, device)
            values.append(float(losses(model(batch), batch)))

    model.train()
    return float(np.mean(values))


def train_denoiser():
    """Train the denoiser and measure the range uncertainties on the training sessions."""
    c, folder = DENOISER, TRAINING_DIR / 'denoiser'
    inputs = [session_inputs(s) for s in load_sessions('train')]
    val_inputs = [session_inputs(s) for s in load_sessions('val')]
    streams = [(i, k) for i, s in enumerate(inputs) for k in range(N_TAGS) if len(s['t_s']) > 60]

    torch.manual_seed(c['seed'])
    model = Denoiser(c['hidden']).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, c['epochs'] * c['steps'])
    step, best = resume(folder, model, optimizer, scheduler)

    while step < c['epochs'] * c['steps']:
        torch.manual_seed(c['seed'] * 10 ** 9 + step + 1)
        batch, counted = denoiser_batch(inputs, streams)
        loss = losses(model(batch), batch, counted)
        update(model, optimizer, scheduler, loss)
        step += 1

        if step % c['steps'] == 0:
            value = validate_denoiser(model, val_inputs)
            best = save_progress(folder, model, optimizer, scheduler, step, value, best)
            print(f'denoiser step {step}: loss {loss.item():.3f}, validation {value:.3f}, best {best:.3f}', flush=True)

    checkpoint = torch.load(folder / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    sigma = range_sigma([denoise(model, s, device) for s in inputs], inputs)
    save_checkpoint(CHECKPOINT_DIR / 'denoiser.pt', {
        'model': model.state_dict(), 'hidden': c['hidden'], 'range_sigma_m': sigma.tolist()
    })


# ---------------------------------------------------------------- Room-Anchored Poser
def turn_window(obs, anchors, x0, yaw):
    """Turn everything about the vertical axis through the middle of the anchors."""
    turn = rot_z(yaw)
    centre = np.array([anchors[:, 0].mean(), anchors[:, 1].mean(), 0.0], np.float32)

    obs, x0 = dict(obs), x0.copy()
    obs['R'], obs['dp'] = turn @ obs['R'], obs['dp'] @ turn.T
    obs['pos'] = np.where(obs['pos_ok'][..., None], (obs['pos'] - centre) @ turn.T + centre, 0.0)
    x0[:, 0:6] = rotate_6d(turn, x0[:, 0:6])
    x0[:, ROOT] = (x0[:, ROOT] - centre) @ turn.T + centre
    return obs, (anchors - centre) @ turn.T + centre, x0


def drop_tags(obs, rng):
    """Remove the IMU or the ranges of a tag for a whole window, each with a small chance."""
    for k in range(N_TAGS):
        for keys in (('R_valid', 'dp_valid'), ('range_valid', 'pos_ok')):
            if rng.random() < POSER['tag_drop']:
                for key in keys:
                    obs[key] = obs[key].copy()
                    obs[key][:, k] = False


class PoserWindows(Dataset):
    """Random training windows of the poser, from tracked sessions or from AMASS clips with new noise each time."""

    def __init__(self, recordings, tracked=None):
        self.recordings, self.tracked = recordings, tracked
        if tracked is None:
            with open(SIGMA_FILE) as f:
                sigma = json.load(f)
            self.noise, self.sigma = SensorNoise(sigma), check_range_sigma(sigma['range_sigma_m'])

    def __len__(self):
        return len(self.recordings)

    def __getitem__(self, item):
        """item = (step, row of the batch, recording); the first two seed the random numbers."""
        step, row, i = item
        rng = np.random.default_rng([POSER['seed'], step, row])
        recording, length = self.recordings[i], POSER['window']
        start = int(rng.integers(0, max(1, len(recording) - length + 1)))
        stop = min(start + length, len(recording))

        if self.tracked is None:
            readings, warmup = self.noise.window(recording, start, stop, rng)
            obs = {k: v[warmup:] for k, v in add_track(readings, recording.room, self.sigma).items()}
        else:
            obs = {k: v[start:stop] for k, v in self.tracked[i].items()}

        anchors = recording.room.anchors.astype(np.float32)
        obs, anchors, x0 = turn_window(obs, anchors, recording.x0[start:stop], rng.uniform(-np.pi, np.pi))
        drop_tags(obs, rng)
        x, R_base, pos_base, _ = features(obs, anchors, recording.betas_in, recording.gender)

        pad = lambda v: torch.tensor(np.pad(v, ((0, length - len(v)),) + ((0, 0),) * (v.ndim - 1)))
        return {
            'x': pad(x), 'R_base': pad(R_base), 'pos_base': pad(pos_base), 'x0': pad(x0),
            'weight': pad(recording.weight[start:stop]), 'inside': pad(np.ones(len(x), bool)),
            'betas': torch.tensor(recording.betas), 'betas_in': torch.tensor(recording.betas_in),
            'gender': torch.tensor(recording.gender)
        }


class StepSampler:
    """Yields the batch of every step from `first` on: each epoch visits the recordings in a new order."""

    def __init__(self, n, first):
        self.n, self.first = n, first
        self.per_epoch = n // POSER['batch']
        if self.per_epoch == 0:
            raise SystemExit(f"{n} recordings cannot fill a batch of {POSER['batch']}")

    def __len__(self):
        return POSER['steps'] - self.first

    def __iter__(self):
        for step in range(self.first, POSER['steps']):
            epoch, position = divmod(step, self.per_epoch)
            order = np.random.default_rng([POSER['seed'], epoch]).permutation(self.n)
            rows = order[position * POSER['batch']:(position + 1) * POSER['batch']]
            yield [(step, row, int(i)) for row, i in enumerate(rows)]


def track_sessions(sessions):
    """Denoise and track whole sessions, which gives the poser's input on real data."""
    denoiser, sigma = load_denoiser(device)
    return [add_track(denoise(denoiser, session_inputs(s), device), s.room, sigma) for s in sessions]


@torch.no_grad()
def validate_poser(model, fk, sessions, tracked):
    """Return the mean joint error (mm) in the room over all valid ticks of the sessions."""
    model.eval()
    errors = []
    for s, obs in zip(sessions, tracked):
        pose = predict(model, obs, s.room.anchors, s.betas_in, s.gender, device)
        reference = torch.tensor(s.x0, device=device)
        errors.append(validation_error_mm(fk, pose, reference, s.valid, s.betas_in, s.betas, s.gender))

    model.train()
    return float(np.average(errors, weights=[s.valid.sum() for s in sessions]))


def train_poser(stage):
    """Train the poser: 'pretrain' starts from random weights, 'finetune' from the pretrained ones."""
    c, folder = POSER, TRAINING_DIR / stage
    val = load_sessions('val')
    val_tracked = track_sessions(val)

    if stage == 'pretrain':
        windows = PoserWindows(load_clips())
    else:
        sessions = load_sessions('train')
        windows = PoserWindows(sessions, track_sessions(sessions))

    torch.manual_seed(c['seed'])
    model, fk = Poser(c['hidden'], c['layers']).to(device), ForwardKinematics(device)
    if stage == 'finetune':
        pretrained = torch.load(TRAINING_DIR / 'pretrain/last.pt', map_location=device, weights_only=True)
        model.load_state_dict(pretrained['model'])

    optimizer = torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=c['weight_decay'], betas=(0.9, 0.95))
    warmup = lambda s: min(1.0, (s + 1) / c['warmup_steps'])
    cosine = lambda s: 0.5 * (1 + math.cos(math.pi * min(1.0, s / c['steps'])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: warmup(s) * cosine(s))
    step, best = resume(folder, model, optimizer, scheduler)

    loader = DataLoader(windows, batch_sampler=StepSampler(len(windows), step), num_workers=c['workers'])
    start_time = time.time()
    for batch in loader:
        torch.manual_seed(c['seed'] * 10 ** 9 + step + 1)
        batch = {k: v.to(device) for k, v in batch.items()}
        pose, _ = model(batch['x'], batch['R_base'], batch['pos_base'])
        weight = batch['weight'] * batch['inside']
        terms = pose_losses(pose, batch['x0'], weight)
        terms.update(body_losses(fk, pose, batch['x0'], weight, batch['inside'], batch['betas_in'], batch['betas'],
                                 batch['gender'], c['body_ticks']))
        loss = total(terms)
        update(model, optimizer, scheduler, loss)
        step += 1

        if step % 100 == 0:
            print(f'{stage} step {step}: loss {loss.item():.4f}, {time.time() - start_time:.0f} s', flush=True)

        if step % c['eval_every'] == 0 or step == c['steps']:
            value = validate_poser(model, fk, val, val_tracked)
            best = save_progress(folder, model, optimizer, scheduler, step, value, best)
            print(f'{stage} step {step}: validation {value:.1f} mm, best {best:.1f} mm', flush=True)

    if stage == 'finetune':
        checkpoint = torch.load(folder / 'best.pt', map_location=device, weights_only=True)
        save_checkpoint(CHECKPOINT_DIR / 'poser.pt', {
            'model': checkpoint['model'], 'hidden': c['hidden'], 'layers': c['layers']
        })


def main():
    parser = argparse.ArgumentParser(description='Train AnchorPoser.')
    parser.add_argument('stage', nargs='?', default='all', choices=['all', 'denoiser', 'pretrain', 'finetune'])
    stage = parser.parse_args().stage

    if stage in ('all', 'denoiser'):
        train_denoiser()
    if stage in ('all', 'pretrain'):
        train_poser('pretrain')
    if stage in ('all', 'finetune'):
        train_poser('finetune')


if __name__ == '__main__':
    main()
