"""
This script estimates poses from recorded tag readings, from the raw files to the scores:

1. Physics-Grounded Denoiser
2. Tag Tracker
3. Room-Anchored Poser, with the One Euro output filter

More concretely, for each session it:

1. Reads the IMU and UWB streams of the six tags.
2. Corrects orientation, displacement and ranges and predicts their uncertainties.
3. Tracks each tag in the room.
4. Predicts the full-body pose and the root position with the body shape given by height and gender.
5. Saves the pose to results/<session>.npz, or to results/<split> with --split.
6. Compares it with the reference pose if the session has one, and writes scores.json next to it.
7. Records the time of each stage.

render.py turns the saved poses into avatar videos.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from anchor_param import *
from utility.body import ForwardKinematics
from utility.metric import placement_scores, pose_scores, summarize
from models.denoiser import denoise, load_denoiser, session_inputs
from models.poser import filter_poses, load_poser, predict
from models.tracker import add_track
from utility.sensor import Session, load_rooms, session_names

STAGES = ['read', 'denoiser', 'tracker', 'poser', 'save', 'score']
seconds = dict.fromkeys(STAGES, 0.0)


def timed(stage, function, *args):
    """Call a function and add its time to a stage."""
    start = time.perf_counter()
    result = function(*args)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    seconds[stage] += time.perf_counter() - start
    return result


def read_session(name, rooms):
    """Read one session and put its tag readings on the 30 Hz grid."""
    session = Session(name, rooms)
    return session, session_inputs(session)


def run_poser(poser, tracked, session, device):
    """Predict the pose rows (N, 151) of one session and smooth them."""
    pose = predict(poser, tracked, session.room.anchors, session.betas_in, session.gender, device).cpu()
    return filter_poses(pose, **ONE_EURO)


def save_pose(path, pose, t_s, session):
    """Save a pose sequence as SMPL parameters."""
    np.savez_compressed(path, t_s=t_s, rotations_6d=pose[:, BODY6D].numpy().reshape(-1, 22, 6),
                        root_m=pose[:, ROOT].numpy(), contacts=pose[:, CONTACT].numpy(), betas=session.betas_in,
                        gender=session.gender_name)


def score_session(session, pose, fk, device):
    """Compare one pose sequence with its reference."""
    reference = torch.tensor(session.x0)
    scores = {'session': session.name, 'ticks': int(session.valid.sum())}
    scores.update(pose_scores(pose, reference, session.valid, session.betas_in, session.betas, session.gender))
    scores.update(placement_scores(fk, pose.to(device), reference.to(device), session.valid, session.betas_in,
                                   session.gender))
    return scores


def print_scores(mean):
    """Print the mean scores as the paper reports them."""
    print(f"\nMean over {mean['sessions']} sessions")
    for key, value in mean.items():
        if key != 'sessions':
            print(f'{key}: {value:.2f}')


def print_times(ticks):
    """Print the time of each stage, in total and per tick."""
    print(f'\n{"stage":<10}{"total (s)":>10}{"per tick (ms)":>15}')
    for stage, value in [*seconds.items(), ('all', sum(seconds.values()))]:
        print(f'{stage:<10}{value:>10.1f}{1000 * value / max(ticks, 1):>15.2f}')


def main():
    parser = argparse.ArgumentParser(description='Run AnchorPoser on the recorded sessions.')
    parser.add_argument('--split', help='only the sessions of this split in splits.json (default: all sessions)')
    split = parser.parse_args().split

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    denoiser, range_sigma = load_denoiser(device)
    poser = load_poser(device)
    fk = ForwardKinematics(device)
    rooms = load_rooms()

    result_dir = Path('results') / (split or '')
    result_dir.mkdir(parents=True, exist_ok=True)

    scores, ticks = [], 0
    for name in session_names(split):
        session, inputs = timed('read', read_session, name, rooms)
        measured = timed('denoiser', denoise, denoiser, inputs, device)
        tracked = timed('tracker', add_track, measured, session.room, range_sigma)
        pose = timed('poser', run_poser, poser, tracked, session, device)
        timed('save', save_pose, result_dir / f'{name}.npz', pose, measured['t_s'], session)

        if session.has_reference and session.valid.any():
            scores.append(timed('score', score_session, session, pose, fk, device))

        ticks += len(pose)
        print(f'{name}: {len(pose)} ticks', flush=True)

    if scores:
        mean = summarize(scores)
        with open(result_dir / 'scores.json', 'w') as f:
            json.dump({'mean': mean, 'sessions': scores}, f, indent=1)
        print_scores(mean)
    print_times(ticks)


if __name__ == '__main__':
    main()
