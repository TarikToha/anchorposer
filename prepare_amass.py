"""
This script turns AMASS into training clips for the Room-Anchored Poser:

1. Resamples every SMPL+H sequence to 30 Hz and cuts it into 12 s clips.
2. Places each clip in a random room with a random heading, with the feet on the floor.
3. Labels foot contacts, where an ankle or toe is low and slow.
4. Computes the ideal readings of the six tags: orientation, acceleration, distances to the anchors, and
   which paths to an anchor the body blocks.
5. Measures the errors of the simulated readings, which the tracker and the poser use as uncertainties.

No noise is stored: utility/tag_simulator.py adds it anew to every training window. AMASS sequences without a male or
female body are skipped.
"""

import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

from anchor_param import *
from utility.body import (ForwardKinematics, betas_from_height, global_rotations, mat_from_6d, mat_to_6d, rot6d_to_mat,
                          rot_z, rotate_6d, site_positions, standing_height, tag_sites)
from models.denoiser import integrate_displacement
from utility.sensor import load_rooms
from utility.tag_simulator import SensorNoise

AMASS_DIR = DATASET_DIR / 'amass/smplh'
CLIP_DIR = DATASET_DIR / 'amass/clips'
SIGMA_FILE = DATASET_DIR / 'amass/simulated_sigma.json'

ROOM_MARGIN_M = 0.5  # the pelvis stays this far from the walls
CONTACT_HEIGHT_M = [0.13, 0.13, 0.08, 0.08]  # ankles and toes, in the order of FEET
CONTACT_SPEED_M_S = 0.30

# The body as capsules (joint a, joint b, radius in m), and the ones a tag is worn on, which do not block it.
CAPSULES = [(0, 3, 0.13), (3, 6, 0.13), (6, 9, 0.13), (9, 12, 0.11), (12, 15, 0.10), (1, 2, 0.12), (13, 16, 0.06),
            (14, 17, 0.06), (16, 18, 0.05), (17, 19, 0.05), (18, 20, 0.04), (19, 21, 0.04), (1, 4, 0.08), (2, 5, 0.08),
            (4, 7, 0.06), (5, 8, 0.06)]
WORN_ON = {
    'head': [(12, 15)], 'right_wrist': [(19, 21)], 'left_wrist': [(18, 20)],
    'belly': [(0, 3), (3, 6)], 'right_knee': [(5, 8), (2, 5)], 'left_knee': [(4, 7), (1, 4)]
}
STANDOFF_M = 0.04


class Clip:
    """One AMASS clip with its ideal tag readings."""

    def __init__(self, path, rooms):
        with np.load(path) as z:
            self.x0, self.betas = z['x0'], z['betas']
            self.gender_name, self.room = str(z['gender']), rooms[str(z['room'])]
            self.sensor_6d, self.sensor_acc = z['sensor_6d'], z['sensor_acc']
            self.distance, self.clear = z['distance'], z['clear']

        self.gender = GENDERS.index(self.gender_name)
        self.betas_in = betas_from_height(standing_height(self.betas, self.gender_name), self.gender_name)
        self.weight = np.ones(len(self.x0), np.float32)

    def __len__(self):
        return len(self.x0)


def load_clips():
    """Load the clips used for pretraining, without the held-out subsets."""
    rooms = load_rooms()
    paths = [p for p in sorted(CLIP_DIR.glob('*.npz')) if p.stem.rsplit('_', 2)[0] not in AMASS_HELD_OUT]
    if not paths:
        raise SystemExit(f'no clips in {CLIP_DIR}: run python prepare_amass.py first')

    return [Clip(p, rooms) for p in paths]


def read_sequence(path):
    """Read one SMPL+H file. Return the pose rows at 30 Hz, with the contacts empty, the shape and the gender."""
    z = np.load(path)
    gender = z['gender'].item() if z['gender'].ndim == 0 else z['gender']
    gender = (gender.decode() if isinstance(gender, bytes) else str(gender)).lower().strip()
    poses, trans = z['poses'], z['trans']
    n = len(poses)
    if gender not in GENDERS or n < 2:
        return None

    t_source = np.arange(n) / float(z['mocap_framerate'])
    t = np.arange(int(np.floor(t_source[-1] * HZ + 1e-6)) + 1) / HZ
    rotvec = poses[:, :66].astype(np.float64).reshape(n, 22, 3)

    R = np.tile(np.eye(3), (len(t), 24, 1, 1))
    for j in range(22):
        R[:, j] = Slerp(t_source, Rotation.from_rotvec(rotvec[:, j]))(np.minimum(t, t_source[-1])).as_matrix()

    x0 = np.zeros((len(t), POSE_DIM), np.float32)
    x0[:, ROT6D] = mat_to_6d(R).reshape(len(t), 144)
    x0[:, ROOT] = np.stack([np.interp(t, t_source, trans[:, c]) for c in range(3)], 1)
    return x0, z['betas'][:10].astype(np.float32), gender


def place_in_room(x0, room, rng, tries=50):
    """Turn and shift a clip at random so that its path fits into the room. Return None if it never does."""
    for _ in range(tries):
        turn = rot_z(rng.uniform(-np.pi, np.pi))
        x = x0.copy()
        x[:, 0:6] = rotate_6d(turn, x[:, 0:6])
        x[:, ROOT] = x[:, ROOT] @ turn.T

        path = x[:, ROOT][:, :2]
        free = (room.floor_max - room.floor_min) - 2 * ROOM_MARGIN_M - (path.max(0) - path.min(0))
        if (free >= 0).all():
            x[:, ROOT][:, :2] += room.floor_min + ROOM_MARGIN_M + rng.uniform(0, 1, 2) * free - path.min(0)
            return x

    return None


def label_contacts(joints):
    """Return the foot contacts (T, 4), 1 where the joint is low and slow."""
    speed = np.linalg.norm(np.gradient(joints, 1 / HZ, axis=0), axis=-1)[:, FEET]
    return ((joints[:, FEET, 2] < np.array(CONTACT_HEIGHT_M)) & (speed < CONTACT_SPEED_M_S)).astype(np.float32)


def site_acceleration(position, k=2):
    """Return the second difference over +-k ticks (m/s^2). The ends repeat the nearest value."""
    acc = np.zeros_like(position)
    acc[k:-k] = (position[:-2 * k] + position[2 * k:] - 2 * position[k:-k]) * HZ ** 2 / k ** 2
    acc[:k], acc[-k:] = acc[k], acc[-k - 1]
    return acc


def segment_distance(p0, p1, q0, q1):
    """Smallest distance between the segments p0-p1 and q0-q1 (Ericson, Real-Time Collision Detection, 2005)."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    b, c = (d1 * d2).sum(-1), (d1 * r).sum(-1)
    safe = lambda x: x.clamp(min=1e-12)

    cross = a * e - b * b
    s = torch.where(cross > 1e-12, ((b * f - c * e) / safe(cross)).clamp(0, 1), torch.zeros_like(a))
    t = (b * s + f) / safe(e)
    s = torch.where(t < 0, (-c / safe(a)).clamp(0, 1), s)
    s = torch.where(t > 1, ((b - c) / safe(a)).clamp(0, 1), s)
    t = t.clamp(0, 1)
    return torch.linalg.norm((p0 + d1 * s[..., None]) - (q0 + d2 * t[..., None]), dim=-1)


def clear_paths(sites, joints, anchors):
    """Return (T, 6, 4): True where no body part lies between a tag and an anchor."""
    start, end = sites[:, :, None, None], anchors[None, None, :, None]
    direction = end - start
    start = start + direction / torch.linalg.norm(direction, dim=-1, keepdim=True).clamp(min=1e-9) * STANDOFF_M
    a, b, radius = [c[0] for c in CAPSULES], [c[1] for c in CAPSULES], [c[2] for c in CAPSULES]

    distance = segment_distance(start, end, joints[:, None, None, a], joints[:, None, None, b])
    own = torch.tensor([[(i, j) in WORN_ON[tag] for i, j, _ in CAPSULES] for tag in TAGS], device=distance.device)
    radius = torch.tensor(radius, dtype=distance.dtype, device=distance.device)
    return ((distance > radius) | own[None, :, None]).all(-1)


def ideal_readings(x0, joints, betas, gender, room, device):
    """Return what perfect tags would read during a clip."""
    R = global_rotations(rot6d_to_mat(torch.tensor(x0[:, ROT6D], device=device).view(-1, 24, 6))[:, :22], PARENTS)
    frac, offset = tag_sites(standing_height(betas, gender), gender)
    sites = site_positions(joints.cpu().numpy().astype(np.float64), R.cpu().numpy().astype(np.float64), frac, offset)
    clear = clear_paths(torch.tensor(sites, device=device), joints.double(), torch.tensor(room.anchors, device=device))
    return {
        'sensor_6d': mat_to_6d(R[:, SEGMENT_JOINT].cpu().numpy()),
        'sensor_acc': site_acceleration(sites).astype(np.float32),
        'distance': np.linalg.norm(sites[:, :, None] - room.anchors[None, None], axis=-1).astype(np.float32),
        'clear': clear.cpu().numpy()
    }


def make_clips(path, name, rooms, fk, rng, device):
    """Cut one AMASS sequence into clips and save them. Return the number of clips."""
    sequence = read_sequence(path)
    if sequence is None:
        return 0

    x0_all, betas, gender = sequence
    tensor = lambda v: torch.tensor(v, device=device)

    count, length = 0, int(AMASS_CLIP_S * HZ)
    for k in range(0, len(x0_all), length):
        x0 = x0_all[k:k + length].copy()
        if len(x0) < 2 * HZ:
            continue

        vertices, _ = fk.body(tensor(x0[:, ROT6D]), tensor(x0[:, ROOT]), betas, GENDERS.index(gender))
        x0[:, ROOT][:, 2] -= np.percentile(vertices[..., 2].min(1).values.cpu().numpy(), 2)

        room = rooms[sorted(rooms)[rng.integers(len(rooms))]]
        x0 = place_in_room(x0, room, rng)
        if x0 is None:
            continue

        joints = fk.joints(tensor(x0[:, ROT6D]), tensor(x0[:, ROOT]), betas, GENDERS.index(gender))
        x0[:, CONTACT] = label_contacts(joints.cpu().numpy())
        readings = ideal_readings(x0, joints, betas, gender, room, device)
        np.savez_compressed(CLIP_DIR / f'{name}_{k // length:04d}.npz', x0=x0, betas=betas, gender=gender,
                            room=room.name, **readings)
        count += 1

    return count


def measure_sigma(clips, n_imu_clips=200):
    """Return the RMS errors of the simulated readings: orientation and displacement per axis, ranges per tag."""
    noise, rng = SensorNoise(), np.random.default_rng(0)
    square = {key: np.zeros((N_TAGS, 3)) for key in ('orientation', 'displacement')}
    count = {key: np.zeros((N_TAGS, 1)) for key in square}
    for clip in clips[::max(1, len(clips) // n_imu_clips)][:n_imu_clips]:
        simulated, _ = noise.window(clip, 0, len(clip), rng)
        acc = torch.tensor(clip.sensor_acc.astype(np.float64)).transpose(0, 1)
        ideal = integrate_displacement(acc, torch.ones(acc.shape[:2], dtype=torch.bool))[0].transpose(0, 1).numpy()
        turn = simulated['R'].astype(np.float64) @ np.swapaxes(mat_from_6d(clip.sensor_6d.astype(np.float64)), -1, -2)
        turn = Rotation.from_matrix(turn.reshape(-1, 3, 3)).as_rotvec().reshape(-1, N_TAGS, 3)
        for key, error, ok in (('orientation', turn, simulated['R_valid']),
                               ('displacement', simulated['dp'] - ideal, simulated['dp_valid'])):
            square[key] += (error ** 2 * ok[..., None]).sum(0)
            count[key] += ok.sum(0)[:, None]

    range_square, range_count = np.zeros(N_TAGS), np.zeros(N_TAGS)
    for i, clip in enumerate(clips):
        ranges, _, fresh = noise.uwb(clip.distance.astype(np.float64), clip.clear, np.random.default_rng([0, i]))
        range_square += ((ranges - clip.distance.astype(np.float64)) ** 2 * fresh).sum((0, 2))
        range_count += fresh.sum((0, 2))

    return {
        'orientation_sigma_rad': np.sqrt(square['orientation'] / count['orientation']).tolist(),
        'displacement_sigma_m': np.sqrt(square['displacement'] / count['displacement']).tolist(),
        'range_sigma_m': np.sqrt(range_square / range_count).tolist()
    }


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    fk, rooms, rng = ForwardKinematics(device), load_rooms(), np.random.default_rng(0)
    CLIP_DIR.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for subset in sorted(p for p in AMASS_DIR.iterdir() if p.is_dir()):
            paths = sorted(subset.glob('*/*_poses.npz'))
            count = sum(make_clips(p, f'{subset.name}_{i:05d}', rooms, fk, rng, device) for i, p in enumerate(paths))
            print(f'{subset.name}: {len(paths)} sequences, {count} clips', flush=True)

    with open(SIGMA_FILE, 'w') as f:
        json.dump(measure_sigma(load_clips()), f, indent=1)


if __name__ == '__main__':
    main()
