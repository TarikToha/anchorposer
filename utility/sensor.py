"""
Reading the recordings and turning ranges into positions.

1. Load rooms, splits and sessions from the dataset folder.
2. Read the IMU and UWB streams of each tag.
3. Locate a tag from its ranges to the anchors by least squares (multilateration).
"""

import json
import math
from dataclasses import dataclass

import numpy as np
import torch

from anchor_param import *
from utility.body import betas_from_height, rot_z

ROOM_TO_SMPL = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])  # z-up room -> SMPL's y-up axes

# Both files: seconds on one shared clock, nan = missing value. IMU: sensor-to-world quaternion, acceleration with
# gravity (m/s^2), gyroscope (deg/s), magnetometer (uT), calibration status of the BNO055 (0 to 3). UWB: ranges (m).
IMU_COLUMNS = [
    't_s', 'quat_x', 'quat_y', 'quat_z', 'quat_w', 'acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z', 'mag_x',
    'mag_y', 'mag_z', 'cal_sys', 'cal_gyro', 'cal_acc', 'cal_mag'
]

UWB_COLUMNS = ['t_s', 'range_0', 'range_1', 'range_2', 'range_3']


def load_rooms():
    """Load the floor, ceiling and anchor positions of every room. z points up, the floor is at z = 0, and the anchors
    are in the order of the range columns."""
    out = {}
    for name, r in json.load(open(DATASET_DIR / 'rooms.json')).items():
        anchors = np.array(r['anchors_m'], float)
        if anchors.shape != (N_ANCHORS, 3):
            raise ValueError(f"room {name}: anchors_m must hold {N_ANCHORS} positions")
        out[name] = Room(name, np.array(r['floor_min_m'], float), np.array(r['floor_max_m'], float),
                         float(r['height_m']), anchors)
    return out


def session_names(split=None):
    """Return the names of all sessions, or of those in one split of splits.json."""
    if split is None:
        return sorted(p.name for p in (DATASET_DIR / 'sessions').glob('*') if p.is_dir())

    path = DATASET_DIR / 'splits.json'
    if not path.exists():
        raise SystemExit(f'The split {split!r} needs {path} of the full dataset')
    with open(path) as f:
        return sorted(json.load(f).get(split, []))


def quat_matrix(q):
    """Convert one quaternion (x, y, z, w) to a matrix."""
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _read_csv(path, columns):
    """Read a table of numbers and check its header. A missing file gives an empty table."""
    if not path.exists():
        return np.zeros((0, len(columns)))

    with open(path) as f:
        if f.readline().strip().split(',') != columns:
            raise ValueError(f'{path}: the columns must be {columns}')
        return np.loadtxt(f, delimiter=',', ndmin=2).reshape(-1, len(columns))


def read_tag(folder, tag):
    """Read the two files of a tag into arrays. Rows whose time does not increase are dropped."""
    imu, uwb = _read_csv(folder / f"{tag}_imu.csv", IMU_COLUMNS), _read_csv(folder / f"{tag}_uwb.csv", UWB_COLUMNS)
    if len(imu):
        imu = imu[np.isfinite(imu[:, 0]) & np.r_[True, np.diff(imu[:, 0]) > 0]]
    uwb = uwb[np.argsort(uwb[:, 0], kind='stable')]
    return dict(t=imu[:, 0],
                quat=imu[:, 1:5],
                acc=imu[:, 5:8],
                gyro=np.radians(imu[:, 8:11]),
                gyro_raw=imu[:, 8:11],
                mag=imu[:, 11:14],
                cal=imu[:, 14:18],
                uwb_t=uwb[:, 0],
                ranges=uwb[:, 1:5])


def tick_grid(session, tags):
    """Return the 30 Hz ticks of a session.

    They come from the reference if there is one, otherwise they run from the first to the last IMU row.
    """
    if session.has_reference:
        return session.t_s
    first, last = max(t['t'][0] for t in tags if len(t['t'])), min(t['t'][-1] for t in tags if len(t['t']))
    return first + np.arange(int((last - first) / TICK_S) + 1) * TICK_S


def stale_rows(v, limit=100, eps=1e-6):
    """Mark the rows where a sensor has stopped working and only repeats its last values.

    It counts repeated values over all axes and starts again at any change, like PX4's DataValidator, whose default
    limit is 100.
    """
    stale, last, count = np.zeros(len(v), bool), [None] * v.shape[1], 0
    for i, row in enumerate(v.tolist()):
        for a, x in enumerate(row):
            if math.isfinite(x):
                if last[a] is not None:
                    count = count + 1 if abs(last[a] - x) < eps else 0
                last[a] = x
        stale[i] = count > limit
    return stale


def bounded_positions(R, A, ceiling, iters=10):
    """Locate a tag from each row of ranges R (M, 4) to the anchors A (4, 3), with NaN for no answer.

    Levenberg-Marquardt keeps the height between floor and ceiling. It starts from the room centre and from the
    closed-form solutions of the squared ranges, and the lowest cost wins. Returns the positions (M, 3), NaN with fewer
    than 3 ranges.
    """
    P = np.full((len(R), 3), np.nan)
    ok = np.isfinite(R)
    for pattern in {tuple(m) for m in ok[ok.sum(1) >= 3]}:  # rows with the same answering anchors together
        rows, sel = np.where((ok == pattern).all(1))[0], np.array(pattern)
        Ao, ro = A[sel], R[np.ix_(rows, np.where(sel)[0])]
        M = 2 * (Ao[1:] - Ao[0])
        b = ro[:, :1]**2 - ro[:, 1:]**2 + (Ao[1:]**2).sum(1) - (Ao[0]**2).sum()
        linear = b @ np.linalg.pinv(M).T
        centre = np.tile(np.r_[A[:, :2].mean(0), 1.0], (len(rows), 1))
        if len(Ao) >= 4:
            starts = [centre, linear]
        else:  # 3 anchors: one root on each side of their plane
            n = np.cross(Ao[1] - Ao[0], Ao[2] - Ao[0])
            n /= np.linalg.norm(n)
            d = linear - Ao[0]
            bq = 2 * d @ n
            disc = np.maximum(bq**2 - 4 * ((d * d).sum(1) - ro[:, 0]**2), 0)
            starts = [centre] + [linear + ((-bq + s * np.sqrt(disc)) / 2)[:, None] * n for s in (1, -1)]
        best_p = best_c = None
        for p in starts:
            p, c = _refine(p, Ao, ro, ceiling, iters)
            if best_p is None:
                best_p, best_c = p, c
            else:
                take = c < best_c - 1e-12
                best_p, best_c = np.where(take[:, None], p, best_p), np.minimum(c, best_c)
        P[rows] = best_p
    return P


def _refine(p, Ao, ro, ceiling, iters):
    """Run Levenberg-Marquardt from one starting point. Return positions and costs."""
    p = np.clip(p, [-1e9, -1e9, 1e-3], [1e9, 1e9, ceiling - 1e-3])
    lam = np.full(len(p), 1e-3)
    for _ in range(iters):
        diff = p[:, None] - Ao[None]
        dist = np.linalg.norm(diff, axis=-1)
        f = dist - ro
        J = diff / np.maximum(dist, 1e-9)[..., None]
        H, g = J.transpose(0, 2, 1) @ J, (J * f[..., None]).sum(1)
        step = np.linalg.solve(H + lam[:, None, None] * np.eye(3), -g[..., None])[..., 0]
        at_bound = ((p[:, 2] <= 1e-9) & (step[:, 2] < 0)) | ((p[:, 2] >= ceiling - 1e-9) & (step[:, 2] > 0))
        if at_bound.any():  # on the floor or ceiling: move in x and y only
            H2 = H[at_bound][:, :2, :2] + lam[at_bound, None, None] * np.eye(2)
            step[at_bound, :2] = np.linalg.solve(H2, -g[at_bound, :2, None])[..., 0]
            step[at_bound, 2] = 0.0
        q = np.clip(p + step, [-np.inf, -np.inf, 0.0], [np.inf, np.inf, ceiling])
        fq = np.linalg.norm(q[:, None] - Ao[None], axis=-1) - ro
        better = (fq**2).sum(1) < (f**2).sum(1)
        p, lam = np.where(better[:, None], q, p), np.where(better, lam / 3, lam * 10)
    return p, ((np.linalg.norm(p[:, None] - Ao[None], axis=-1) - ro)**2).sum(1)


def quick_positions(r, mask, anchors, iters=8):
    """Estimate rough positions for the denoiser's input from ranges r and mask (N, 4).

    Damped Gauss-Newton from the anchors' centre, without bounds. Returns the position (N, 3), the RMS residual (N,)
    and ok (N,), true where at least 3 anchors answered.
    """
    x = anchors.mean(0).expand(len(r), 3).clone()
    w = mask.to(r.dtype)
    ok = mask.sum(1) >= 3
    eye = torch.eye(3, dtype=r.dtype, device=r.device)
    r = torch.nan_to_num(r)
    for _ in range(iters):
        diff = x[:, None, :] - anchors[None]
        dist = torch.linalg.norm(diff, dim=-1).clamp(min=1e-6)
        J = diff / dist[..., None]
        H = torch.einsum('nai,naj->nij', J * w[..., None], J) + 1e-3 * eye
        g = torch.einsum('nai,na->ni', J, (dist - r) * w)
        x = torch.where(ok[:, None], x + torch.linalg.solve(H, -g[..., None])[..., 0], x)
    dist = torch.linalg.norm(x[:, None, :] - anchors[None], dim=-1)
    rms = torch.sqrt(((dist - r)**2 * w).sum(1) / w.sum(1).clamp(min=1))
    return x, rms, ok


@dataclass
class Room:
    """Floor rectangle, ceiling height and anchors of a room, in metres."""

    name: str
    floor_min: np.ndarray  # (2,) m
    floor_max: np.ndarray  # (2,) m
    height: float  # m
    anchors: np.ndarray  # (4, 3) m


class Session:
    """One recorded session: the person, the room and, if there is one, the reference pose.

    session.json needs room, gender, height_m and imu_yaw_to_room_deg; the other fields are optional. facing_deg is the
    direction the person faces in the T-pose, from the room's x axis. In reference.npz, root_m is the position of the
    pelvis and confidence goes from 0 to 1.
    """

    def __init__(self, name, rooms):
        self.name, self.path = name, DATASET_DIR / 'sessions' / name
        info = json.load(open(self.path / 'session.json'))
        self.room = rooms[info['room']]
        self.gender_name, self.height_m = info['gender'], float(info['height_m'])
        self.gender = GENDERS.index(self.gender_name)
        self.betas_in = betas_from_height(self.height_m, self.gender_name)
        self.yaw_rad = np.radians(float(info['imu_yaw_to_room_deg']))
        self.tag_bias = np.array([info.get('range_bias_m', {}).get('tags', {}).get(t, 0.0) for t in TAGS])
        self.anchor_bias = np.array(info.get('range_bias_m', {}).get('anchors', [0.0] * N_ANCHORS), float)
        self.no_uwb = set(info.get('tags_without_uwb', []))
        self.mount, self.mount_ok = self._mounting(info.get('t_pose'))
        ref = self.path / 'reference.npz'
        self.has_reference = ref.exists()
        if self.has_reference:
            z = np.load(ref)
            self.t_s, T = z['t_s'].astype(np.float64), len(z['t_s'])
            hands = np.tile(IDENTITY_6D, (T, 2))
            self.x0 = np.concatenate([z['rotations_6d'].reshape(T, 132), hands, z['root_m'], z['contacts']],
                                     1).astype(np.float32)
            self.valid = z['valid'].astype(bool)
            self.weight = self.valid.astype(np.float32) * z['confidence'].astype(np.float32)
            self.betas = z['betas'].astype(np.float32)

    def _mounting(self, t_pose):
        """Return the sensor-to-segment rotation of every tag from a T-pose.

        S = R_tag^-1 W^-1 B, where W turns the IMU frame into the room and B is the rotation of the body.
        """
        mount, ok = np.tile(np.eye(3), (N_TAGS, 1, 1)), np.zeros(N_TAGS, bool)
        if t_pose:
            W = rot_z(np.radians(t_pose.get('imu_yaw_to_room_deg', np.degrees(self.yaw_rad))))
            B = rot_z(np.radians(t_pose['facing_deg'] + 90.0)) @ ROOM_TO_SMPL.T
            for k, t in enumerate(TAGS):
                q = t_pose['orientation_xyzw'].get(t)
                if q is not None:
                    mount[k], ok[k] = quat_matrix(q).T @ W.T @ B, True
        return mount, ok

    def __len__(self):
        return len(self.t_s)

    def read_tags(self):
        """Read the streams of the six tags and correct the ranges. Faulty ranges become nan."""
        tags = [read_tag(self.path / 'tags', t) for t in TAGS]
        for name, tag, bias in zip(TAGS, tags, self.tag_bias):
            r = np.where(tag['ranges'] < RANGE_MAX_M, tag['ranges'], np.nan)
            tag['ranges'] = r - bias - self.anchor_bias
            if name in self.no_uwb:
                tag['uwb_t'], tag['ranges'] = tag['uwb_t'][:0], tag['ranges'][:0]
        return tags
