"""
Simulated tag readings for pretraining on motion capture. Every training window gets new noise.

  accelerometer   gravity and the tag's acceleration in the sensor frame, white noise
  gyroscope       rotation rate, white noise and a constant bias per window (+-3 deg/s, the BNO055's datasheet)
  magnetometer    a field measured in the room and a slowly changing disturbance, held between its samples
  orientation     Madgwick's filter (internal report, 2010) on these three signals
  displacement    the denoiser's integration on that orientation, so a tilt error leaks gravity as it does on real tags
  ranges          sampled every 50-70 ms: a bias per link, slowly changing noise, an excess where the body blocks the
                  path, lost reports, rounding to 1 cm
  IMU loss        a two-state process
The settings come from sensor_noise.json (see SensorNoise).
"""

import json

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from anchor_param import *
from utility.body import mat_from_6d, rot_z
from models.denoiser import integrate_displacement

WARMUP_TICKS = 60  # the filters already run this long when a window starts
GYRO_BIAS = np.radians(3.0)
REPORT_S, REPORT_SPREAD_S = 0.060, 0.010


def unit(v):
    """Scale vectors to length one."""
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-9)


def slow_noise(rng, shape, sigma, tau):
    """First-order autoregressive noise along axis 0 with standard deviation sigma and correlation time tau (steps)."""
    phi = np.exp(-1.0 / np.maximum(tau, 1.0))
    x = np.empty(shape)
    x[0] = rng.standard_normal(shape[1:])
    for t in range(1, shape[0]):
        x[t] = phi * x[t - 1] + np.sqrt(1 - phi**2) * rng.standard_normal(shape[1:])
    return x * sigma


def two_state(rng, N, p_off, p_on):
    """On / off over N steps with the given chances to switch; starts in the long-run balance."""
    x, u = np.empty((N, len(p_off)), bool), rng.random((N, len(p_off)))
    x[0] = u[0] < p_on / (p_on + p_off).clip(min=1e-9)
    for t in range(1, N):
        x[t] = np.where(x[t - 1], u[t] >= p_off, u[t] < p_on)
    return x


def _quat_to_mat(q):
    """Convert quaternions, scalar first, to matrices."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(*q.shape[:-1], 3, 3)


def _quat_times_vector(q, v):
    """Quaternion product q * (0, v), scalar first."""
    w, u = q[..., :1], q[..., 1:]
    return np.concatenate([-(u * v).sum(-1, keepdims=True), w * v + np.cross(u, v)], -1)


def filter_gradient(q, acc, mag):
    """Return the gradient step of Madgwick's filter.

    It is the gradient of 0.5 |f|^2, where f compares the directions of gravity and of the magnetic field, turned into
    the sensor frame by the quaternions q (K, 4), scalar first, with the unit readings acc and mag (K, 3). The field
    reference has no part across the horizontal field direction, as in Madgwick's report.
    """
    h = (_quat_to_mat(q) @ mag[..., None])[..., 0]
    field = np.stack([np.hypot(h[..., 0], h[..., 1]), np.zeros(len(h)), h[..., 2]], -1)
    out = np.zeros_like(q)
    for ref, seen in ((np.broadcast_to([0.0, 0.0, 1.0], acc.shape), acc), (field, mag)):
        # R(q)^T ref written with 1 - 2(..) on the diagonal: ref + 2 (u (u.ref) - ref |u|^2) - 2 w (u x ref)
        w, u = q[..., :1], q[..., 1:]
        dot, uu = (u * ref).sum(-1, keepdims=True), (u * u).sum(-1, keepdims=True)
        f = ref + 2 * (u * dot - ref * uu) - 2 * w * np.cross(u, ref) - seen
        out[..., :1] += -2 * (f * np.cross(u, ref)).sum(-1, keepdims=True)
        out[..., 1:] += (
            2 * (f * dot + ref * (f * u).sum(-1, keepdims=True))
            - 4 * u * (f * ref).sum(-1, keepdims=True)
            - 2 * w * np.cross(ref, f)
        )
    return out


def orientation_filter(acc, gyro, mag, gain):
    """Fuse acc, gyro and mag (N, K, 3) into sensor-to-room rotations (N, K, 3, 3), x along the horizontal field."""
    z = unit(acc[0])
    y = unit(np.cross(z, mag[0]))
    q = np.roll(Rotation.from_matrix(np.stack([np.cross(y, z), y, z], -2)).as_quat(), 1, -1)
    out = np.empty(acc.shape[:2] + (4,))
    out[0] = q
    for t in range(1, len(acc)):
        q = unit(
            q
            + TICK_S
            * (0.5 * _quat_times_vector(q, gyro[t]) - gain * unit(filter_gradient(q, unit(acc[t]), unit(mag[t]))))
        )
        out[t] = q
    return _quat_to_mat(out)


class SensorNoise:
    """Adds the noise of real tags to ideal readings.

    The settings come from sensor_noise.json. `sigma` holds the measured errors of the simulated readings, which
    prepare_amass.py writes to simulated_sigma.json. Some settings need an explanation:

    magnetometer_gaps       how often a new sample came after 0, 1, 2, ... ticks
    magnetic_field_uT       measured field vectors of each room, in its axes
    imu_loss_start, _end    chance per tick that the IMU stops or starts answering
    range_blocked_excess_m  mean extra range when the body blocks the path
    """

    def __init__(self, sigma=None):
        with open(DATASET_DIR / 'sensor_noise.json') as f:
            self.settings = json.load(f)

        axes = lambda key: self.per_tag(key)[None, :, None]
        self.acc_noise, self.gyro_noise = axes('accelerometer_noise_m_s2'), axes('gyroscope_noise_rad_s')
        self.field_noise, self.field_ticks = axes('field_disturbance_uT'), axes('field_disturbance_ticks')

        gaps = self.per_tag('magnetometer_gaps')
        self.gap_chance = gaps / gaps.sum(1, keepdims=True)

        sigma = sigma or {}
        self.R_sigma = np.array(sigma.get('orientation_sigma_rad', np.zeros((N_TAGS, 3))), np.float32)
        self.dp_sigma = np.array(sigma.get('displacement_sigma_m', np.zeros((N_TAGS, 3))), np.float32)

    def per_tag(self, key):
        """Return a setting for each tag; the file gives one value for all tags or one per tag name."""
        value = self.settings[key]
        return np.array([value[tag] if isinstance(value, dict) else value for tag in TAGS], float)

    def imu(self, R, acc_room, room_name, rng):
        """Return the filtered orientation, whether the IMU answers, and the acceleration without gravity."""
        N, R_inv = len(R), np.swapaxes(R, -1, -2)
        gravity = np.array([0, 0, G])

        acc = (R_inv @ (acc_room + gravity)[..., None])[..., 0] + rng.normal(size=(N, N_TAGS, 3)) * self.acc_noise

        rate = Rotation.from_matrix((R_inv[:-1] @ R[1:]).reshape(-1, 3, 3)).as_rotvec().reshape(N - 1, N_TAGS, 3)
        gyro = np.concatenate([rate[:1], rate]) / TICK_S + rng.uniform(-GYRO_BIAS, GYRO_BIAS, (1, N_TAGS, 3))
        gyro += rng.normal(size=(N, N_TAGS, 3)) * self.gyro_noise

        fields = self.settings['magnetic_field_uT']
        fields = fields.get(room_name) or sum(fields.values(), [])
        field = np.array(fields[int(rng.integers(len(fields)))], float)
        disturbance = slow_noise(rng, (N, N_TAGS, 3), self.field_noise, self.field_ticks)
        mag = (R_inv @ (field + disturbance)[..., None])[..., 0]

        n_gaps = self.gap_chance.shape[1]
        for k in range(N_TAGS):  # hold the magnetometer between its samples
            at = np.cumsum(rng.choice(n_gaps, N + 1, p=self.gap_chance[k]).clip(min=1)) - int(rng.integers(n_gaps))
            new = np.zeros(N, bool)
            new[at[(at >= 0) & (at < N)]] = True
            mag[:, k] = mag[np.maximum.accumulate(np.where(new, np.arange(N), 0)), k]

        R_filter = orientation_filter(acc, gyro, mag, self.settings['madgwick_gain'])
        R_filter = rot_z(np.arctan2(field[1], field[0])) @ R_filter
        imu_ok = two_state(rng, N, self.per_tag('imu_loss_start'), self.per_tag('imu_loss_end'))
        return R_filter, imu_ok, (R_filter @ acc[..., None])[..., 0] - gravity

    def uwb(self, distance, clear, rng):
        """Simulate the range reports from the true distances (N, 6, 4) and the clear paths.

        Returns the ranges, whether they are valid, and the ticks at which a new report arrives.
        """
        N = len(distance)
        ticks = np.arange(N) * TICK_S
        ranges = np.zeros((N, N_TAGS, N_ANCHORS), np.float32)
        valid, fresh = np.zeros(ranges.shape, bool), np.zeros(ranges.shape, bool)

        bias, noise, noise_ticks, excess, answer_rate = (
            self.per_tag(key) for key in
            ('range_bias_m', 'range_noise_m', 'range_noise_ticks', 'range_blocked_excess_m', 'range_answer_rate'))

        for k in range(N_TAGS):
            shortest, longest = REPORT_S - REPORT_SPREAD_S, REPORT_S + REPORT_SPREAD_S
            start = float(rng.uniform(0, REPORT_S)) - REPORT_S
            t = start + np.cumsum(rng.uniform(shortest, longest, int(N * TICK_S / shortest) + 2))
            t = t[t <= ticks[-1]]
            size = (len(t), N_ANCHORS)

            r = np.stack([np.interp(t, ticks, distance[:, k, a]) for a in range(N_ANCHORS)], 1)
            r += rng.normal(size=(1, N_ANCHORS)) * bias[k]
            r += slow_noise(rng, size, noise[k], noise_ticks[k] * TICK_S / REPORT_S)
            nearest = np.clip(np.round(t / TICK_S).astype(int), 0, N - 1)
            r += ~clear[nearest, k] * rng.exponential(excess[k], size)
            r = np.round(r.clip(min=0.01) * 100) / 100

            # lost reports come in runs, with the given share of answers in the long run
            odds = answer_rate[k] / max(1 - answer_rate[k], 1e-6)
            stop = min(1.0, 1.0 / max(3.0 * odds, 1e-9))
            answered = two_state(rng, len(t), np.full(N_ANCHORS, stop), np.full(N_ANCHORS, min(stop * odds, 1.0)))

            last = np.searchsorted(t, ticks, side='right') - 1
            has, row = last >= 0, last.clip(min=0)
            recent = has & (ticks - t[row] <= UWB_MAX_AGE_S)
            valid[:, k] = answered[row] & recent[:, None] & (r[row] < RANGE_MAX_M)
            ranges[:, k] = np.where(valid[:, k], r[row], 0.0)
            fresh[:, k] = valid[:, k] & (has & (last != np.r_[-1, last[:-1]]))[:, None]

        return ranges, valid, fresh

    def window(self, clip, start, stop, rng):
        """Simulate ticks start to stop of a clip in the form the denoiser gives, with warm-up ticks before them.

        Returns the readings and the number of warm-up ticks.
        """
        first = max(0, start - max(WARMUP_TICKS, DISPLACEMENT_TICKS + 1))
        part = slice(first, stop)

        R = mat_from_6d(clip.sensor_6d[part].astype(np.float64))
        R, imu_ok, a_w = self.imu(R, clip.sensor_acc[part].astype(np.float64), clip.room.name, rng)
        dp, dp_ok = integrate_displacement(torch.tensor(a_w).transpose(0, 1), torch.tensor(imu_ok).transpose(0, 1))
        ranges, valid, fresh = self.uwb(clip.distance[part].astype(np.float64), clip.clear[part], rng)

        readings = {
            'R': R.astype(np.float32), 'R_sigma': np.tile(self.R_sigma, (len(R), 1, 1)), 'R_valid': imu_ok,
            'dp': dp.transpose(0, 1).numpy().astype(np.float32), 'dp_valid': dp_ok.transpose(0, 1).numpy(),
            'dp_sigma': np.tile(self.dp_sigma, (len(R), 1, 1)),
            'range': ranges, 'range_valid': valid, 'fresh': fresh, 'a_w': a_w
        }
        return readings, start - first
