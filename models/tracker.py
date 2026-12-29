"""
Tag Tracker of AnchorPoser.

One extended Kalman filter per tag turns the denoised IMU and range data into a smooth causal position track.

State: position, velocity and accelerometer bias (9 values) in room coordinates.
Predict: integrate the acceleration. The process noise is set so that the variance of a 0.5 s displacement equals the
  denoiser's sigma^2 (white-noise acceleration, Bar-Shalom, Li and Kirubarajan 2001). Without IMU data the velocity
  stays constant.
Update: every new range once, when it arrives, with a fixed sigma per tag. Reports are not gated.
Start: the first least-squares position, combined with a prior that the tag is inside the room.
Bias prior and random walk follow the values of UMotion (Liu et al., CVPR 2025).
"""

import numpy as np
from numba import njit

from anchor_param import DISPLACEMENT_TICKS, N_ANCHORS, N_TAGS, TICK_S
from utility.sensor import bounded_positions

V0_VAR = 1.0  # (m/s)^2, velocity variance at the start
Q_NO_IMU = 0.5  # m^2/s^3, process noise density on ticks without IMU data
SIGMA_BIAS = 1e-2  # m/s^2/sqrt(s), random walk of the accelerometer bias
BIAS0_STD = 0.4  # m/s^2, accelerometer bias at the start
NX = 9


@njit(cache=True)
def _start(fix, rsig, usable, anchors, lo, hi, room_var, room_center, x, P):
    """Fill x and P from a least-squares position; False if the anchors do not determine it."""
    m = 0
    for j in range(N_ANCHORS):
        if usable[j]:
            m += 1
    J, Rj, r = np.zeros((m, 3)), np.zeros(m), 0
    for j in range(N_ANCHORS):
        if usable[j]:
            d = fix - anchors[j]
            J[r] = d / np.sqrt((d * d).sum())
            Rj[r] = rsig**2
            r += 1
    JtJ = J.T @ J
    sv = np.linalg.svd(JtJ)[1]
    if sv.min() <= 0.0 or sv.max() / sv.min() > 1e8:
        return False
    L = np.linalg.solve(JtJ, J.T)
    P[:, :] = 0.0
    P[0:3, 0:3] = L @ (L.T * Rj.reshape(-1, 1))
    if not (lo < fix[2] < hi):  # on the floor or ceiling: the height is unknown
        P[2, :] = 0.0
        P[:, 2] = 0.0
        P[2, 2] = 1e12
    info = np.linalg.inv(P[0:3, 0:3])
    eta = info @ fix
    for i in range(3):
        info[i, i] += 1.0 / room_var[i]
        eta[i] += room_center[i] / room_var[i]
    P[0:3, 0:3] = np.linalg.inv(info)
    x[:] = 0.0
    x[0:3] = np.ascontiguousarray(P[0:3, 0:3]) @ eta
    for i in range(3):
        P[3 + i, 3 + i] = V0_VAR
        P[6 + i, 6 + i] = BIAS0_STD**2
    return True


@njit(cache=True)
def _track_tag(a_w, imu_ok, dp_sigma, rng, rsig, fresh, fix, fix_ok, usable, anchors, dt, lo, hi, room_var,
               room_center, pos, sig, ok):
    """Run the filter of one tag over a whole sequence, filling pos, sig and ok."""
    I, F_still = np.eye(NX), np.eye(NX)
    for i in range(3):
        F_still[i, 3 + i] = dt
    F_imu = F_still.copy()
    for i in range(3):
        F_imu[i, 6 + i] = -dt * dt / 2
        F_imu[3 + i, 6 + i] = -dt
    x, P, started = np.zeros(NX), np.zeros((NX, NX)), False
    for t in range(rng.shape[0]):
        if not started:
            if fix_ok[t]:
                started = _start(fix[t], rsig, usable[t], anchors, lo, hi, room_var, room_center, x, P)
        else:
            if imu_ok[t] and imu_ok[t - 1]:
                a = (a_w[t - 1] + a_w[t]) / 2 - x[6:9]
                x[0:3] = x[0:3] + dt * x[3:6] + dt**2 / 2 * a
                x[3:6] = x[3:6] + dt * a
                F, q = F_imu, 3.0 * dp_sigma[t]**2 / (DISPLACEMENT_TICKS * dt)**3
            else:
                x[0:3] = x[0:3] + dt * x[3:6]
                F, q = F_still, np.full(3, Q_NO_IMU)
            Q = np.zeros((NX, NX))
            for i in range(3):
                Q[i, i] = q[i] * dt**3 / 3
                Q[i, 3 + i] = q[i] * dt**2 / 2
                Q[3 + i, i] = q[i] * dt**2 / 2
                Q[3 + i, 3 + i] = q[i] * dt
                Q[6 + i, 6 + i] = SIGMA_BIAS**2 * dt
            P[:, :] = F @ P @ F.T + Q
            for j in range(N_ANCHORS):
                if not fresh[t, j]:
                    continue
                d = x[0:3] - anchors[j]
                dist = np.sqrt((d * d).sum())
                if dist < 1e-3:
                    continue
                H = np.zeros(NX)
                H[0:3] = d / dist
                R = rsig**2
                PH = P @ H
                K = PH / (H @ PH + R)
                x[:] = x + K * (rng[t, j] - dist)
                A = I - np.outer(K, H)
                P[:, :] = A @ P @ A.T + R * np.outer(K, K)
        if started:
            pos[t] = x[0:3]
            for i in range(3):
                sig[t, i] = np.sqrt(max(P[i, i], 1e-12))
            ok[t] = True


def track(obs, room, range_sigma):
    """Track the six tags of one sequence.

    obs holds arrays (N, 6, ...): a_w, R_valid, dp_sigma, range, range_valid, fresh, pos and pos_ok; range_sigma (6,).
    Returns the positions (N, 6, 3), their sigma per axis (N, 6, 3) and ok (N, 6), true once a filter has started.
    """
    N, K = obs['range'].shape[:2]
    f, b = lambda v: np.ascontiguousarray(v, np.float64), lambda v: np.ascontiguousarray(v, np.bool_)
    extent = np.r_[room.floor_max - room.floor_min, room.height]
    room_var, room_center = extent**2 / 12, np.r_[(room.floor_min + room.floor_max) / 2, room.height / 2]
    lo, hi = 1e-3 + 1e-6, room.height - 1e-3 - 1e-6
    pos, sig, ok = np.zeros((N, K, 3)), np.zeros((N, K, 3)), np.zeros((N, K), np.bool_)
    for k in range(K):
        p, s, o = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros(N, np.bool_)
        _track_tag(f(obs['a_w'][:, k]), b(obs['R_valid'][:, k]), f(obs['dp_sigma'][:, k]), f(obs['range'][:, k]),
                   float(range_sigma[k]), b(obs['fresh'][:, k]), f(obs['pos'][:, k]), b(obs['pos_ok'][:, k]),
                   b(obs['range_valid'][:, k]), f(room.anchors), TICK_S, lo, hi, room_var, room_center, p, s, o)
        pos[:, k], sig[:, k], ok[:, k] = p, s, o
    return pos.astype(np.float32), sig.astype(np.float32), ok


def add_track(measured, room, range_sigma):
    """Add the tag tracks to the denoised readings.

    Least-squares positions start the Kalman filters, whose positions and sigmas the poser reads. `range_sigma` holds
    one fixed value per tag.
    """
    obs = dict(measured)
    p = bounded_positions(
        np.where(obs['range_valid'], obs['range'], np.nan).reshape(-1, N_ANCHORS).astype(np.float64),
        room.anchors.astype(np.float32).astype(np.float64), room.height)
    obs['pos_ok'] = np.isfinite(p[:, 0]).reshape(-1, N_TAGS)
    obs['pos'] = np.nan_to_num(p).reshape(-1, N_TAGS, 3).astype(np.float32)
    obs['pos'], obs['pos_sigma'], obs['pos_ok'] = track(obs, room, np.asarray(range_sigma, np.float32))
    return obs
