"""
Physics-Grounded Denoiser of AnchorPoser.

It corrects the readings of each tag and predicts how uncertain they are:

1. Mounting: the rotation from the sensor to its body segment.
2. Orientation: IMU orientation x mounting x a small correction.
3. Displacement: the acceleration integrated twice over 0.5 s; only its uncertainty is learned.
4. Ranges: a correction for each anchor, with one uncertainty per tag.

Each output is trained with a Gaussian negative log-likelihood. The network is causal and sees one tag at a time.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from anchor_param import *
from utility.body import (global_rotations, joint_positions, mat_to_rotvec, quat_to_mat, random_rotations,
                          rest_joint_regression, rot6d_to_mat, rot_z, rotvec_to_mat, site_positions, tag_sites)
from utility.sensor import quick_positions, stale_rows, tick_grid

# orientation, gyroscope, acceleration, magnetometer, new sample, field strength, calibration, valid
IMU_FEATURES = 9 + 3 + 3 + 3 + 1 + 1 + 4 + 1
MAG = slice(15, 18)  # the magnetometer in these features
# ranges, valid, age, position, residual, position ok, anchor directions, anchor distances
UWB_FEATURES = 4 + 4 + 1 + 3 + 1 + 1 + 12 + 4
FIELD_UT = 42.71  # usual strength of the magnetic field (uT); scales one input
IMU_MAX_AGE_S = 0.05
PER_TICK = [
    'imu', 'uwb', 'R_imu', 'acc', 'gyro', 'ranges', 'imu_ok', 'range_ok', 'ref_valid', 'ref_pos', 'ref_rot',
    'ref_dist'
]

PER_TAG = ['mount_t_pose', 'mount_t_pose_ok', 'mount', 'mount_ok']


def integrate_displacement(a_world, ok):
    """Integrate the acceleration without gravity (..., L, 3) twice over H ticks.

    Returns p[i] - p[i-H] - v[i-H] H dt by the trapezoid rule, and where it is valid.
    """
    H = DISPLACEMENT_TICKS
    a = torch.nan_to_num(a_world) * ok[..., None]
    zero = torch.zeros_like(a[..., :1, :])
    integrate = lambda x: torch.cat([zero, torch.cumsum((x[..., 1:, :] + x[..., :-1, :]) * TICK_S / 2, -2)], -2)
    V = integrate(a)
    P = integrate(V)
    bad = F.pad(torch.cumsum((~ok).to(torch.int64), -1), (1, 0))
    dp, valid = torch.zeros_like(a), torch.zeros_like(ok)
    dp[..., H:, :] = P[..., H:, :] - P[..., :-H, :] - V[..., :-H, :] * (H * TICK_S)
    valid[..., H:] = (bad[..., H + 1:] - bad[..., :-(H + 1)]) == 0
    return dp, valid


def reference_displacement(p, valid):
    """Return the same quantity from reference positions p (..., L, 3). It is valid only if every tick it reads is."""
    H = DISPLACEMENT_TICKS
    p = torch.nan_to_num(p)
    v = torch.zeros_like(p)
    v[..., 1:-1, :] = (p[..., 2:, :] - p[..., :-2, :]) / (2 * TICK_S)
    dp, ok = torch.zeros_like(p), torch.zeros_like(valid)
    dp[..., H:, :] = p[..., H:, :] - p[..., :-H, :] - v[..., :-H, :] * (H * TICK_S)
    E = H + 2
    bad = F.pad(torch.cumsum((~valid).to(torch.int64), -1), (1, 0))
    ok[..., E - 1:] = (bad[..., E:] - bad[..., :-E]) == 0
    return dp, ok


def mean_mounting(R_imu, R_segment):
    """The rotation S that brings R_imu S closest to R_segment over all rows."""
    U, _, Vt = torch.linalg.svd((R_imu.transpose(-1, -2) @ R_segment).sum(0))
    D = torch.diag(torch.tensor([1.0, 1.0, float(torch.sign(torch.linalg.det(U @ Vt)))], dtype=U.dtype))
    return U @ D @ Vt


def _reference(session):
    """Return tag positions (N, 6, 3) and segment rotations (N, 6, 3, 3) of the reference body."""
    N, ok = len(session), session.valid
    pos, rot = torch.zeros(N, 6, 3, dtype=torch.float64), torch.eye(3, dtype=torch.float64).expand(N, 6, 3, 3).clone()
    if ok.any():
        x0 = torch.tensor(session.x0[ok], dtype=torch.float64)
        G_ = global_rotations(rot6d_to_mat(x0[:, ROT6D].reshape(-1, 24, 6))[:, :22], PARENTS)
        J0, Jdirs = rest_joint_regression(session.gender_name)
        rest = torch.tensor((J0 + Jdirs @ session.betas.astype(np.float64))[:22])
        joints = joint_positions(G_, rest, x0[:, ROOT], PARENTS)
        frac, offset = tag_sites(session.height_m, session.gender_name)
        pos[ok] = site_positions(joints, G_, torch.tensor(frac), torch.tensor(offset))
        rot[ok] = G_[:, SEGMENT_JOINT]
    return pos, rot


def session_inputs(session):
    """Return what the denoiser reads for one session, tags first: (6, N, ...).

    With a reference pose, the training targets are included.
    """
    tags = session.read_tags()
    grid = tick_grid(session, tags)
    N, f64 = len(grid), torch.float64
    t, anchors = torch.tensor(grid), torch.tensor(session.room.anchors)
    new = lambda *s: torch.zeros(6, N, *s, dtype=f64)
    imu, uwb, acc, gyro, ranges = new(IMU_FEATURES), new(UWB_FEATURES), new(3), new(3), new(N_ANCHORS)
    R_imu = torch.eye(3, dtype=f64).expand(6, N, 3, 3).clone()
    imu_ok, range_ok, age_all = (torch.zeros(6, N, dtype=torch.bool), torch.zeros(6, N, N_ANCHORS, dtype=torch.bool),
                                 torch.zeros(6, N, dtype=f64))
    yaw = torch.tensor(rot_z(session.yaw_rad))
    for k, raw in enumerate(tags):
        s = {key: torch.tensor(v) for key, v in raw.items()}
        if len(s['t']):
            j = torch.searchsorted(s['t'], t, right=True) - 1
            idx = j.clamp(min=0)
            recent = (j >= 0) & (t - s['t'][idx] <= IMU_MAX_AGE_S)
            q = s['quat'][idx]
            good = (torch.isfinite(q).all(1)
                    & (torch.linalg.norm(torch.nan_to_num(q), dim=1) > 0.5)
                    & torch.isfinite(s['acc'][idx]).all(1)
                    & torch.isfinite(s['gyro'][idx]).all(1))
            m = recent & good & ~torch.tensor(stale_rows(raw['gyro_raw']))[idx]
            imu_ok[k] = m
            R_imu[k] = torch.where(m[:, None, None], yaw[None] @ quat_to_mat(q), torch.eye(3, dtype=f64))
            acc[k], gyro[k] = (torch.nan_to_num(s['acc'][idx]) * m[:, None],
                               torch.nan_to_num(s['gyro'][idx]) * m[:, None])
            mag = torch.nan_to_num(s['mag'][idx])
            changed = torch.cat([torch.ones(1, dtype=torch.bool), (s['mag'][1:] != s['mag'][:-1]).any(1)])[idx]
            fresh = torch.ones(N, dtype=torch.bool)
            fresh[1:] = idx[1:] != idx[:-1]
            strength = torch.linalg.norm(mag, dim=1) / FIELD_UT - 1.0
            imu[k] = torch.cat([
                R_imu[k].reshape(N, 9), gyro[k], acc[k], mag * m[:, None] / 50.0,
                (fresh & changed & m)[:, None].to(f64), strength[:, None] * m[:, None],
                torch.nan_to_num(s['cal'][idx]) / 3.0 * m[:, None], m[:, None].to(f64)
            ], 1)
        if len(s['uwb_t']):
            j = torch.searchsorted(s['uwb_t'], t, right=True) - 1
            has, idx = j >= 0, j.clamp(min=0)
            age = t - s['uwb_t'][idx]
            r = s['ranges'][idx]
            ok = has[:, None] & (age[:, None] <= UWB_MAX_AGE_S) & torch.isfinite(r)
            ranges[k], range_ok[k], age_all[k] = torch.nan_to_num(r) * ok, ok, age.clamp(0, 1) * has
            pos, rms, fix = quick_positions(ranges[k], ok, anchors)
            d = anchors[None] - pos[:, None, :]
            dist = torch.linalg.norm(d, dim=-1)
            uwb[k] = torch.cat([
                ranges[k], ok.to(f64), age_all[k][:, None], pos * fix[:, None], rms[:, None] * fix[:, None],
                fix[:, None].to(f64), (d / dist.clamp(min=1e-6)[..., None]).reshape(N, 12) * fix[:, None],
                dist * fix[:, None]
            ], 1)
    out = dict(imu=imu,
               uwb=uwb,
               R_imu=R_imu,
               acc=acc,
               gyro=gyro,
               imu_ok=imu_ok,
               ranges=ranges,
               range_ok=range_ok,
               mount_t_pose=torch.tensor(session.mount),
               mount_t_pose_ok=torch.tensor(session.mount_ok))
    # a new report arrives at the tick where the age of the report stops growing
    any_ok, age = range_ok.any(-1), age_all.float()
    before, any_before = F.pad(age[:, :-1], (1, 0)), F.pad(any_ok[:, :-1], (1, 0))
    out['fresh'] = range_ok & (any_ok & (~any_before | (age < before + TICK_S / 2)))[..., None]
    if session.has_reference:
        pos, rot = _reference(session)
        valid = torch.tensor(session.valid)
        mount, mount_ok = torch.eye(3, dtype=f64).expand(6, 3, 3).clone(), torch.zeros(6, dtype=torch.bool)
        for k in range(N_TAGS):
            rows = imu_ok[k] & valid
            if int(rows.sum()) > 50:
                mount[k], mount_ok[k] = mean_mounting(R_imu[k][rows], rot[rows, k]), True
        out.update(ref_valid=valid[None].expand(6, N).clone(),
                   ref_pos=pos.transpose(0, 1),
                   ref_rot=rot.transpose(0, 1),
                   mount=mount,
                   mount_ok=mount_ok,
                   ref_dist=(torch.linalg.norm(pos[:, :, None, :] - anchors[None, None], dim=-1) *
                             valid[:, None, None]).transpose(0, 1))
    out = {k: v.float() if v.is_floating_point() else v for k, v in out.items()}
    return dict(out, t_s=grid)


def make_batch(samples, tags, start, L, device, augment):
    """Stack windows of single tags, L ticks from `start`, padded with zeros.

    Augmenting turns every sensor by a random rotation, as if it had been strapped on differently.
    """
    out = {k: [] for k in PER_TICK if k in samples[0]}
    inside = torch.zeros(len(samples), L, dtype=torch.bool)
    for i, (s, k, i0) in enumerate(zip(samples, tags, start)):
        for key, rows in out.items():
            x = s[key][k, i0:i0 + L]
            n = len(x)
            rows.append(x if n == L else torch.cat([x, x.new_zeros((L - n, ) + x.shape[1:])]))
        inside[i, :n] = True
    b = {k: torch.stack(v).to(device) for k, v in out.items()}
    b.update({
        key: torch.stack([s[key][k] for s, k in zip(samples, tags)]).to(device)
        for key in PER_TAG if key in samples[0]
    })
    b['inside'], b['tag'], eye = inside.to(device), torch.tensor(tags, device=device), torch.eye(3, device=device)
    for key in ('R_imu', 'ref_rot'):
        if key in b:
            b[key] = torch.where(b['inside'][..., None, None], b[key], eye)
    if augment:
        B, Q = len(samples), random_rotations(len(samples), device)
        turn = lambda v: (Q[:, None] @ v[..., None])[..., 0]
        b['acc'], b['gyro'] = turn(b['acc']), turn(b['gyro'])
        b['R_imu'] = torch.where(b['imu_ok'][..., None, None], b['R_imu'] @ Q.transpose(-1, -2)[:, None], eye)
        b['mount'], b['mount_t_pose'] = Q @ b['mount'], Q @ b['mount_t_pose']
        b['imu'] = torch.cat(
            [b['R_imu'].reshape(B, L, 9), b['gyro'], b['acc'],
             turn(b['imu'][..., MAG]), b['imu'][..., MAG.stop:]], -1)
    return b


def gaussian_nll(error, logsig):
    """Return the Gaussian negative log-likelihood of an error."""
    return 0.5 * (error * torch.exp(-logsig))**2 + logsig


def losses(o, b, counted=None):
    """Return the sum of the four likelihood terms.

    `counted` (B, L) leaves ticks out of the loss, such as those that only warm up the network.
    """
    counted = b['inside'] if counted is None else counted
    mean = lambda x, m: (x * m).sum() / m.sum().clamp(min=1)
    imu = counted & b['imu_ok']
    out = {}
    mount_error = mat_to_rotvec(o['mount'].transpose(-1, -2) @ b['mount'][:, None])
    out['mount'] = mean(gaussian_nll(mount_error, o['mount_logsig']).sum(-1), imu & b['mount_ok'][:, None])
    R_error = mat_to_rotvec(o['R'] @ b['ref_rot'].transpose(-1, -2))
    out['orientation'] = mean(gaussian_nll(R_error, o['R_logsig']).sum(-1), imu & b['ref_valid'])
    dp, ok = reference_displacement(b['ref_pos'], b['ref_valid'] & counted)
    out['displacement'] = mean(gaussian_nll(o['dp'] - dp, o['dp_logsig']).sum(-1), o['dp_ok'] & ok & imu)
    out['range'] = mean(gaussian_nll(o['range'] - b['ref_dist'], o['range_logsig']),
                        b['range_ok'] & (b['ref_valid'] & counted)[..., None])
    return sum(out.values())


def whole_session(s, device):
    """Return all six tags of a session as one batch."""
    return make_batch([s] * N_TAGS, list(range(N_TAGS)), [0] * N_TAGS, len(s['t_s']), device, augment=False)


@torch.no_grad()
def denoise(model, s, device):
    """Return a session's denoised readings as (N, 6, ...) arrays, the input of the tracker and the poser."""
    o = model(whole_session(s, device))
    f = lambda x: x.transpose(0, 1).cpu().numpy()
    return dict(t_s=s['t_s'],
                R=f(o['R']),
                R_sigma=f(torch.exp(o['R_logsig'])),
                R_valid=f(s['imu_ok']),
                dp=f(o['dp']),
                dp_sigma=f(torch.exp(o['dp_logsig'])),
                dp_valid=f(o['dp_ok']),
                range=f(o['range']),
                range_valid=f(s['range_ok']),
                a_w=f(o['a_w']),
                fresh=f(s['fresh']))


def range_sigma(measured, inputs):
    """Return the tracker's fixed range sigma of each tag.

    It is the RMS error of the denoised ranges on the training sessions. Every report counts once.
    """
    total, count = np.zeros(N_TAGS), np.zeros(N_TAGS)
    for m, s in zip(measured, inputs):
        ok = m['fresh'] & s['ref_valid'][0].numpy()[:, None, None]
        e = m['range'].astype(np.float64) - s['ref_dist'].numpy().astype(np.float64).swapaxes(0, 1)
        total, count = total + (e**2 * ok).sum((0, 2)), count + ok.sum((0, 2))
    if (count == 0).any():
        raise SystemExit(f"no training ranges for {[TAGS[k] for k in np.flatnonzero(count == 0)]}")
    return check_range_sigma(np.sqrt(total / count))


def check_range_sigma(sigma):
    """Check that there is one plausible sigma per tag."""
    sigma = np.asarray(sigma, np.float64)
    if sigma.shape != (N_TAGS, ) or not ((sigma > 0) & (sigma < 1.0)).all():
        raise SystemExit(f"range sigma {sigma}: need one value between 0 and 1 m per tag")
    return sigma


class CausalConv(nn.Module):
    """1D convolution that sees only the past."""

    def __init__(self, c, k, dilation):
        super().__init__()
        self.pad, self.conv = (k - 1) * dilation, nn.Conv1d(c, c, k, dilation=dilation)

    def forward(self, x):
        """Pad on the left and convolve."""
        return self.conv(F.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    """Causal dilated convolutions with residual connections."""

    def __init__(self, c_in, c, dilations):
        super().__init__()
        self.inp = nn.Linear(c_in, c)
        self.blocks = nn.ModuleList(
            [nn.Sequential(CausalConv(c, 3, d), nn.GELU(), nn.Conv1d(c, c, 1)) for d in dilations])
        self.norms = nn.ModuleList([nn.LayerNorm(c) for _ in dilations])

    def forward(self, x):
        """Return features (B, L, C) for inputs (B, L, C_in)."""
        h = self.inp(x)
        for block, norm in zip(self.blocks, self.norms):
            h = h + block(norm(h).transpose(1, 2)).transpose(1, 2)
        return h


class Denoiser(nn.Module):
    """Causal network that corrects one tag stream."""

    def __init__(self, hidden):
        super().__init__()
        self.tag_emb = nn.Embedding(N_TAGS, hidden)
        self.imu_tcn = TCN(IMU_FEATURES + hidden, hidden, [1, 2, 4, 8, 16])  # sees 2.1 s
        self.uwb_tcn = TCN(UWB_FEATURES + hidden, hidden, [1, 2, 4, 8])  # sees 1.0 s
        self.mount_gru = nn.GRU(hidden + 10, hidden, batch_first=True)  # + T-pose mounting and whether there is one
        self.mount_head = nn.Linear(hidden, 6 + 3)
        self.ori_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 3 + 3))
        self.preint_head = nn.Sequential(nn.Linear(hidden + 3, hidden), nn.GELU(), nn.Linear(hidden, 3))
        self.range_head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, N_ANCHORS))
        self.range_logsig = nn.Parameter(torch.full((N_TAGS, ), float(np.log(0.2))))
        with torch.no_grad():  # start with no mounting and small corrections
            self.mount_head.weight.mul_(0.01)
            self.mount_head.bias.copy_(torch.tensor([1.0, 0, 0, 0, 1, 0] + [float(np.log(0.3))] * 3))
            self.ori_head[-1].weight.mul_(0.01)
            self.ori_head[-1].bias.copy_(torch.tensor([0.0] * 3 + [float(np.log(0.15))] * 3))
            self.range_head[-1].weight.mul_(0.01)
            self.range_head[-1].bias.zero_()
            self.preint_head[-1].bias.fill_(float(np.log(0.1)))

    def forward(self, b):
        """b: one tag per row, time second (see `make_batch`)."""
        B, L = b['imu'].shape[:2]
        e = self.tag_emb(b['tag'])[:, None].expand(B, L, -1)
        h_imu, h_uwb = self.imu_tcn(torch.cat([b['imu'], e], -1)), self.uwb_tcn(torch.cat([b['uwb'], e], -1))
        prior = torch.cat([b['mount_t_pose'].reshape(B, 9), b['mount_t_pose_ok'].float()[:, None]], 1)
        h_mount, _ = self.mount_gru(torch.cat([h_imu, prior[:, None].expand(B, L, 10)], -1))
        m = self.mount_head(h_mount)
        mount = rot6d_to_mat(m[..., :6])
        c = self.ori_head(torch.cat([h_imu, h_mount], -1))
        correction = rotvec_to_mat(c[..., :3])
        R = correction @ (b['R_imu'] @ mount.detach())
        a_w = ((correction.detach() @ b['R_imu']) @ b['acc'][..., None])[..., 0] - torch.tensor(
            [0.0, 0.0, G], device=R.device, dtype=R.dtype)
        dp, dp_ok = integrate_displacement(a_w, b['imu_ok'])
        motion = torch.stack([
            torch.linalg.norm(b['gyro'], dim=-1),
            torch.linalg.norm(b['acc'], dim=-1) / G,
            torch.linalg.norm(a_w, dim=-1) / G
        ], -1)
        H = DISPLACEMENT_TICKS
        motion = F.avg_pool1d(F.pad(motion.transpose(1, 2), (H - 1, 0)), H, stride=1).transpose(1, 2)
        dp_logsig = self.preint_head(torch.cat([h_imu, motion], -1)).clamp(-7, 2)
        return dict(mount=mount,
                    mount_logsig=m[..., 6:].clamp(-6, 2),
                    R=R,
                    R_logsig=c[..., 3:].clamp(-6, 2),
                    dp=dp,
                    dp_ok=dp_ok,
                    dp_logsig=dp_logsig,
                    a_w=a_w,
                    range=b['ranges'] - self.range_head(torch.cat([h_uwb, h_imu], -1)),
                    range_logsig=self.range_logsig[b['tag']][:, None, None].expand(B, L, N_ANCHORS))


def load_denoiser(device):
    """Load the denoiser and the fixed range uncertainty of each tag."""
    checkpoint = torch.load(CHECKPOINT_DIR / 'denoiser.pt', map_location=device, weights_only=True)
    model = Denoiser(checkpoint['hidden']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval(), check_range_sigma(checkpoint['range_sigma_m'])
