"""
Scores of the paper.

Pose (per session, then the plain mean over sessions):
  mpjpe_cm       joint position error of the 24 joints with the pelvis aligned
  sip_deg        global rotation error of hips and shoulders
  jitter_km_s3   mean third derivative of the predicted joints
  The root and the joints that no sensor sees (ankles, toes, wrists, hands) are set to the identity in both poses first.
  Runs of fewer than 4 valid ticks are left out.
Placement (weighted by the number of valid ticks; the root trajectory error is a plain mean over sessions):
  root_cm        position error of the pelvis, without alignment
  rte_pct        the same after the best rotation and shift of the whole path, divided by the distance travelled
  skating_cm     horizontal movement of a foot per tick while the reference foot is on the floor
  penetration_cm, floating_cm   lowest body vertex below or above the floor, beyond 5 mm
  phys_err_cm    the sum of the last three
"""

import numpy as np
import torch

from anchor_param import *
from utility.body import global_rotations, joint_positions, mat_to_rotvec, rest_joint_regression, rot6d_to_mat

UNSENSED = [0, 7, 8, 10, 11, 20, 21, 22, 23]
SIP_JOINTS = [1, 2, 16, 17]
FLOOR_TOLERANCE_M = 0.005


def _joints(R_local, betas, gender):
    """Return the 24 joints with the pelvis at its rest position, and the global rotations."""
    J0, Jdirs = rest_joint_regression(GENDERS[gender])
    rest = torch.tensor(J0 + Jdirs @ np.asarray(betas, np.float64))
    G = global_rotations(R_local, PARENTS_24)
    return joint_positions(G, rest, rest[0].expand(len(G), 3), PARENTS_24), G


def pose_scores(x0, ref, valid, betas_in, betas_ref, gender):
    """Score x0 against ref (T, 151). betas_in is the shape from the person's height, betas_ref the reference's."""
    R, Rr = (rot6d_to_mat(v[:, ROT6D].double().cpu().reshape(-1, 24, 6)) for v in (x0, ref))
    R[:, UNSENSED] = Rr[:, UNSENSED] = torch.eye(3, dtype=torch.float64)
    edges = np.flatnonzero(np.diff(np.r_[0, np.asarray(valid).astype(int), 0]))
    total, ticks = np.zeros(3), 0
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < 4:
            continue
        J, G = _joints(R[a:b], betas_in, gender)
        Jr, Gr = _joints(Rr[a:b], betas_ref, gender)
        error = ((J - J[:, :1]) - (Jr - Jr[:, :1])).norm(dim=-1).mean() * 100
        sip = torch.rad2deg(mat_to_rotvec(G[:, SIP_JOINTS].transpose(-1, -2) @ Gr[:, SIP_JOINTS]).norm(dim=-1)).mean()
        jerk = (J[3:] - 3 * J[2:-1] + 3 * J[1:-2] - J[:-3]).norm(dim=-1).mean() * HZ**3 / 1000
        total, ticks = total + np.array([float(error), float(sip), float(jerk)]) * (b - a), ticks + (b - a)
    return dict(zip(('mpjpe_cm', 'sip_deg', 'jitter_km_s3'), total / max(ticks, 1)))


def root_trajectory_error(pred, ref):
    """Return the path's mean error after the best rotation and shift (Kabsch), in percent of the distance travelled."""
    p, r = pred - pred.mean(0), ref - ref.mean(0)
    U, _, Vt = np.linalg.svd(r.T @ p)
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    travelled = np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()
    return float(np.linalg.norm(r - p @ R.T, axis=1).mean() / travelled * 100)


@torch.no_grad()
def body(fk, x0, betas, gender, chunk=600):
    """Return the joints (T, 22, 3) and the height of the lowest vertex (T,)."""
    J, low = [], []
    for x in x0.split(chunk):
        v, j = fk.body(x[:, ROT6D], x[:, ROOT], betas, gender)
        J.append(j)
        low.append(v[..., 2].min(1).values)
    return torch.cat(J), torch.cat(low)


def placement_scores(fk, x0, ref, valid, betas_in, gender):
    """Score where the body is in the room and how its feet meet the floor."""
    v = torch.as_tensor(valid, device=x0.device).bool()
    J, low = body(fk, x0, betas_in, gender)
    on_floor = ref[:, CONTACT] > 0.5
    both = on_floor[1:] & on_floor[:-1] & v[1:, None] & v[:-1, None]
    step = (J[1:, FEET, :2] - J[:-1, FEET, :2]).norm(dim=-1)[both]
    root, root_ref = x0[v][:, ROOT], ref[v][:, ROOT]
    return dict(root_cm=float((root - root_ref).norm(dim=-1).mean() * 100),
                rte_pct=root_trajectory_error(root.double().cpu().numpy(),
                                              root_ref.double().cpu().numpy()),
                skating_cm=float(step.mean() * 100) if len(step) else float('nan'),
                penetration_cm=float((-low - FLOOR_TOLERANCE_M).clamp(min=0)[v].mean() * 100),
                floating_cm=float((low - FLOOR_TOLERANCE_M).clamp(min=0)[v].mean() * 100))


def validation_error_mm(fk, x0, ref, valid, betas_in, betas_ref, gender):
    """Return the mean joint error in the room, without alignment. It chooses the checkpoint."""
    v = torch.as_tensor(valid, device=x0.device).bool()
    return float(
        (body(fk, x0, betas_in, gender)[0] - body(fk, ref, betas_ref, gender)[0]).norm(dim=-1)[v].mean() * 1000)


def summarize(rows):
    """Average the scores over the sessions as the paper does. Each row holds one session's scores and `ticks`."""
    w = np.array([r['ticks'] for r in rows], float)
    out = {k: float(np.mean([r[k] for r in rows])) for k in ('mpjpe_cm', 'sip_deg', 'jitter_km_s3', 'rte_pct')}
    for k in ('root_cm', 'skating_cm', 'penetration_cm', 'floating_cm'):
        x = np.array([r[k] for r in rows])
        ok = np.isfinite(x)
        out[k] = float(np.average(x[ok], weights=w[ok])) if ok.any() else float('nan')
    out['phys_err_cm'] = out['skating_cm'] + out['penetration_cm'] + out['floating_cm']
    return dict(out, sessions=len(rows))
