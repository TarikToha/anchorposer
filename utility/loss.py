"""
Training losses of the Room-Anchored Poser.

1. Data terms: rotations, root position and velocity, heading, foot contacts and joints.
2. Physical penalties: penetration, floating, skating and jerk.
"""

import torch
import torch.nn.functional as F

from anchor_param import CONTACT, FEET, HZ, LOSS_WEIGHTS, ROOT, ROT6D
from utility.body import rot6d_to_mat

FOOT_HEIGHT_M = [0.09, 0.09, 0.03, 0.03]  # of ankle and toe joints when the foot is flat on the floor


def _heading(root6d):
    """Return the direction the body faces on the floor, which is SMPL's z axis."""
    return F.normalize(rot6d_to_mat(root6d)[..., :2, 2], dim=-1)


def _mean(x, w):
    """Return the weighted mean."""
    return (x * w).sum() / w.sum().clamp(min=1)


def _speed(x):
    """Return the length of vectors, with a finite gradient at zero."""
    return ((x**2).sum(-1) + 1e-8).sqrt()


def pose_losses(pred, ref, w):
    """Return the data terms of pred and ref (B, N, 151). w (B, N) is the confidence of the reference, 0 if missing."""
    dv = (pred[:, 1:, ROOT] - pred[:, :-1, ROOT]) - (ref[:, 1:, ROOT] - ref[:, :-1, ROOT])
    return dict(rotation=_mean(((pred[..., ROT6D] - ref[..., ROT6D])**2).mean(-1), w),
                root=_mean(((pred[..., ROOT] - ref[..., ROOT])**2).sum(-1), w),
                velocity=_mean((dv**2).sum(-1), torch.minimum(w[:, 1:], w[:, :-1])),
                heading=_mean(1 - (_heading(pred[..., :6]) * _heading(ref[..., :6])).sum(-1), w),
                contact=_mean(((pred[..., CONTACT] - ref[..., CONTACT])**2).mean(-1), w))


def body_losses(fk, pred, ref, w, inside, betas_in, betas_ref, gender, n_ticks):
    """Return the terms on the joints.

    They use `n_ticks` random ticks per window, and 4 ticks in a row for skating and jerk. `inside` (B, N) marks real
    ticks, not padding. The prediction uses the shape from the person's height, as at run time.
    """
    B, N, dev = len(pred), pred.shape[1], pred.device

    def joints(x, betas):
        k = x.shape[1]
        rows = lambda v: v[:, None].expand(-1, k, *v.shape[1:]).reshape(B * k, *v.shape[1:])
        return fk.joints(x[..., ROT6D].reshape(-1, 144), x[..., ROOT].reshape(-1, 3), rows(betas),
                         rows(gender)).view(B, k, 22, 3)

    row = torch.arange(B, device=dev)[:, None]
    idx = torch.randint(0, N, (B, n_ticks), device=dev)
    p, r, wk, real = pred[row, idx], ref[row, idx], w[row, idx], inside[row, idx].float()
    J = joints(p, betas_in)
    with torch.no_grad():
        Jr = joints(r, betas_ref)
    out = dict(joints=_mean(_speed((J - J[:, :, :1]) - (Jr - Jr[:, :, :1])).mean(-1), wk))
    z, flat = J[..., FEET, 2], torch.tensor(FOOT_HEIGHT_M, device=dev)
    on_floor = r[..., CONTACT] * (wk > 0)[..., None]
    out['penetration'] = _mean(F.relu(flat - z).mean(-1), real)
    out['floating'] = _mean((z - flat).abs(), on_floor)
    idx = torch.randint(0, N - 4, (B, 1), device=dev) + torch.arange(4, device=dev)
    J = joints(pred[row, idx], betas_in)
    on_floor = ref[row, idx][..., CONTACT] * (w[row, idx] > 0)[..., None]
    out['skating'] = _mean(
        _speed(J[:, 1:, FEET, :2] - J[:, :-1, FEET, :2]) * HZ, torch.minimum(on_floor[:, 1:], on_floor[:, :-1]))
    jerk = _speed(J[:, 3:] - 3 * J[:, 2:-1] + 3 * J[:, 1:-2] - J[:, :-3]).mean((1, 2)) * HZ**3 / 1000
    out['jerk'] = _mean(jerk, inside[row, idx].all(1).float())
    return out


def total(terms):
    """Return the weighted sum of all terms."""
    return sum(LOSS_WEIGHTS[k] * v for k, v in terms.items())
