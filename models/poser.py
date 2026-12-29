"""
Room-Anchored Poser of AnchorPoser.

1. Build the input: orientation, displacement, position and uncertainty of each tag, the anchors, body shape, gender.
2. Predict joint rotations, root and foot contacts with a recurrent network; the root is a residual to the belly tag.
3. Smooth rotations and root with a causal One Euro filter (Casiez, Roussel and Vogel, CHI 2012).
"""

import numpy as np
import torch
import torch.nn as nn

from anchor_param import *
from utility.body import mat_to_6d, rot6d_to_mat

INPUT_DIM = N_TAGS * 21 + N_ANCHORS * 3 + 10 + 1
OUTPUT_DIM = 22 * 6 + 3 + 4
ANCHOR_SCALE, DISPLACEMENT_SCALE, POSITION_SCALE = 5.0, 0.3, 2.0  # metres


def hold_last(x, ok, fill):
    """Return the latest valid row at or before each tick, or `fill` before the first one."""
    idx = np.maximum.accumulate(np.where(ok, np.arange(len(ok)), -1))
    out = x[idx.clip(min=0)].copy()
    out[idx < 0] = fill
    return out


def log_sigma(s):
    """Return the horizontal and vertical log sigma. A turn about the vertical axis does not change them."""
    return np.log(np.stack([np.sqrt(s[..., 0]**2 + s[..., 1]**2), s[..., 2]], -1).clip(min=1e-4))


def features(obs, anchors, betas, gender, held=None):
    """Build the network's input (N, 149), with invalid values set to zero.

    Also returns the base rotation (N, 3, 3), the base position (N, 3) and the state to pass as `held` in the next call
    when the ticks come one at a time.
    """
    N, ori_ok, dp_ok, pos_ok = (len(obs['R']), obs['R_valid'].astype(bool), obs['dp_valid'].astype(bool),
                                obs['pos_ok'].astype(bool))
    R0, p0 = held if held is not None else (np.eye(3, dtype=np.float32), anchors.mean(0))
    R_base = hold_last(obs['R'][:, BELLY], ori_ok[:, BELLY], R0).astype(np.float32)
    pos_base = hold_last(obs['pos'][:, BELLY], pos_ok[:, BELLY], p0).astype(np.float32)
    keep, flag = lambda v, m: np.where(m[..., None], v, 0.0), lambda m: m[..., None].astype(np.float32)
    tag = np.concatenate([
        keep(mat_to_6d(obs['R']), ori_ok),
        keep(log_sigma(obs['R_sigma']), ori_ok),
        flag(ori_ok),
        keep(obs['dp'] / DISPLACEMENT_SCALE, dp_ok),
        keep(log_sigma(obs['dp_sigma']), dp_ok),
        flag(dp_ok),
        keep((obs['pos'] - pos_base[:, None]) / POSITION_SCALE, pos_ok),
        flag(pos_ok),
        keep(log_sigma(obs['pos_sigma']), pos_ok)
    ], -1)
    x = np.concatenate([
        tag.reshape(N, -1), ((anchors[None] - pos_base[:, None]) / ANCHOR_SCALE).reshape(N, -1),
        np.tile(betas, (N, 1)),
        np.full((N, 1), float(gender))
    ], 1)
    x = x.astype(np.float32)
    assert x.shape[1] == INPUT_DIM and np.isfinite(x).all(), 'a measurement marked valid is not finite'
    return x, R_base, pos_base, (R_base[-1], pos_base[-1])


@torch.no_grad()
def predict(model, obs, anchors, betas, gender, device):
    """Return the pose rows (N, 151) of a whole sequence. Feeding it tick by tick gives the same rows."""
    x, R_base, pos_base, _ = features(obs, anchors.astype(np.float32), betas, gender)
    t = lambda v: torch.tensor(v, device=device)[None]
    return model(t(x), t(R_base), t(pos_base))[0][0]


def filter_poses(x0, **settings):
    """Smooth the rotations and root position of pose rows (T, 151) on the CPU. Rotations stay orthonormal."""
    f, out = OneEuro(**settings), x0.clone()
    orthonormal = lambda v: mat_to_6d(rot6d_to_mat(v.reshape(-1, 22, 6))).reshape(-1, 132)

    rows = torch.cat([orthonormal(x0[:, BODY6D]), x0[:, ROOT]], 1).numpy()
    y = torch.tensor(np.stack([f.step(r) for r in rows]), dtype=torch.float32)
    out[:, BODY6D] = orthonormal(y[:, BODY6D])
    out[:, ROOT] = y[:, 132:135]
    return out


class Poser(nn.Module):
    """MLP, two-layer GRU and MLP."""

    def __init__(self, hidden, layers):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(INPUT_DIM, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True)
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, OUTPUT_DIM))
        nn.init.zeros_(self.dec[-1].weight)  # starts from the rest pose at the belly tag
        nn.init.zeros_(self.dec[-1].bias)

    def forward(self, x, R_base, pos_base, state=None):
        """x (B, N, 149) -> pose rows (B, N, 151) in room coordinates, and the GRU state."""
        y, state = self.gru(self.enc(x), state)
        y = self.dec(y)
        identity = torch.tensor(IDENTITY_6D, device=y.device)
        R = rot6d_to_mat(y[..., :132].unflatten(-1, (22, 6)) + identity)
        R = torch.cat([(R_base @ R[..., 0, :, :])[..., None, :, :], R[..., 1:, :, :]], -3)
        rot = mat_to_6d(R)
        hands = identity.expand(*rot.shape[:2], 2, 6)
        rot = torch.cat([rot, hands], -2).flatten(-2)
        return torch.cat([rot, pos_base + y[..., 132:135], torch.sigmoid(y[..., 135:139])], -1), state


def load_poser(device):
    """Load the poser."""
    checkpoint = torch.load(CHECKPOINT_DIR / 'poser.pt', map_location=device, weights_only=True)
    model = Poser(checkpoint['hidden'], checkpoint['layers']).to(device)
    model.load_state_dict(checkpoint['model'])
    return model.eval()


class OneEuro:
    """Causal low-pass filter whose cutoff can rise with speed."""

    def __init__(self, min_cutoff, beta, derivative_cutoff):
        self.min_cutoff, self.beta, self.a_d = min_cutoff, beta, self._alpha(derivative_cutoff)
        self.y = self.dy = None

    @staticmethod
    def _alpha(cutoff):
        """Return the smoothing factor of a cutoff frequency."""
        return 1.0 / (1.0 + HZ / (2.0 * np.pi * cutoff))

    def step(self, x):
        """Filter the next sample."""
        x = np.asarray(x, np.float64)
        if self.y is None:
            self.y, self.dy = x.copy(), np.zeros_like(x)
        else:
            self.dy = self.dy + self.a_d * ((x - self.y) * HZ - self.dy)
            self.y = self.y + self._alpha(self.min_cutoff + self.beta * np.abs(self.dy)) * (x - self.y)
        return self.y.copy()
