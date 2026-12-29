"""
Rotations and the SMPL body used by every part of AnchorPoser.

1. Convert between quaternions (x, y, z, w), matrices, rotation vectors and 6D rotations.
2. Load the male and female SMPL bodies.
3. Turn a measured height into a body shape, so no camera is needed at run time.
4. Place the six tags on the body and compute joints and vertices of a pose.
"""

from functools import lru_cache

import numpy as np
import smplx
import torch
import torch.nn.functional as F

from anchor_param import CHECKPOINT_DIR, GENDERS, N_TAGS, SEGMENTS, TAGS

SMPL_DIR = CHECKPOINT_DIR / 'smpl'


def skew(v):
    """Return the cross-product matrix of a vector."""
    z = torch.zeros_like(v[..., 0])
    return torch.stack([
        torch.stack([z, -v[..., 2], v[..., 1]], -1),
        torch.stack([v[..., 2], z, -v[..., 0]], -1),
        torch.stack([-v[..., 1], v[..., 0], z], -1)
    ], -2)


def quat_to_mat(q):
    """(..., 4) -> (..., 3, 3)."""
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    ], -2)


def mat_to_quat(m):
    """(..., 3, 3) -> (..., 4) with w >= 0, using the largest of the four possible divisors."""
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    choice = torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], tr], -1).argmax(-1)
    options = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        q = torch.empty(*m.shape[:-2], 4, dtype=m.dtype, device=m.device)
        q[..., i] = 1 - tr + 2 * m[..., i, i]
        q[..., j] = m[..., j, i] + m[..., i, j]
        q[..., k] = m[..., k, i] + m[..., i, k]
        q[..., 3] = m[..., k, j] - m[..., j, k]
        options.append(q)
    options.append(
        torch.stack([m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1], 1 + tr],
                    -1))
    q = torch.gather(torch.stack(options, -2), -2, choice[..., None, None].expand(*choice.shape, 1, 4))[..., 0, :]
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp(min=1e-12)
    return torch.where(q[..., 3:4] < 0, -q, q)


def mat_to_rotvec(R):
    """(..., 3, 3) -> (..., 3) with an angle in [0, pi]; differentiable."""
    q = mat_to_quat(R)
    v, w = q[..., :3], q[..., 3]
    s = torch.linalg.norm(v, dim=-1)
    angle = 2 * torch.atan2(s, w)
    small = angle < 1e-3
    a2 = angle * angle
    scale = torch.where(small, 2 + a2 / 12 + 7 * a2 * a2 / 2880,
                        angle / torch.where(small, torch.ones_like(s), torch.sin(angle / 2)))
    return v * scale[..., None]


def rotvec_to_mat(v):
    """Convert rotation vectors (..., 3) to matrices (Rodrigues)."""
    th2 = (v * v).sum(-1)
    th = torch.sqrt(th2.clamp(min=1e-18))
    small = th < 1e-6
    safe = torch.where(small, torch.ones_like(th), th)
    a = torch.where(small, 1 - th2 / 6, torch.sin(safe) / safe)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(safe)) / (safe * safe))
    K = skew(v)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand(*v.shape[:-1], 3, 3)
    return eye + a[..., None, None] * K + b[..., None, None] * (K @ K)


def rot6d_to_mat(d6):
    """(..., 6) -> (..., 3, 3) by Gram-Schmidt (Zhou et al., CVPR 2019)."""
    a1, a2 = d6[..., 0:3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    return torch.stack([b1, b2, torch.cross(b1, b2, dim=-1)], -1)


def random_rotations(n, device):
    """Draw n uniformly random rotations."""
    q = torch.randn(n, 4, device=device)
    return quat_to_mat(q / torch.linalg.norm(q, dim=-1, keepdim=True))


def global_rotations(R_local, parents):
    """Convert local joint rotations (..., J, 3, 3), root first, to global ones."""
    out = [R_local[..., 0, :, :]]
    for j in range(1, len(parents)):
        out.append(out[parents[j]] @ R_local[..., j, :, :])
    return torch.stack(out, -3)


def joint_positions(rotations, rest, root, parents):
    """Joints (T, J, 3) from global rotations (T, J, 3, 3), rest joints (J, 3) and the root (T, 3)."""
    out = [root]
    for j in range(1, len(parents)):
        p = parents[j]
        out.append(out[p] + rotations[:, p] @ (rest[j] - rest[p]))
    return torch.stack(out, 1)


def rot_z(yaw):
    """Rotation about the vertical by one angle (rad)."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def mat_to_6d(R):
    """Return the first two columns of a rotation as 6 values (numpy or torch)."""
    return R[..., :, :2].swapaxes(-1, -2).reshape(*R.shape[:-2], 6)


def mat_from_6d(d6):
    """Convert 6D rotations to matrices (numpy)."""
    a, b = d6[..., :3], d6[..., 3:6]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True).clip(min=1e-8)
    y = b - (x * b).sum(-1, keepdims=True) * x
    y = y / np.linalg.norm(y, axis=-1, keepdims=True).clip(min=1e-8)
    return np.stack([x, y, np.cross(x, y)], -1)


def rotate_6d(R, d6):
    """R @ M for rotations M stored as 6D."""
    return (d6.reshape(*d6.shape[:-1], 2, 3) @ R.T).reshape(d6.shape)


@lru_cache(maxsize=2)
def _smpl(gender):
    """Load the SMPL body of one gender."""
    if gender not in GENDERS:
        raise ValueError(f"gender must be male or female, not {gender!r}")
    return smplx.SMPL(str(SMPL_DIR), gender=gender)


@lru_cache(maxsize=2)
def rest_joint_regression(gender):
    """Zero-pose joints as a linear function of the shape: J = J0 (24, 3) + Jdirs (24, 3, 10) @ betas."""
    m = _smpl(gender)
    Jr = (m.J_regressor.to_dense() if m.J_regressor.is_sparse else m.J_regressor).double().numpy()[:24]
    V0, Vdirs = rest_mesh(gender)
    return Jr @ V0, np.einsum('jv,vcb->jcb', Jr, Vdirs)


@lru_cache(maxsize=2)
def rest_mesh(gender):
    """Zero-pose vertices: V = V0 (V, 3) + Vdirs (V, 3, 10) @ betas. SMPL is y-up here."""
    m = _smpl(gender)
    return m.v_template.double().numpy(), m.shapedirs[..., :10].double().numpy()


def standing_height(betas, gender):
    """Return the height (m) of a body shape standing upright."""
    V0, Vdirs = rest_mesh(gender)
    y = V0[:, 1] + Vdirs[:, 1] @ np.asarray(betas, np.float64)
    return float(y.max() - y.min())


def fit_height(V0, Vdirs, height_m, iters=10):
    """Return the smallest shape vector whose standing height equals the measured height.

    The height is linear in the shape while the top and bottom vertices stay the same, so each step solves it exactly.
    """
    b = np.zeros(10)
    for _ in range(iters):
        y = V0[:, 1] + Vdirs[:, 1] @ b
        top, low = int(np.argmax(y)), int(np.argmin(y))
        g = Vdirs[top, 1] - Vdirs[low, 1]
        new = g * (height_m - (V0[top, 1] - V0[low, 1])) / (g @ g)
        if np.allclose(new, b, atol=1e-9):
            break
        b = new
    return b.astype(np.float32)


@lru_cache(maxsize=4096)
def betas_from_height(height_m, gender):
    """Return the body shape used at run time."""
    return fit_height(*rest_mesh(gender), round(height_m, 4))


@lru_cache(maxsize=4096)
def tag_sites(height_m, gender):
    """Return where the tags sit on a person of this height.

    The result is the fraction along the segment (6,) and the offset in the segment's frame (6, 3), from the way the
    tags are worn. Head: middle of the forehead. Wrists: like a watch. Belly: the navel. Knees: front of the shin, 20 %
    down. The tags stand 1.5 to 2 cm off the skin.
    """
    b = betas_from_height(height_m, gender).astype(np.float64)
    V0, Vdirs = rest_mesh(gender)
    J0, Jdirs = rest_joint_regression(gender)
    V, J = V0 + Vdirs @ b, (J0 + Jdirs @ b)[:22]
    part = _smpl(gender).lbs_weights.argmax(1).numpy()  # the joint that moves each vertex most

    def along(a, c):
        axis = J[c] - J[a]
        return ((V - J[a]) @ axis) / (axis @ axis)

    def site(name, v):
        a, c = SEGMENTS[name]
        if a == c:
            return 0.0, v - J[a]
        axis = J[c] - J[a]
        u = axis / np.linalg.norm(axis)
        q = v - J[a]
        t = q @ u
        return float(t / np.linalg.norm(axis)), q - t * u

    out = {}
    top = V[part == 15][:, 1].max()
    y = J[15, 1] + 0.75 * (top - J[15, 1])
    c = np.where((part == 15) & (np.abs(V[:, 1] - y) < 0.01))[0]
    out['head'] = site('head', V[c[np.argmax(V[c, 2])]] + [0, 0, 0.015])
    for name in ('right_wrist', 'left_wrist'):
        a, h = SEGMENTS[name]
        c = np.where(np.isin(part, (a, h)) & (np.abs(along(a, h) - 0.95) < 0.03))[0]
        out[name] = site(name, V[c[np.argmax(V[c, 1])]] + [0, 0.02, 0])
    c = np.where((np.abs(V[:, 0]) < 0.02) & (np.abs(V[:, 1] - J[3, 1]) < 0.01) & (V[:, 2] > J[3, 2]))[0]
    out['belly'] = site('belly', V[c[np.argmax(V[c, 2])]] + [0, 0, 0.02])
    for name in ('right_knee', 'left_knee'):
        a, h = SEGMENTS[name]
        c = np.where((part == a) & (np.abs(along(a, h) - 0.2) < 0.03))[0]
        out[name] = site(name, V[c[np.argmax(V[c, 2])]] + [0, 0, 0.02])
    return np.array([out[t][0] for t in TAGS]), np.stack([out[t][1] for t in TAGS])


def site_positions(joints, rotations, frac, offset):
    """Return tag positions (T, 6, 3) from joints (T, 22, 3), global rotations (T, 22, 3, 3) and the tag sites."""
    a, c = [SEGMENTS[t][0] for t in TAGS], [SEGMENTS[t][1] for t in TAGS]
    out = [
        joints[:, a[k]] + frac[k] * (joints[:, c[k]] - joints[:, a[k]]) + rotations[:, a[k]] @ offset[k]
        for k in range(N_TAGS)
    ]
    return np.stack(out, 1) if isinstance(joints, np.ndarray) else torch.stack(out, 1)


class ForwardKinematics:
    """Mesh and joints of a batch of poses, each with its own shape and gender."""

    def __init__(self, device):
        self.layers = [smplx.SMPLLayer(str(SMPL_DIR), gender=g).to(device) for g in GENDERS]

    def body(self, rot6d, root, betas, gender):
        """Return vertices (M, V, 3) and joints (M, 22, 3).

        rot6d (M, 144), root (M, 3) = pelvis position, betas (M, 10), gender (M,) = codes 0 and 1. One
        shape and gender can also stand for all poses.
        """
        R = rot6d_to_mat(rot6d.view(-1, 24, 6))
        betas = torch.as_tensor(betas, device=R.device).expand(len(R), -1)
        gender = torch.as_tensor(gender, device=R.device).long().expand(len(R))
        V = J = None
        for k in torch.unique(gender).tolist():
            m = gender == k
            out = self.layers[k](betas=betas[m],
                                 global_orient=R[m, :1],
                                 body_pose=R[m, 1:24],
                                 transl=torch.zeros_like(root[m]))
            if V is None:
                V, J = R.new_zeros((len(R), ) + tuple(out.vertices.shape[1:])), R.new_zeros((len(R), 22, 3))
            V[m], J[m] = out.vertices, out.joints[:, :22]
        shift = (root - J[:, 0])[:, None]
        return V + shift, J + shift

    def joints(self, rot6d, root, betas, gender):
        """Return the joints (M, 22, 3) only."""
        return self.body(rot6d, root, betas, gender)[1]
