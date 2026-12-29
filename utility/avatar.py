"""
The avatar and the room of the videos, both made of 3D Gaussians.

1. Build an SMPL-X body from height and gender, with flat Gaussians on its triangles.
2. Color the Gaussians from a generic texture and find out how much the body hides them from the light around it.
3. Move the Gaussians with a pose and shade them.
4. Or load the Gaussians of a clothed person from a file and move them with the same body.
5. Load the Gaussians of a scanned room and compute their colors for one camera.
"""

from functools import lru_cache

import imageio_ffmpeg
import numpy as np
import smplx
import torch
import torch.nn.functional as F
from smplx.lbs import batch_rigid_transform

from anchor_param import *
from utility.body import fit_height, mat_to_quat, quat_to_mat, rot6d_to_mat

SMPLX_DIR = CHECKPOINT_DIR / 'smplx'
TEXTURE_DIR = CHECKPOINT_DIR / 'avatar'
TEXTURES = {'male': 'smplx_texture_m_alb.png', 'female': 'smplx_texture_f_alb.png'}
UV_FILE = 'smplx_uv_2023.npz'


def avatar_files(gender, path=None):
    """Return the files that an avatar needs: the generic one of a gender, or the clothed one saved in path."""
    look = [path] if path else [TEXTURE_DIR / TEXTURES[gender], TEXTURE_DIR / UV_FILE]
    return [SMPLX_DIR / f'SMPLX_{gender.upper()}.npz', *look]


def triangle_frames(corners):
    """Corners (..., 3, 3) -> rotations with columns tangent, bitangent and normal of each triangle, and its area."""
    e1, e2 = corners[..., 1, :] - corners[..., 0, :], corners[..., 2, :] - corners[..., 0, :]
    cross = torch.cross(e1, e2, dim=-1)
    normal, tangent = F.normalize(cross, dim=-1), F.normalize(e1, dim=-1)
    return torch.stack([tangent, torch.cross(normal, tangent, dim=-1), normal], -1), cross.norm(dim=-1) / 2


def read_image(path):
    """Read an image file as RGB values (H, W, 3)."""
    frames = imageio_ffmpeg.read_frames(str(path))
    width, height = next(frames)['size']
    return np.frombuffer(next(frames), np.uint8).reshape(height, width, 3)


def texture_colors(gender, face, bary):
    """Read the texture color (N, 3) of points given by their triangle and barycentric weights."""
    uv = np.load(TEXTURE_DIR / UV_FILE)['uv_coordinates'].reshape(-1, 3, 2)
    uv = np.einsum('nc,ncd->nd', bary, uv[face])
    image = read_image(TEXTURE_DIR / TEXTURES[gender])
    size = np.array([image.shape[1], image.shape[0]]) - 1
    column, row = np.rint(np.stack([uv[:, 0], 1 - uv[:, 1]], 1) * size).astype(int).clip(0, size).T
    return image[row, column] / 255.0


def light_directions(n):
    """Spread n directions evenly over the sphere (Fibonacci spiral)."""
    i = np.arange(n) + 0.5
    z, angle = 1 - 2 * i / n, np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], 1)


def open_share(corners, points, normals):
    """Return the share of the surrounding light (N,) that reaches each point: 1 if the body hides nothing.

    For every direction, a depth map of the body seen from there tells which points are in front.
    """
    pixels = OCCLUSION['pixels']
    weights = np.random.default_rng(1).dirichlet(np.ones(3), size=(len(corners), OCCLUSION['points_per_face']))
    surface = torch.einsum('fkc,fcd->fkd', torch.tensor(weights).to(corners), corners).reshape(-1, 3)
    center = corners.reshape(-1, 3).mean(0)
    half = 1.05 * (corners.reshape(-1, 3) - center).norm(dim=1).max()
    light, total = torch.zeros(len(points)).to(corners), torch.zeros(len(points)).to(corners)

    for d in light_directions(OCCLUSION['directions']):
        u = np.cross(d, [0, 0, 1] if abs(d[2]) < 0.9 else [1, 0, 0])
        u = u / np.linalg.norm(u)
        axes = torch.tensor(np.stack([u, np.cross(d, u), -d], 1)).to(corners)

        def project(x):
            x = (x - center) @ axes
            cell = ((x[:, :2] / half + 1) / 2 * pixels).long().clamp(0, pixels - 1)
            return cell[:, 0] * pixels + cell[:, 1], x[:, 2]

        cell, depth = project(surface)
        nearest = torch.full((pixels**2, ), float('inf')).to(corners).scatter_reduce(0, cell, depth, 'amin')
        cell, depth = project(points)
        weight = (normals @ -axes[:, 2]).clamp(min=0)
        light += weight * (depth <= nearest[cell] + OCCLUSION['tolerance_m'])
        total += weight
    return light / total.clamp(min=1e-9)


class Body:
    """The SMPL-X body of one person at rest."""

    def __init__(self, gender, height_m, device):
        self.body = smplx.SMPLXLayer(str(SMPLX_DIR), gender=gender, num_betas=10, num_expression_coeffs=10).to(device)
        V0, Vdirs = self.body.v_template.double(), self.body.shapedirs[..., :10].double()
        betas = fit_height(V0.cpu().numpy(), Vdirs.cpu().numpy(), height_m)
        self.betas = torch.tensor(betas, device=device)[None]
        self.rest = V0 + Vdirs @ self.betas[0].double()


class Avatar(Body):
    """The body of one person as Gaussians that follow the triangles of an SMPL-X mesh."""

    def __init__(self, gender, height_m, device):
        super().__init__(gender, height_m, device)
        self.faces = torch.tensor(self.body.faces.astype(np.int64), device=device)

        k = AVATAR['gaussians_per_face']
        bary = np.random.default_rng(0).dirichlet(np.ones(3) * 2, size=(len(self.faces), k)).reshape(-1, 3)
        face = np.repeat(np.arange(len(self.faces)), k)
        self.bary, self.face = torch.tensor(bary, device=device).float(), torch.tensor(face, device=device)
        self.color = torch.tensor(texture_colors(gender, face, bary), device=device).float()
        self.opacity = torch.full((len(face), ), AVATAR['opacity'], device=device)

        corners = self.rest[self.faces].float()
        frames, area = triangle_frames(corners)
        radius = AVATAR['overlap'] * torch.sqrt(area / np.pi / k)[self.face]
        self.scales = torch.stack([radius, radius, torch.full_like(radius, AVATAR['thickness_m'])], 1)
        share = open_share(corners, self.points(corners), frames[self.face, :, 2])
        self.occlusion = 1 - SHADING['occlusion'] * (1 - share[:, None])

    def points(self, corners):
        """Return the centers of the Gaussians on the triangles."""
        return (self.bary[..., None] * corners[self.face]).sum(1)

    def pose(self, rotations_6d, root):
        """Pose the mesh: (T, 22, 6) and pelvis positions (T, 3) -> (T, V, 3). Hands, jaw and eyes stay at rest."""
        R = rot6d_to_mat(rotations_6d)
        out = self.body(betas=self.betas.expand(len(R), -1), global_orient=R[:, :1], body_pose=R[:, 1:])
        return out.vertices + (root - out.joints[:, 0])[:, None]

    def gaussians(self, vertices, camera_position, light):
        """Return centers, quaternions (w, x, y, z), scales, opacities and shaded colors for one posed mesh (V, 3)."""
        corners = vertices[self.faces]
        frames, _ = triangle_frames(corners)
        centers, normals = self.points(corners), frames[self.face, :, 2]
        quats = mat_to_quat(frames)[self.face][:, [3, 0, 1, 2]]
        return centers, quats, self.scales, self.opacity, self.shade(centers, normals, camera_position, light)

    def shade(self, centers, normals, camera_position, light):
        """Shade with ambient, diffuse and a little specular light (Blinn-Phong) from one distant light."""
        view = F.normalize(camera_position - centers, dim=1)
        half = F.normalize(light + view, dim=1)
        diffuse = (normals @ light).clamp(min=0)[:, None]
        specular = (normals * half).sum(1, keepdim=True).clamp(min=0)**SHADING['shininess']
        color = self.color * (SHADING['ambient'] * self.occlusion + SHADING['diffuse'] * diffuse)
        return (color + SHADING['specular'] * specular * self.occlusion).clamp(0, 1)


class ClothedAvatar(Body):
    """Gaussians of a clothed person, moved by the joints of an SMPL-X body.

    The file says how far each Gaussian is from an SMPL-X vertex. The body itself comes from the SMPL-X model.
    """

    def __init__(self, path, gender, height_m, device):
        super().__init__(gender, height_m, device)
        data = {k: torch.tensor(v, device=device) for k, v in np.load(path).items()}
        self.rotation, self.scales = data['rotation_wxyz'], data['scales_m']
        self.opacity, self.color = data['opacity'], data['color']
        self.centers = self.rest.float()[data['vertex']] + data['offset_m']
        self.joints = self.body.J_regressor @ self.rest.float()

        self.weights = self.body.lbs_weights[data['vertex']]
        if 'skirt' in data:  # a long skirt follows the hips, otherwise it splits between the legs
            hips = torch.zeros(self.weights.shape[1], device=device)
            hips[:3] = torch.tensor([0.5, 0.25, 0.25])  # pelvis, left hip, right hip
            self.weights = torch.lerp(self.weights, hips, data['skirt'][:, None])

    def pose(self, rotations_6d, root):
        """Pose the joints: (T, 22, 6) and pelvis positions (T, 3) -> transforms (T, 55, 4, 4). Hands stay at rest."""
        n = len(rotations_6d)
        R = torch.eye(3, device=root.device).repeat(n, len(self.joints), 1, 1)
        R[:, :22] = rot6d_to_mat(rotations_6d)
        transforms = batch_rigid_transform(R, self.joints.expand(n, -1, -1), self.body.parents)[1]
        transforms[:, :, :3, 3] += (root - self.joints[0])[:, None]
        return transforms

    def gaussians(self, transforms, camera_position, light):
        """Return the Gaussians of one pose (see Avatar.gaussians). Their colors already contain the light."""
        moved = torch.einsum('nj,jab->nab', self.weights, transforms)
        centers = (moved[:, :3, :3] @ self.centers[..., None])[..., 0] + moved[:, :3, 3]
        turn = moved[:, :3, :3] @ quat_to_mat(self.rotation[:, [1, 2, 3, 0]])
        return centers, mat_to_quat(turn)[:, [3, 0, 1, 2]], self.scales, self.opacity, self.color


def harmonics(d):
    """Real spherical harmonics up to degree 3 of unit directions (N, 3) -> (N, 16), in the order of 3DGS files."""
    x, y, z = d.unbind(1)
    return torch.stack([
        torch.full_like(x, 0.28209479), -0.48860251 * y, 0.48860251 * z, -0.48860251 * x,
        1.09254843 * x * y, -1.09254843 * y * z, 0.31539157 * (3 * z * z - 1), -1.09254843 * x * z,
        0.54627422 * (x * x - y * y), -0.59004359 * y * (3 * x * x - y * y), 2.89061144 * x * y * z,
        -0.45704580 * y * (5 * z * z - 1), 0.37317633 * z * (5 * z * z - 3), -0.45704580 * x * (5 * z * z - 1),
        1.44530572 * z * (x * x - y * y), -0.59004359 * x * (x * x - 3 * y * y)
    ], 1)


@lru_cache(maxsize=1)  # sessions usually share a room
def read_ply(path):
    """Read the vertices of a binary 3DGS file as a structured array."""
    with open(path, 'rb') as f:
        header = f.read(10000).split(b'end_header\n')[0]
        lines = header.decode('ascii', 'replace').splitlines()
        names = [line.split()[-1] for line in lines if line.startswith('property float ')]
        count = [int(line.split()[-1]) for line in lines if line.startswith('element vertex ')]
        if 'format binary_little_endian 1.0' not in lines or len(count) != 1 or len(names) != header.count(b'property'):
            raise ValueError(f'{path} is not a binary 3DGS file with float properties')
        f.seek(len(header) + len(b'end_header\n'))
        return np.fromfile(f, np.dtype([(name, '<f4') for name in names]), count[0])


def load_scene(path, position, forward, device):
    """Load a room scan as Gaussians (see Avatar.gaussians), with the colors seen from the camera."""
    ply = read_ply(path)

    def columns(*names):
        return torch.tensor(np.stack([ply[n] for n in names], 1), device=device)

    centers = columns('x', 'y', 'z')
    keep = (centers - position) @ forward >= SCENE_NEAR_M
    quats = F.normalize(columns('rot_0', 'rot_1', 'rot_2', 'rot_3'), dim=1)
    scales = torch.exp(columns('scale_0', 'scale_1', 'scale_2'))
    opacity = torch.sigmoid(columns('opacity'))[:, 0]
    first = columns('f_dc_0', 'f_dc_1', 'f_dc_2')[:, None]
    rest = columns(*[f'f_rest_{i}' for i in range(45)]).reshape(-1, 3, 15).transpose(1, 2)
    basis = harmonics(F.normalize(centers - position, dim=1))
    color = (torch.cat([first, rest], 1) * basis[..., None]).sum(1) + 0.5
    return tuple(x[keep] for x in (centers, quats, scales, opacity, color.clamp(0, 1)))
