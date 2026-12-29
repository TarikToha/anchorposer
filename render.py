"""
This script turns the poses saved by inference.py into avatar videos:

1. Avatar from height and gender
2. Room scene
3. Renderer

More concretely, for each session it:

1. Reads the pose from results/<session>.npz, or from results/<split> with --split.
2. Builds an SMPL-X body from the height and gender of the person, with a generic texture or as a clothed avatar.
3. Moves the body with the pose and places it in the room.
4. Draws the body and the room from the session's camera with gsplat. Without a room scan the background is white.
5. Saves the video next to the pose.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from anchor_param import *
from utility.sensor import load_rooms, session_names

try:
    import imageio_ffmpeg
    from gsplat import rasterization

    from utility.avatar import Avatar, ClothedAvatar, avatar_files, load_scene
except ImportError as error:
    sys.exit(f'{error}. Install the packages for render.py, see "Setup" in the README.')


def load_jobs(split):
    """Collect what each session needs and stop if something is missing."""
    jobs, missing = [], []
    for name in session_names(split):
        with open(DATASET_DIR / 'sessions' / name / 'session.json') as f:
            info = json.load(f)
        pose = Path('results') / (split or '') / f'{name}.npz'
        if not pose.exists():
            missing.append(f'{pose}: run inference.py first')
        if 'camera' not in info:
            missing.append(f'{name}/session.json: no "camera", see the class Camera in render.py')
        files = avatar_files(info['gender'], avatar_file(info))
        source = 'see the README' if 'avatar' in info else 'from the SMPL-X website (textures: Blender add-on)'
        missing += [f'{p}: {source}' for p in files if not p.exists()]
        jobs.append((name, info, pose))

    if missing:
        sys.exit('render.py needs these files:\n' + '\n'.join(dict.fromkeys(missing)))
    if not jobs:
        sys.exit('No sessions found in the dataset folder')
    return jobs


def scene_file(info):
    """Return the room scan of a session. An optional "scene" in session.json shows the avatar in another room."""
    return DATASET_DIR / 'scenes' / f"{info.get('scene', info['room'])}.ply"


def avatar_file(info):
    """Return the clothed avatar named by an optional "avatar" in session.json. None means the generic one."""
    return DATASET_DIR / 'avatars' / f"{info['avatar']}.npz" if 'avatar' in info else None


class Camera:
    """A fixed camera in the room, from "camera" in session.json: width, height, fx and fy in pixels, position_m and
    rotation (3 x 3), whose columns point right, down and forward."""

    def __init__(self, info, device):
        rotation, position = np.array(info['rotation'], float), np.array(info['position_m'], float)
        self.width, self.height = info['width'], info['height']
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = rotation.T, -rotation.T @ position
        K = [[info['fx'], 0, self.width / 2], [0, info['fy'], self.height / 2], [0, 0, 1]]
        self.view, self.K = (torch.tensor(x, device=device).float()[None] for x in (view, np.array(K, float)))
        self.position = torch.tensor(position, device=device).float()
        self.forward = torch.tensor(rotation[:, 2], device=device).float()


def light_direction(camera, room):
    """Return the direction of the light, which comes from above on the camera's side of the anchors."""
    side = camera.position[:2].cpu().numpy() - room.anchors.mean(0)[:2]
    side = side / max(np.linalg.norm(side), 1e-9)
    light = np.array([0.6 * side[0], 0.6 * side[1], 1.0])
    return torch.tensor(light / np.linalg.norm(light)).to(camera.position)


def draw(gaussians, camera):
    """Draw Gaussians on a white background and return an RGB image (H, W, 3)."""
    centers, quats, scales, opacity, color = gaussians
    image, alpha, _ = rasterization(centers, quats, scales, opacity, color, camera.view, camera.K, camera.width,
                                    camera.height)
    image = image[0] + 1 - alpha[0]
    return (image.clamp(0, 1) * 255).byte().cpu().numpy()


def render_session(path, pose, avatar, scene, camera, light):
    """Draw every tick of a session and write the video. Return the number of frames."""
    rotations = torch.tensor(pose['rotations_6d']).to(light)
    root = torch.tensor(pose['root_m']).to(light)
    writer = imageio_ffmpeg.write_frames(str(path), (camera.width, camera.height), fps=HZ, codec='libx264',
                                         quality=None, macro_block_size=2, output_params=['-crf', '20'])
    writer.send(None)

    for start in range(0, len(root), 64):
        for pose_state in avatar.pose(rotations[start:start + 64], root[start:start + 64]):
            gaussians = avatar.gaussians(pose_state, camera.position, light)
            if scene is not None:
                gaussians = [torch.cat(pair) for pair in zip(gaussians, scene)]
            writer.send(draw(gaussians, camera))
    writer.close()
    return len(root)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description='Draw avatar videos of the poses saved by inference.py.')
    parser.add_argument('--split', help='only the sessions of this split in splits.json (default: all sessions)')
    split = parser.parse_args().split

    jobs, rooms = load_jobs(split), load_rooms()
    if not torch.cuda.is_available():
        sys.exit('render.py needs an NVIDIA GPU, because gsplat draws only with CUDA')
    device = torch.device('cuda')

    for scene_path in sorted({scene_file(info) for _, info, _ in jobs}):
        if not scene_path.exists():
            print(f'No room scan scenes/{scene_path.name}: its videos get a white background')

    avatars = {}
    for name, info, pose_path in jobs:
        look, person = avatar_file(info), (info['gender'], float(info['height_m']))
        if (look, person) not in avatars:
            avatars[look, person] = ClothedAvatar(look, *person, device) if look else Avatar(*person, device)

        camera = Camera(info['camera'], device)
        scene_path = scene_file(info)
        scene = load_scene(scene_path, camera.position, camera.forward, device) if scene_path.exists() else None

        start = time.perf_counter()
        path = pose_path.with_suffix('.mp4')
        frames = render_session(path, np.load(pose_path), avatars[look, person], scene, camera,
                                light_direction(camera, rooms[info['room']]))
        ms = 1000 * (time.perf_counter() - start) / max(frames, 1)
        print(f'{path}: {frames} frames, {ms:.1f} ms per frame', flush=True)


if __name__ == '__main__':
    main()
