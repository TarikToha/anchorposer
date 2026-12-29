"""
Shared names, sizes and settings of AnchorPoser.

1. Folders of the dataset and the checkpoints.
2. Tags, anchors, body joints and the layout of a pose row.
3. Training and filter settings of the paper.
"""

import os
from pathlib import Path

import numpy as np

# Folders; the two environment variables move them out of the repository.
DATASET_DIR = Path(os.environ.get('ANCHORPOSER_DATASET', 'dataset'))
CHECKPOINT_DIR = Path(os.environ.get('ANCHORPOSER_CHECKPOINTS', 'checkpoints'))

# Sensors
TAGS = ['head', 'right_wrist', 'left_wrist', 'belly', 'right_knee', 'left_knee']
N_TAGS, N_ANCHORS = 6, 4
BELLY = TAGS.index('belly')
HZ = 30.0  # everything runs on a 30 Hz grid; one step of it is a tick
TICK_S = 1.0 / HZ
G = 9.80665
RANGE_MAX_M = 15.0  # longer ranges are faults
UWB_MAX_AGE_S = 0.3  # a range report is used for at most this long
DISPLACEMENT_TICKS = 15  # 0.5 s window of the integrated displacement

# SMPL body: 22 joints (pelvis to wrists) are predicted, the two hand joints stay at the identity.
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
PARENTS_24 = PARENTS + [20, 21]
GENDERS = ['male', 'female']  # codes 0 and 1
FEET = [7, 8, 10, 11]  # left ankle, right ankle, left toe, right toe: the order of the contacts

# Body segment (joint a, joint b) that carries each tag. The rotation of joint a moves the tag.
SEGMENTS = {
    'head': (15, 15), 'right_wrist': (19, 21), 'left_wrist': (18, 20),
    'belly': (0, 3), 'right_knee': (5, 8), 'left_knee': (4, 7)
}
SEGMENT_JOINT = [SEGMENTS[tag][0] for tag in TAGS]

# A pose row has 151 values: 24 joint rotations as 6D (root global, the others local),
# the root position (m) and 4 foot contacts.
POSE_DIM = 151
ROT6D, ROOT, CONTACT = slice(0, 144), slice(144, 147), slice(147, 151)
BODY6D = slice(0, 132)  # the 22 predicted joints of ROT6D
IDENTITY_6D = np.array([1, 0, 0, 0, 1, 0], np.float32)

# Settings of the paper
DENOISER = {
    'hidden': 64, 'epochs': 60, 'steps': 100, 'batch': 32, 'window': 600, 'warmup': 120,
    'lr': 1e-3, 'weight_decay': 1e-4, 'seed': 0
}
POSER = {
    'hidden': 512, 'layers': 2, 'steps': 20000, 'batch': 16, 'window': 200, 'warmup_steps': 500,
    'lr': 2e-4, 'weight_decay': 0.01, 'tag_drop': 0.1, 'body_ticks': 16, 'eval_every': 2000,
    'workers': 8, 'seed': 0
}
ONE_EURO = {'min_cutoff': 4.0, 'beta': 0.0, 'derivative_cutoff': 1.0}
LOSS_WEIGHTS = {
    'rotation': 1.0, 'root': 5.0, 'velocity': 5.0, 'heading': 0.5, 'contact': 0.5, 'joints': 1.0,
    'penetration': 0.5, 'floating': 0.1, 'skating': 0.05, 'jerk': 0.002
}

# Pretraining on AMASS
AMASS_CLIP_S = 12.0
AMASS_HELD_OUT = ['BMLmovi']  # everyday actions, kept out of the pretraining

# Avatar video (render.py)
AVATAR = {'gaussians_per_face': 4, 'overlap': 1.2, 'thickness_m': 0.001, 'opacity': 0.99}
SHADING = {'ambient': 0.55, 'diffuse': 0.60, 'specular': 0.05, 'shininess': 24.0, 'occlusion': 0.6}
OCCLUSION = {'directions': 128, 'pixels': 512, 'points_per_face': 32, 'tolerance_m': 0.01}
SCENE_NEAR_M = 0.5  # parts of the scene closer to the camera are not drawn
