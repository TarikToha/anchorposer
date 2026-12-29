# AnchorPoser: Real-Time Avatar Video from Noisy Wearables via Physics-Grounded Denoising and Room-Anchored Pose

---

This repository contains the official code for the paper "[AnchorPoser: Real-Time Avatar Video from Noisy Wearables via
Physics-Grounded Denoising and Room-Anchored Pose](https://arxiv.org/abs/2612.15958)." It predicts the full-body pose
and the position in the room from six body-worn IMU and UWB tags and four fixed anchors, and draws an avatar video.

## Setup

**0. Requirements:** Python 3.10, NVIDIA GPU with 16 GB of memory, CUDA toolkit 12.8 or newer, C++ compiler.

**1. Install Environment:**

```bash
conda create -n anchorposer python=3.10 -y
conda activate anchorposer
pip install -r requirements.txt
pip install --no-build-isolation chumpy==0.70
pip install gsplat==1.5.3 imageio-ffmpeg==0.6.0
```

**2. Download Dataset:**

Download the four sample sessions of the W2V dataset:

```bash
pip install -U huggingface_hub
hf download ttoha12/AnchorPoser --repo-type dataset --local-dir dataset
```

```text
dataset
├── rooms.json                          # Room size and anchor positions
├── sensor_noise.json                   # Noise settings of the simulated tags
├── scenes/{lab1,lab2,bedroom}.ply      # Room scans as 3D Gaussians
├── avatars/<name>.npz                  # Clothed avatars as 3D Gaussians
└── sessions/<session_id>
    ├── session.json                    # Room, person, avatar, calibration and camera
    ├── reference.npz                   # Reference pose
    ├── tags/<tag>_imu.csv              # IMU readings
    └── tags/<tag>_uwb.csv              # Ranges to the anchors
```

**3. Download Checkpoints:**

Download the checkpoints:

```bash
hf download ttoha12/AnchorPoser denoiser.pt poser.pt --local-dir checkpoints
```

Download the body models and save them in `checkpoints`:

- [SMPL](https://smpl.is.tue.mpg.de) 1.0.0 as `smpl/SMPL_MALE.pkl` and `smpl/SMPL_FEMALE.pkl`.
- [SMPL-X](https://smpl-x.is.tue.mpg.de) as `smplx/SMPLX_MALE.npz` and `smplx/SMPLX_FEMALE.npz`.

## Usage

Run all commands from the repository root.

### Inference

```bash
python inference.py
python render.py
```

`inference.py` saves the poses and scores under `results`. `render.py` turns the poses into videos.

### Training

We will release the full W2V dataset soon.

To train the model on AMASS and the full W2V dataset, save the SMPL+H G files of [AMASS](https://amass.is.tue.mpg.de) as
`dataset/amass/smplh/<subset>/<subject>/*_poses.npz` and run:

```bash
python prepare_amass.py
python train.py
```

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@misc{toha2026anchorposerrealtimeavatarvideo,
      title={AnchorPoser: Real-Time Avatar Video from Noisy Wearables via Physics-Grounded Denoising and Room-Anchored Pose},
      author={Tarik Reza Toha and Gengwei Zhang and Zhenyu Wang and Tianlong Chen and Shahriar Nirjon},
      year={2026},
      eprint={2612.15958},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.15958},
}
```

## Acknowledgements

We would like to thank the following projects for their great work that inspired us:
[COLMAP](https://github.com/colmap/colmap), [gsplat](https://github.com/nerfstudio-project/gsplat),
[GVHMR](https://github.com/zju3dv/GVHMR), [LHM](https://github.com/aigc3d/LHM), and
[VGGT-X](https://github.com/Linketic/VGGT-X).

## Contact

For any questions, please contact us at: [ttoha12@cs.unc.edu](mailto:ttoha12@cs.unc.edu)
