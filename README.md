# echobubbles (gpububbles)

Real time microbubble localization on the GPU from raw ultrasound channel data

Requires Linux or WSL2 with an NVIDIA GPU (tested on a laptop RTX 5060). Developed on Python 3.14 w/ a CUDA13 driver.

## Setup

```bash
git clone https://github.com/sharsharshar/echobubbles.git && cd echobubbles
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install cupy-cuda13x==14.2.0 triton==3.8.0 numpy scipy h5py matplotlib
pip install git+https://github.com/alephneuro/microbubbles
```

The `.venv` comes to ~5.9GB

## Run

Needs `sample_ultratrace.h5`, the public sample recording from [ultratrace-ulm](https://github.com/alephneuro/microbubbles) (about 96 GB), in the repo root.

```bash
ln -s /path/to/sample_ultratrace.h5 . # if you have the file already
ultratrace-ulm download --output sample_ultratrace.h5 # run if you don't
python check_pipeline.py 3d
```

Takes acquisition 0 frame by frame and prints time per stage, ms per frame and frames per second. 

`Pipeline.step` in `pipeline.py` takes one frame as `(4 angles, 8 rows, 134 elements, 120 samples)` complex64
and returns `(N, 3)` positions in mm.
