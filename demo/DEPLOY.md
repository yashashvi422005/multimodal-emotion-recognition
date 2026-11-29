# Running and deploying this demo

## Run it locally right now

```bash
cd demo
python3 -m venv .venv_demo && source .venv_demo/bin/activate
pip install -r requirements.txt
mkdir -p models
ln -sf ../../models/face_resnet18_aug_all/resnet18_aug_all_seed0.pt models/resnet18_aug_all_seed0.pt
ln -sf ../../models/wavlm/wavlm_base_plus_seed0.pt models/wavlm_base_plus_seed0.pt
ln -sf ../../models/mediapipe/face_landmarker.task models/face_landmarker.task
python3 app.py
```

Then open <http://127.0.0.1:7860> in a browser. First boot takes a few seconds while
WavLM's config loads and both checkpoints load into memory.

## Deploying to a Hugging Face Space

Deployment needs your Hugging Face account — creating a Gradio Space on free
`cpu-basic` hardware requires a **PRO subscription** (confirmed via a 402 Payment
Required response when attempting this from this session). Once that's sorted, these
are the exact steps.

### 1. One-time setup

```bash
cd demo
python3 -m venv .venv_demo && source .venv_demo/bin/activate
pip install -r requirements.txt huggingface_hub
hf auth login   # if not already logged in (huggingface-cli login on older versions)
```

### 2. Create the Space

Pick a Space name and your HF username, then:

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(
    repo_id='<your-username>/<space-name>',
    repo_type='space',
    space_sdk='gradio',
    exist_ok=True,
)
print('Space created.')
"
```

### 3. Upload the code (app.py, requirements.txt, README.md, the vendored fer/ package)

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    repo_id='<your-username>/<space-name>',
    repo_type='space',
    folder_path='.',
    allow_patterns=['app.py', 'requirements.txt', 'README.md', 'fer/*.py'],
)
print('Code uploaded.')
"
```

### 4. Upload the model checkpoints (seed 0 only, ~405MB total)

These are *not* committed to GitHub (gitignored) and are not the same as the symlinks in
`demo/models/` used for local testing — point directly at the real files in the main
project's `models/` directory:

```bash
python3 -c "
from huggingface_hub import HfApi
api = HfApi()
repo_id = '<your-username>/<space-name>'
api.upload_file(repo_id=repo_id, repo_type='space',
    path_or_fileobj='../models/face_resnet18_aug_all/resnet18_aug_all_seed0.pt',
    path_in_repo='models/resnet18_aug_all_seed0.pt')
api.upload_file(repo_id=repo_id, repo_type='space',
    path_or_fileobj='../models/wavlm/wavlm_base_plus_seed0.pt',
    path_in_repo='models/wavlm_base_plus_seed0.pt')
api.upload_file(repo_id=repo_id, repo_type='space',
    path_or_fileobj='../models/mediapipe/face_landmarker.task',
    path_in_repo='models/face_landmarker.task')
print('Checkpoints uploaded.')
"
```

The Space will start building automatically after the last upload. Check build progress
and logs at `https://huggingface.co/spaces/<your-username>/<space-name>` (the "Logs" tab).
A first build typically takes a few minutes (installing `torch`/`transformers`/`mediapipe`).

### 5. After it's live

Once it builds successfully, the demo is at
`https://huggingface.co/spaces/<your-username>/<space-name>`. Tell me the URL and I'll add
a "Live demo" link to the main README, or add it yourself under "## Final test results"
or the "## About" section.

## Local testing already done (for reference)

- `python3 app.py` boots a working Gradio app (verified: page and `/config` both return
  HTTP 200; the real gradio/gradio_client version pinned in `requirements.txt`,
  `gradio==5.49.1`, was chosen specifically because `5.9.1` has a schema-introspection
  bug that 500s on this app's `gr.Label` outputs — confirmed and fixed during this
  session).
- Ran full predictions through the actual Gradio HTTP API (via `gradio_client`, not just
  direct function calls) against a synthetic test clip built from one cached TRAIN-actor
  frame (never a test actor, never committed or shipped): real face detected in 8/8
  sampled frames, mask occlusion at severity 0.9 applied and still detected (matching
  the project's documented near-100% detection rate for landmark-placed occlusions),
  calibrated probabilities summing to 1 for face/voice/fusion.
- Verified the abstention path (an all-noise clip with no face correctly triggers "no
  face detected" and a uniform distribution) and the missing-audio-track path (a
  video-only clip correctly disables the voice/fusion panels with a clear message).
- The temp file Gradio receives an upload as is deleted immediately after each
  prediction (`os.remove` in `app.py`'s `finally` block) — confirmed by the fact that
  reusing an already-processed file path on a second call correctly fails with
  `FileNotFoundError`.
