"""Public research demo for the fer-project multimodal emotion-recognition
pipeline (see the GitHub repo and technical report linked in the About
section below). Runs the exact occlusion code, face model (aug_all,
seed 0), audio model (WavLM, seed 0), and fixed 50/50 fusion rule used
in the project's frozen test-set evaluation -- no new training, nothing
here touches CREMA-D or the test set.

Privacy: uploaded/recorded clips are processed in memory for one
prediction only. The temporary file Gradio's components create to
receive your upload/recording is deleted immediately after processing,
and nothing is logged, stored, or reused. Flagging/caching, which could
otherwise save a copy of inputs, is explicitly disabled below.
"""

from __future__ import annotations

import os
import tempfile
import traceback
from pathlib import Path

import av
import gradio as gr
import numpy as np
import timm
import torch

from fer.calibration import apply_temperature
from fer.face_pipeline import FaceDetector, apply_occlusion, crop_face
from fer.wavlm_space import TARGET_SR, WavLMClassifier, get_feature_extractor, truncate_to_max_seconds

REPO_ROOT = Path(__file__).resolve().parent
MODEL_DIR = REPO_ROOT / "models"

CLASS_ORDER = ["anger", "disgust", "fear", "happy", "neutral", "sad"]
N_CLASSES = len(CLASS_ORDER)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
FRAMES_PER_CLIP = 8  # matches configs/face_model.yaml's occlusion_eval.frames_per_clip_eval

# Frozen, seed-0 temperatures fit once on the 15 validation actors (RESULTS.md,
# "Limitations, stated plainly" -- fitted temperatures). Never refit here.
FACE_TEMPERATURE = 1.1623   # face, aug_all, seed 0
WAVLM_TEMPERATURE = 1.2174  # WavLM, seed 0

OCCLUSION_CHOICES = ["none", "mask", "sunglasses", "hand_over_mouth", "patch"]
SEVERITY_CHOICES = ["0.3", "0.6", "0.9"]

DEVICE = torch.device("cpu")  # free Space: CPU only, by design

BANNER = (
    "### ⚠️ Research demo\n"
    "Trained on acted emotional speech from 91 actors (CREMA-D). Not validated on "
    "real-world or live input; expect errors. **Not for making decisions about people.**"
)

ABOUT = """
## About

This demo accompanies a research project asking whether a voice-based classifier can
compensate when a face is occluded, evaluated on a frozen, speaker-independent test set
of 12 actors the models never saw during training. On that test set, fixed 50/50 fusion
of the occlusion-trained face branch and a voice branch (WavLM) reached **0.778 macro-F1**
on clean faces, versus **0.705** for voice alone. All occlusions shown here (and used in
training/evaluation) are **synthetic** -- rendered digitally on detected face landmarks,
not real coverings. A secondary, development-data-only analysis found an observed
macro-F1 difference by actor age group (not tested on the frozen test set, and not
attributed to any cause) -- see the Model Card below for detail.

Emotion recognition is a regulated practice: under the EU AI Act (Article 5(1)(f)),
using AI to infer emotions in workplaces or educational institutions is prohibited,
with narrow exceptions for medical or safety purposes.

**Code**: [github.com/yashashvi422005/multimodal-emotion-recognition](https://github.com/yashashvi422005/multimodal-emotion-recognition)
**Technical report**: see `reports/technical_report/report.pdf` in the repo above.
"""

MODEL_CARD = """
## Model Card

**Task.** Six-way emotion classification (anger, disgust, fear, happy, neutral, sad)
from a short video clip, face and/or voice.

**Training data.** [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)
(Crowd-sourced Emotional Multimodal Actors Dataset): 7,438 clips, 91 actors reading
fixed sentences with a target emotion, speaker-independent split (64 train / 15
validation / 12 test actors). The face branch shown here (`aug_all`, seed 0) was
additionally trained with synthetic occlusions (mask, sunglasses, hand-over-mouth,
random patch) applied to a random half of training frames.

**Test results (frozen 12-actor test set, mean over 3 seeds; this demo runs seed 0 of
each model only):**

| | Test macro-F1 | 95% CI |
|---|---|---|
| WavLM (voice only) | 0.7049 | [0.6269, 0.7616] |
| Face (aug_all), clean | 0.6227 | [0.5207, 0.7143] |
| Fixed 50/50 fusion, clean | 0.7781 | [0.7071, 0.8400] |
| Fixed 50/50 fusion, pooled over 12 synthetic-occlusion conditions | 0.7424 | [0.6663, 0.8032] |

**Limitations.**
- All occlusions are synthetic (landmark-placed), not real coverings.
- CREMA-D is acted, scripted speech, not spontaneous emotional expression.
- The test set has only 12 actors; confidence intervals above are correspondingly wide.
- A demographic age difference was observed on *development (validation)* data only
  (single training seed, not the usual 3) and was never tested on the frozen test set
  or attributed to any cause -- see the technical report's Limitations section.
- This demo uses one seed of each model (seed 0), not the 3-seed mean reported above.
- Face detection can fail under heavy occlusion; a clip with no detected face in any
  sampled frame is shown as "no face detected" (the face branch abstains), matching
  the project's official scoring rule.

**Intended use.** Research and demonstration only. Not intended for, and not validated
for, any decision-making about real people, employment, education, or clinical contexts.

**Licences.**
- This project's code: MIT.
- CREMA-D: Open Database License (ODbL) v1.0 (database) / Database Contents License
  (DbCL) v1.0 (contents); not redistributed by this demo or the underlying project.
- `timm/resnet18.a1_in1k` pretrained weights (the face branch's initialization before
  fine-tuning): Apache-2.0, per timm's own `PretrainedCfg`.
- `microsoft/wavlm-base-plus` pretrained weights (the voice branch's initialization
  before fine-tuning): the model card states no SPDX license identifier directly and
  points to the license in the `microsoft/UniSpeech` GitHub repository, which is
  Creative Commons Attribution-ShareAlike 3.0 Unported (CC BY-SA 3.0) -- not MIT,
  despite at least one third-party mirror labeling it MIT. Verify directly against
  that repository before relying on this for your own use.
"""


def load_models():
    face_detector = FaceDetector(MODEL_DIR / "face_landmarker.task")

    face_model = timm.create_model("resnet18", pretrained=False, num_classes=N_CLASSES)
    face_model.load_state_dict(torch.load(MODEL_DIR / "resnet18_aug_all_seed0.pt", map_location="cpu"))
    face_model.eval()

    wavlm_feature_extractor = get_feature_extractor()
    wavlm_model = WavLMClassifier(N_CLASSES)
    wavlm_model.load_state_dict(torch.load(MODEL_DIR / "wavlm_base_plus_seed0.pt", map_location="cpu", weights_only=False))
    wavlm_model.eval()

    return face_detector, face_model, wavlm_feature_extractor, wavlm_model


FACE_DETECTOR, FACE_MODEL, WAVLM_FEATURE_EXTRACTOR, WAVLM_MODEL = load_models()


def extract_frames(video_path: str, n: int = FRAMES_PER_CLIP) -> list[np.ndarray]:
    container = av.open(video_path)
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    if len(frames) <= n:
        return frames
    idx = np.unique(np.round(np.linspace(0, len(frames) - 1, n)).astype(int))
    return [frames[i] for i in idx]


def extract_audio(video_path: str) -> np.ndarray | None:
    container = av.open(video_path)
    if not container.streams.audio:
        container.close()
        return None
    stream = container.streams.audio[0]
    resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
    chunks = []
    for frame in container.decode(stream):
        for rframe in resampler.resample(frame):
            chunks.append(rframe.to_ndarray())
    container.close()
    if not chunks:
        return None
    wav = np.concatenate(chunks, axis=1).flatten().astype(np.float32) / 32768.0
    return truncate_to_max_seconds(wav, TARGET_SR)


def image_to_tensor(arr: np.ndarray) -> torch.Tensor:
    t = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1)
    return (t - IMAGENET_MEAN) / IMAGENET_STD


def run_face_branch(frames: list[np.ndarray], occlusion_type: str, severity: float) -> tuple[np.ndarray, bool, int, int]:
    probs_list = []
    for frame in frames:
        det = FACE_DETECTOR.detect_mediapipe_only(frame)
        if not det.success:
            continue
        crop, transform = crop_face(frame, det.bbox)
        img = crop
        if occlusion_type != "none":
            lm_crop = transform(det.landmarks_478)
            img = apply_occlusion(occlusion_type, crop, lm_crop, severity, "live_clip", 0)
        t = image_to_tensor(img)
        with torch.no_grad():
            p = torch.softmax(FACE_MODEL(t.unsqueeze(0)), dim=1).numpy()[0]
        probs_list.append(p)

    n_total = len(frames)
    if not probs_list:
        return np.ones(N_CLASSES) / N_CLASSES, True, 0, n_total
    return np.mean(probs_list, axis=0), False, len(probs_list), n_total


def run_audio_branch(wav: np.ndarray) -> np.ndarray:
    processed = WAVLM_FEATURE_EXTRACTOR([wav], sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = WAVLM_MODEL(processed["input_values"], processed["attention_mask"])
        probs = torch.softmax(logits, dim=1).numpy()[0]
    return probs


def probs_to_label_dict(probs: np.ndarray) -> dict[str, float]:
    return {c: float(p) for c, p in zip(CLASS_ORDER, probs)}


def predict(video_path: str | None, occlusion_choice: str, severity_choice: str):
    empty = {c: 0.0 for c in CLASS_ORDER}
    if not video_path:
        return empty, empty, empty, "Upload a clip or record from your webcam, then click Analyze."

    status_lines = []
    try:
        severity = float(severity_choice)
        frames = extract_frames(video_path)
        wav = extract_audio(video_path)

        face_probs, abstained, n_detected, n_total = run_face_branch(frames, occlusion_choice, severity)
        if abstained:
            status_lines.append(f"⚠️ No face detected in any of the {n_total} sampled frames -- face branch abstains (uniform distribution).")
        else:
            status_lines.append(f"Face detected in {n_detected}/{n_total} sampled frames.")

        face_cal = apply_temperature(face_probs[None, :], FACE_TEMPERATURE)[0]
        face_label = probs_to_label_dict(face_cal)

        if wav is None or len(wav) == 0:
            status_lines.append("⚠️ No audio track found in this clip -- voice branch and fusion are unavailable.")
            return face_label, empty, empty, "\n".join(status_lines)

        audio_probs = run_audio_branch(wav)
        audio_cal = apply_temperature(audio_probs[None, :], WAVLM_TEMPERATURE)[0]
        audio_label = probs_to_label_dict(audio_cal)

        fused = 0.5 * audio_cal + 0.5 * face_cal
        fused_label = probs_to_label_dict(fused)

        status_lines.append("All probabilities below are temperature-calibrated (seed 0 of each model).")
        return face_label, audio_label, fused_label, "\n".join(status_lines)
    except Exception as exc:  # noqa: BLE001 -- surface a short message, not a stack trace, to the visitor
        traceback.print_exc()
        return empty, empty, empty, f"Something went wrong processing this clip: {exc}"
    finally:
        if video_path and os.path.exists(video_path):
            try:
                os.remove(video_path)
            except OSError:
                pass


with gr.Blocks(title="Does Voice Compensate When the Face Is Occluded?", analytics_enabled=False) as demo:
    gr.Markdown(BANNER)
    gr.Markdown(
        "## Does voice compensate when the face is occluded?\n"
        "Upload a short clip of someone speaking (a few seconds), or record one from your "
        "webcam and microphone. Optionally apply a synthetic occlusion to the face, then "
        "compare face-only, voice-only, and fused predictions.\n\n"
        "**Privacy:** your clip is processed in memory for this one prediction only -- it "
        "is not stored, logged, or reused, and the temporary file is deleted immediately "
        "after processing."
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(sources=["upload", "webcam"], include_audio=True, label="Upload or record a clip")
            occlusion_in = gr.Radio(OCCLUSION_CHOICES, value="none", label="Synthetic occlusion")
            severity_in = gr.Radio(SEVERITY_CHOICES, value="0.6", label="Severity")
            run_btn = gr.Button("Analyze", variant="primary")
            status_out = gr.Textbox(label="Status", interactive=False, lines=3)

        with gr.Column(scale=2):
            with gr.Row():
                face_out = gr.Label(label="Face only (aug_all, seed 0)", num_top_classes=N_CLASSES)
                audio_out = gr.Label(label="Voice only (WavLM, seed 0)", num_top_classes=N_CLASSES)
                fusion_out = gr.Label(label="Fixed 50/50 fusion", num_top_classes=N_CLASSES)

    run_btn.click(predict, inputs=[video_in, occlusion_in, severity_in], outputs=[face_out, audio_out, fusion_out, status_out])

    # Always rendered, not collapsed -- the banner above and this About section
    # must both be visible on page load without the visitor needing to click anything.
    gr.Markdown(ABOUT)
    with gr.Accordion("Model card", open=False):
        gr.Markdown(MODEL_CARD)

if __name__ == "__main__":
    demo.queue().launch(show_error=True)
