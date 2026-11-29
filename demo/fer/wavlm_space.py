"""WavLM audio-branch model for the Space demo. Same architecture and
forward pass as src/fer/wavlm_model.py in the main project (vendored here
rather than imported so the Space doesn't pull in the full fer package's
unrelated training/evaluation dependencies). The one deliberate
difference: the main project forces HF_HUB_OFFLINE=1 to avoid multi-hour
hangs on a flaky home-network Mac once the config is already cached
locally; a Hugging Face Space has reliable internet access and no local
cache to fall back to, so it needs the opposite -- a normal, online
config fetch on first start.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

TARGET_SR = 16000
MAX_SECONDS = 6.0


class WavLMClassifier(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        from transformers import WavLMConfig, WavLMModel
        config = WavLMConfig.from_pretrained("microsoft/wavlm-base-plus")
        self.backbone = WavLMModel(config)  # random init -- overwritten by a fine-tuned checkpoint
        hidden = self.backbone.config.hidden_size
        self.head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden // 2, num_classes))

    def forward(self, input_values: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_values=input_values, attention_mask=attention_mask)
        feat_mask = self.backbone._get_feature_vector_attention_mask(out.last_hidden_state.shape[1], attention_mask)
        feat_mask = feat_mask.unsqueeze(-1).to(out.last_hidden_state.dtype)
        pooled = (out.last_hidden_state * feat_mask).sum(dim=1) / feat_mask.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


def get_feature_extractor():
    from transformers import Wav2Vec2FeatureExtractor
    return Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")


def truncate_to_max_seconds(wav: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    max_len = int(MAX_SECONDS * sr)
    return wav[:max_len] if len(wav) > max_len else wav
