"""PneumoAI DenseNet121 + BiLSTM architecture and Grad-CAM visualization."""

import base64
import io

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models


class DenseNetFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # The trained checkpoint supplies the learned parameters.
        self.features = models.densenet121(weights=None).features

    def forward(self, x):
        x = torch.relu(self.features(x))
        return x.flatten(2).transpose(1, 2)


class BiLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1024,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

    def forward(self, x):
        x, _ = self.lstm(x)
        return x.mean(dim=1)


class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = DenseNetFeatureExtractor()
        self.bilstm = BiLSTMModel()
        self.fc = nn.Linear(256, 2)

    def forward(self, x):
        return self.fc(self.bilstm(self.cnn(x)))


def gradcam_overlay(
    model: HybridModel,
    image: Image.Image,
    tensor: torch.Tensor,
    class_idx: int,
) -> str:
    """Return a PNG data URL showing Grad-CAM for the chosen class."""
    activation = None

    def forward_hook(_module, _inputs, output):
        nonlocal activation
        activation = output
        output.retain_grad()

    hook = model.cnn.features.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        # cuDNN's evaluation-mode LSTM cannot run backward. Use PyTorch's
        # native LSTM for this explanation pass, keeping the model in eval mode.
        # Clone inside inference_mode(False) so cached inference tensors also
        # support gradients, including when model parameters are frozen.
        with torch.inference_mode(False), torch.enable_grad(), torch.backends.cudnn.flags(enabled=False):
            cam_input = tensor.detach().clone().requires_grad_(True)
            logits = model(cam_input)
            logits[0, class_idx].backward()
            if activation is None or activation.grad is None:
                raise RuntimeError("Could not calculate Grad-CAM gradients")

            gradients = activation.grad.detach()
            features = activation.detach()
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * features).sum(dim=1, keepdim=True))
            cam = cam[0, 0].cpu().numpy()
            if cam.max() > cam.min():
                cam = (cam - cam.min()) / (cam.max() - cam.min())
            else:
                cam = np.zeros_like(cam)
    finally:
        hook.remove()
        model.zero_grad(set_to_none=True)

    # Resize the scalar map before colouring it, keeping smooth transitions and
    # the uploaded image's aspect ratio. Bound output size for large uploads.
    display = image.convert("RGB")
    display.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    cam = np.asarray(
        Image.fromarray(cam).resize(display.size, Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    base = np.asarray(display, dtype=np.float32)
    if class_idx == 0:  # NORMAL: keep the full activation map in blue shades.
        heat = np.stack([
            np.zeros_like(cam),
            40 + 80 * cam,
            100 + 155 * cam,
        ], axis=-1)
    else:  # PNEUMONIA: retain the existing blue-to-red scale.
        heat = np.stack([
            np.clip(1.5 - np.abs(4 * cam - 3), 0, 1),
            np.clip(1.5 - np.abs(4 * cam - 2), 0, 1),
            np.clip(1.5 - np.abs(4 * cam - 1), 0, 1),
        ], axis=-1) * 255
    # A constant blend shows cool regions too, while retaining X-ray anatomy.
    # A flat map has no localized evidence; leave that image untinted.
    alpha = 0.42 if np.ptp(cam) > 0 else 0.0
    overlay = np.uint8(np.clip(base * (1 - alpha) + heat * alpha, 0, 255))

    output = io.BytesIO()
    Image.fromarray(overlay).save(output, format="PNG")
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
