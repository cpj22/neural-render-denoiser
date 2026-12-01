"""Small residual denoisers operating in log1p radiance space."""

import torch
from torch import nn
from torch.nn import functional as F

ARCHITECTURES = ("cnn", "unet", "attention_unet")


class ConvBlock(nn.Sequential):
    def __init__(self, incoming, outgoing, dropout):
        super().__init__(
            nn.Conv2d(incoming, outgoing, 3, padding=1), nn.GELU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1), nn.GELU(),
            nn.Dropout2d(dropout),
        )


class PooledAttention(nn.Module):
    """Attend over at most 8x8 tokens to bound full-frame memory use."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, num_heads=4, batch_first=True)

    def forward(self, x):
        h, w = x.shape[-2:]
        pooled = F.adaptive_avg_pool2d(x, (min(8, h), min(8, w)))
        tokens = pooled.flatten(2).transpose(1, 2)
        normalized = self.norm(tokens)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        attended = attended.transpose(1, 2).reshape_as(pooled)
        return x + F.interpolate(attended, size=(h, w), mode="bilinear", align_corners=False)


class Denoiser(nn.Module):
    """Predict a residual added to the first three (noisy RGB) input channels.

    Outputs are unconstrained log-radiance during training. Clamp to zero
    before expm1 when converting predictions to linear RGB for display/eval.
    A zero-initialized head starts each architecture at the noisy baseline.
    """

    def __init__(self, architecture="unet", in_channels=9, width=32, dropout=0.1):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError(f"Unknown architecture {architecture!r}")
        if in_channels not in (3, 9) or width < 1 or not 0 <= dropout < 1:
            raise ValueError("Use 3 or 9 input channels, positive width, and 0 <= dropout < 1.")
        self.config = dict(architecture=architecture, in_channels=in_channels,
                           width=width, dropout=dropout)
        self.encoder1 = ConvBlock(in_channels, width, dropout)
        if architecture == "cnn":
            self.body = nn.Sequential(ConvBlock(width, width, dropout),
                                      ConvBlock(width, width, dropout))
        else:
            self.encoder2 = ConvBlock(width, width * 2, dropout)
            self.bottleneck = ConvBlock(width * 2, width * 4, dropout)
            self.attention = PooledAttention(width * 4) if architecture == "attention_unet" else nn.Identity()
            self.decoder2 = ConvBlock(width * 6, width * 2, dropout)
            self.decoder1 = ConvBlock(width * 3, width, dropout)
        self.head = nn.Conv2d(width, 3, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != self.config["in_channels"]:
            raise ValueError("Expected BCHW input with the configured number of channels.")
        if min(x.shape[-2:]) < 4:
            raise ValueError("Images must be at least 4x4 pixels.")
        first = self.encoder1(x)
        if self.config["architecture"] == "cnn":
            features = self.body(first)
        else:
            second = self.encoder2(F.avg_pool2d(first, 2))
            bottom = self.attention(self.bottleneck(F.avg_pool2d(second, 2)))
            up = F.interpolate(bottom, size=second.shape[-2:], mode="bilinear", align_corners=False)
            up = self.decoder2(torch.cat((up, second), dim=1))
            up = F.interpolate(up, size=first.shape[-2:], mode="bilinear", align_corners=False)
            features = self.decoder1(torch.cat((up, first), dim=1))
        return x[:, :3] + self.head(features)


def load_model(checkpoint, device="cpu"):
    """Rebuild a model from this project's checkpoint without loading optimizer state."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint version.")
    model = Denoiser(**state["model_config"])
    model.load_state_dict(state["model_state"])
    return model.to(device).eval()
