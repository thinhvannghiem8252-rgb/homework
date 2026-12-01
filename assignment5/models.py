#!/usr/bin/env python3
"""Model definitions for Assignment 5: SmallMLP, SmallCNN, and SmallViT."""

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallMLP(nn.Module):
    """Part A: Spatial-prior-free MLP baseline.

    Flatten(2352) -> Linear(hidden) -> BN -> ReLU -> Linear(hidden) -> BN -> ReLU -> Linear(7)
    hidden=256 -> ~0.671M params; hidden=512 -> ~1.472M params (capacity ablation).
    """

    def __init__(self, num_classes: int = 7, hidden: int = 256):
        super().__init__()
        self.num_classes = num_classes
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvBlock(nn.Module):
    """3x3 Conv (no bias) + BatchNorm2d + ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SmallCNN(nn.Module):
    """Part B: Small CNN trained from scratch (~0.647M params).

    Three conv stages (48 -> 96 -> 192), total downsample factor = 4 (28 -> 14 -> 7),
    so the final conv feature map is 7x7x192, aligned with ViT's 7x7 patch grid.
    Classification head uses global average pooling + linear layer.
    """

    def __init__(self, num_classes: int = 7, widths: Tuple[int, int, int] = (48, 96, 192)):
        super().__init__()
        self.num_classes = num_classes
        self.widths = tuple(widths)
        w1, w2, w3 = self.widths

        self.stem = ConvBlock(3, w1)
        self.stage1 = nn.Sequential(ConvBlock(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(ConvBlock(w1, w2), ConvBlock(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(ConvBlock(w2, w3), ConvBlock(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    @property
    def target_layer(self) -> nn.Module:
        """Last 7x7 convolutional block used for Grad-CAM attribution."""
        return self.stage3[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.head(x)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer encoder block returning per-head attention weights."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        h = self.norm1(x)
        attn_out, attn_weights = self.attn(
            h, h, h, need_weights=need_weights, average_attn_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class SmallViT(nn.Module):
    """Part C: Small ViT trained from scratch (~0.544M params).

    Patch 4x4 -> 7x7 = 49 tokens + 1 CLS token (length 50),
    dim=128, depth=4, heads=4, mlp_ratio=2 (hidden 256), learnable pos_embed.
    Supports disabling & freezing pos_embed for Ablation 2.
    """

    def __init__(
        self,
        num_classes: int = 7,
        img_size: int = 28,
        patch: int = 4,
        dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        mlp_ratio: float = 2.0,
        disable_pos_embed: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.img_size = img_size
        self.patch = patch
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.mlp_ratio = mlp_ratio
        self.disable_pos_embed = disable_pos_embed
        self.grid = img_size // patch

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([TransformerBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_weights)

        if self.disable_pos_embed:
            with torch.no_grad():
                self.pos_embed.zero_()
            self.pos_embed.requires_grad_(False)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, return_attention: bool = False
    ) -> Tuple[torch.Tensor, List[torch.Tensor]] | torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, 49, dim)
        cls = self.cls_token.expand(x.size(0), -1, -1)
        tokens = torch.cat([cls, tokens], dim=1) + self.pos_embed  # (B, 50, dim)

        attns: List[torch.Tensor] = []
        for blk in self.blocks:
            tokens, w = blk(tokens, need_weights=return_attention)
            if return_attention:
                attns.append(w)  # (B, heads, 50, 50)

        logits = self.head(self.norm(tokens)[:, 0])
        if return_attention:
            return logits, attns
        return logits


def build_model(model_name: str, model_kwargs: Optional[Dict[str, Any]] = None) -> nn.Module:
    """Factory function to reconstruct a model purely from checkpoint metadata."""
    kwargs = dict(model_kwargs or {})
    registry = {
        "mlp": SmallMLP,
        "cnn": SmallCNN,
        "vit": SmallViT,
    }
    if model_name not in registry:
        raise ValueError(f"Unsupported model_name={model_name!r}; expected one of {list(registry)}")
    return registry[model_name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    """Return total parameter count."""
    return sum(p.numel() for p in model.parameters())
