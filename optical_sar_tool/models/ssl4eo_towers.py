"""
Frozen SSL4EO-S12 / DeCUR dual-tower ResNet-50 feature extractors.

Loads the jointly-pretrained S1 (SAR) + S2 (optical) ResNet-50 backbones
released by the DeCUR project (https://github.com/zhu-xlab/DeCUR), which was
pretrained on the SSL4EO-S12 corpus (global, multi-season, ~250k locations —
NOT limited to BigEarthNet's 10 European countries). Both towers stay frozen
for the fusion-adapter + LoRA-GeoChat pipeline: we deliberately do NOT
fine-tune them on BigEarthNet, to keep SSL4EO's broader geographic diversity
intact (see project discussion — BigEarthNet-only fine-tuning would narrow
the backbone to a European CORINE-style distribution, which is a poor match
for the ISRO/SAC Cartosat-2S / RISAT evaluation domain).

Checkpoint: rn50_ssl4eo-s12_joint_decur_ep100.pth
  https://huggingface.co/wangyi111/DeCUR/resolve/main/rn50_ssl4eo-s12_joint_decur_ep100.pth
  State dict keys are prefixed `module.backbone_1.*` (S1/SAR tower) and
  `module.backbone_2.*` (S2/optical tower); we remap each to a plain
  torchvision ResNet-50 state dict.

Both towers expose spatial (unpooled) features from `layer4` so that
downstream region-grounding tasks retain spatial correspondence, in addition
to the globally-pooled 2048-d vector.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DECUR_CKPT_URL = (
    "https://huggingface.co/wangyi111/DeCUR/resolve/main/"
    "rn50_ssl4eo-s12_joint_decur_ep100.pth"
)

S1_IN_CHANNELS = 2   # VV, VH
S2_IN_CHANNELS = 13  # L1C 13-band order the checkpoint was pretrained on


class _Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet50Backbone(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, 3)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Identity()

    def _make_layer(self, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * 4:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * 4, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * 4)
            )
        layers = [_Bottleneck(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * 4
        for _ in range(1, blocks):
            layers.append(_Bottleneck(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


def _make_resnet50_backbone(in_channels: int) -> nn.Module:
    """Pure PyTorch ResNet50 with conv1 sized to `in_channels` and fc removed."""
    return _ResNet50Backbone(in_channels=in_channels)


def _remap_decur_state_dict(raw_state_dict: dict, tower_prefix: str) -> dict:
    """
    raw keys look like: module.backbone_1.conv1.weight, module.backbone_1.bn1...
    (backbone_1 = S1/SAR, backbone_2 = S2/optical per DeCUR's transfer script)
    -> conv1.weight, bn1... (plain torchvision ResNet state dict)
    """
    prefix_full = f"module.{tower_prefix}."
    prefix_bare = f"{tower_prefix}."
    out = {}
    for k, v in raw_state_dict.items():
        if k.startswith(prefix_full):
            out[k[len(prefix_full):]] = v
        elif k.startswith(prefix_bare):
            out[k[len(prefix_bare):]] = v
    if not out:
        raise KeyError(
            f"No keys matched prefix '{tower_prefix}' in checkpoint — "
            f"got {len(raw_state_dict)} keys total, first few: "
            f"{list(raw_state_dict.keys())[:5]}. The checkpoint layout may "
            f"have changed upstream; inspect it and update _remap_decur_state_dict."
        )
    return out


@dataclass
class SSL4EOTowerOutput:
    spatial: torch.Tensor   # [B, N, 2048]  (N = H'*W', e.g. 7*7=49 @ 224px input)
    pooled: torch.Tensor    # [B, 2048]
    grid_hw: tuple          # (H', W') so callers can reshape `spatial` back to a map


class SSL4EODualTower(nn.Module):
    """S1 + S2 ResNet-50 encoders sharing the DeCUR joint checkpoint.

    By default fully frozen. With `unfreeze_layer4=True`, the final ResNet
    block (layer4) in both towers becomes trainable — this lets the towers
    adapt their highest-level features to the downstream task while keeping
    the lower-level (conv1→layer3) representations intact. BatchNorm in the
    unfrozen layer4 is kept in eval mode to avoid corrupting pretrained
    running stats with small-batch updates.
    """

    def __init__(self, checkpoint_path: str | Path, freeze: bool = True,
                 unfreeze_layer4: bool = False):
        super().__init__()
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = raw.get("state_dict", raw)  # some ckpts nest under 'state_dict'

        s1_backbone = _make_resnet50_backbone(S1_IN_CHANNELS)
        s2_backbone = _make_resnet50_backbone(S2_IN_CHANNELS)

        s1_sd = _remap_decur_state_dict(state_dict, "backbone_1")
        s2_sd = _remap_decur_state_dict(state_dict, "backbone_2")

        missing1, unexpected1 = s1_backbone.load_state_dict(s1_sd, strict=False)
        missing2, unexpected2 = s2_backbone.load_state_dict(s2_sd, strict=False)
        _warn_load_result("S1", missing1, unexpected1)
        _warn_load_result("S2", missing2, unexpected2)

        # Drop torchvision's avgpool/fc — we hook layer4 output ourselves.
        # IMPORTANT: only the *_stem Sequentials are kept as submodules of
        # `self`. Do NOT also keep references to s1_backbone/s2_backbone as
        # `self.` attributes — nn.Sequential(*children) wraps the SAME
        # child module objects by reference (not copies), so registering
        # both the original backbone and the stem as submodules would make
        # every conv/bn parameter appear twice in self.parameters() and in
        # state_dict() (once under each name), double-counting gradients for
        # any optimizer built from model.parameters() and corrupting
        # checkpoint save/load.
        self.s1_stem = nn.Sequential(*list(s1_backbone.children())[:-2])
        self.s2_stem = nn.Sequential(*list(s2_backbone.children())[:-2])

        self.freeze = freeze
        self.unfreeze_layer4 = unfreeze_layer4

        if freeze:
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

        if unfreeze_layer4:
            # Unfreeze the last block (layer4 = index 7 in the Sequential)
            # in both towers. layer4 contains the 2048-d spatial features
            # that FusionAdapter projects — letting it adapt improves class
            # discrimination without losing lower-level generality.
            for stem in [self.s1_stem, self.s2_stem]:
                layer4 = stem[-1]  # last child is layer4
                for p in layer4.parameters():
                    p.requires_grad_(True)
            n_unfrozen = sum(1 for p in self.parameters() if p.requires_grad)
            logger.info("Unfroze layer4 in both towers: %d trainable params", n_unfrozen)

    def train(self, mode: bool = True):
        # Keep frozen towers permanently in eval mode (BatchNorm running stats
        # must not update) even if the enclosing module (adapter/LoRA) is
        # switched to train().
        super().train(mode)
        if self.freeze:
            self.s1_stem.eval()
            self.s2_stem.eval()
        # Even when layer4 is unfrozen for gradients, keep its BatchNorm in
        # eval mode — small-batch BN stat updates corrupt the pretrained
        # running means/vars. The Conv2d and other layers in layer4 still
        # get gradients; only BN behavior is eval-pinned.
        if self.unfreeze_layer4:
            for stem in [self.s1_stem, self.s2_stem]:
                for m in stem[-1].modules():
                    if isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                        m.eval()
        return self

    @staticmethod
    def _feature_map_to_tokens(feat_map: torch.Tensor) -> SSL4EOTowerOutput:
        b, c, h, w = feat_map.shape
        spatial = feat_map.flatten(2).transpose(1, 2)  # [B, H*W, C]
        pooled = feat_map.mean(dim=(2, 3))              # [B, C]
        return SSL4EOTowerOutput(spatial=spatial, pooled=pooled, grid_hw=(h, w))

    def _encode(self, stem: nn.Module, x: torch.Tensor) -> SSL4EOTowerOutput:
        if self.freeze:
            with torch.no_grad():
                feat_map = stem(x)
        else:
            feat_map = stem(x)
        return self._feature_map_to_tokens(feat_map)

    def forward(
        self,
        s1: Optional[torch.Tensor] = None,
        s2: Optional[torch.Tensor] = None,
    ) -> dict[str, Optional[SSL4EOTowerOutput]]:
        """
        s1: [B, 2, H, W]  preprocessed SAR (dB, clipped, standardized)
        s2: [B, 13, H, W] preprocessed optical (B10 zero-padded per DeCUR convention)
        Either may be None for single-modality calls; at least one is required.
        """
        if s1 is None and s2 is None:
            raise ValueError("SSL4EODualTower.forward requires at least one of s1, s2")
        out = {"s1": None, "s2": None}
        if s1 is not None:
            out["s1"] = self._encode(self.s1_stem, s1)
        if s2 is not None:
            out["s2"] = self._encode(self.s2_stem, s2)
        return out


def _warn_load_result(name: str, missing, unexpected):
    if missing:
        logger.warning("[%s tower] missing keys after load: %s", name, missing[:10])
    if unexpected:
        logger.warning("[%s tower] unexpected keys ignored: %s", name, unexpected[:10])
