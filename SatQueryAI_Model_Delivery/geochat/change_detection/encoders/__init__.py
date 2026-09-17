"""
Encoders package for change detection.
Contains standard CLIP vision tower and exploratory alternative encoders (e.g. SSL4EO ResNet-50).
"""

from .ssl4eo_resnet50 import (
    SSL4EOResNet50Backbone,
    SSL4EOResNet50VisionTower,
    SSL4EOResNet50Encoder,
)

__all__ = [
    "SSL4EOResNet50Backbone",
    "SSL4EOResNet50VisionTower",
    "SSL4EOResNet50Encoder",
]
