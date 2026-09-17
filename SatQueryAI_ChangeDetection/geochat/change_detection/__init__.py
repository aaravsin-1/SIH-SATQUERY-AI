# GeoChat Bitemporal Change Detection Module
# Extends GeoChat for bi-temporal optical satellite image change understanding.
#
# Architecture:
#   T1, T2 → SharedEncoder(CLIP) → F1, F2
#   [F1, F2, |F1-F2|] → TemporalFusion → ChangeDecoder → change_map + features
#   features → RegionExtractor → region_features
#   region_features → ChangeProjector → change_tokens (dim=4096)
#   change_tokens injected into GeoChat LLM alongside image tokens

from .encoder import SharedChangeEncoder
from .temporal_fusion import TemporalFusionModule
from .change_decoder import ChangeDecoder, SemanticChangeHead
from .region_extractor import RegionExtractor
from .change_projector import ChangeProjector
from .model import BiTemporalChangeModule
from .cloud_mask import CloudMaskHandler
from .losses import ChangeLoss, SemanticChangeLoss
from .config import ChangeDetectionConfig
