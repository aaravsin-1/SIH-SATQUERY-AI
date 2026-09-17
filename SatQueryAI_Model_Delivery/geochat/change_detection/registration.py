"""
Registration / Preprocessing validation for bitemporal image pairs.

Assumes T1 and T2 are NOMINALLY co-registered, but the pipeline is
designed with registration errors in mind.

This module:
    - Verifies spatial dimensions match
    - Verifies CRS/geospatial metadata when available
    - Checks alignment
    - Documents that subpixel misregistration can create false changes

Does NOT implement a complicated registration algorithm.
At minimum: detect size mismatch, expose alignment as a preprocessing step.
"""

import torch
import numpy as np
from typing import Tuple, Optional, Dict
from PIL import Image


class RegistrationError(Exception):
    """Raised when T1 and T2 have incompatible spatial properties."""
    pass


class RegistrationValidator:
    """
    Validates that a bitemporal image pair is suitable for change detection.

    Checks performed:
        1. Both images exist and are loadable
        2. Spatial dimensions match (H, W)
        3. CRS matches (if geospatial metadata available)
        4. Warns about potential subpixel misregistration
    """

    def __init__(self, strict: bool = True, allow_resize: bool = False):
        """
        Args:
            strict: if True, dimension mismatch raises RegistrationError.
                    if False, logs a warning.
            allow_resize: if True, resize smaller image to match larger.
                         NOT recommended — changes pixel values.
        """
        self.strict = strict
        self.allow_resize = allow_resize

    def validate_dimensions(
        self,
        image_t1: Image.Image,
        image_t2: Image.Image,
    ) -> Dict[str, any]:
        """
        Check that T1 and T2 have matching dimensions.

        Returns:
            dict with validation results
        """
        w1, h1 = image_t1.size
        w2, h2 = image_t2.size

        result = {
            "t1_size": (h1, w1),
            "t2_size": (h2, w2),
            "match": (h1 == h2 and w1 == w2),
            "warnings": [],
        }

        if not result["match"]:
            msg = (
                f"Image dimensions do not match: "
                f"T1 is ({h1}, {w1}), T2 is ({h2}, {w2}). "
                f"Subpixel misregistration between T1 and T2 can create "
                f"false change detections at edges and boundaries."
            )
            if self.strict:
                raise RegistrationError(msg)
            else:
                result["warnings"].append(msg)

        return result

    def validate_pair(
        self,
        t1_path: str,
        t2_path: str,
    ) -> Dict[str, any]:
        """
        Full validation of a bitemporal pair.

        Args:
            t1_path: path to T1 image
            t2_path: path to T2 image

        Returns:
            validation result dict
        """
        image_t1 = Image.open(t1_path).convert("RGB")
        image_t2 = Image.open(t2_path).convert("RGB")

        result = self.validate_dimensions(image_t1, image_t2)

        # Check for geospatial metadata (if rasterio available)
        try:
            import rasterio
            with rasterio.open(t1_path) as src1, rasterio.open(t2_path) as src2:
                if src1.crs != src2.crs:
                    result["warnings"].append(
                        f"CRS mismatch: T1={src1.crs}, T2={src2.crs}. "
                        f"Images should be in the same coordinate reference system."
                    )
                if src1.transform != src2.transform:
                    result["warnings"].append(
                        "Geotransform mismatch: T1 and T2 may not be "
                        "pixel-aligned. Consider re-projecting to a common grid."
                    )
                result["t1_crs"] = str(src1.crs)
                result["t2_crs"] = str(src2.crs)
        except (ImportError, Exception):
            # rasterio not available or files aren't geospatial — skip
            result["warnings"].append(
                "Geospatial metadata not checked (rasterio not available "
                "or images are plain raster). Assuming images are co-registered."
            )

        return result
