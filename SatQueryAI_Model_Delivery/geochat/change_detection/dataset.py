"""
Dataset interface for bitemporal change detection.

Designed around the schema:
    {
        image_t1,           # path to T1 image
        image_t2,           # path to T2 image
        cloud_mask_t1,      # optional path to T1 validity mask
        cloud_mask_t2,      # optional path to T2 validity mask
        change_mask,        # optional path to binary change mask
        semantic_t1,        # optional path to T1 semantic segmentation
        semantic_t2,        # optional path to T2 semantic segmentation
        metadata,           # optional dict (dates, sensor, etc.)
        text_instruction,   # optional: question for VQA training (Stage 3+)
        text_answer,        # optional: answer for VQA training (Stage 3+)
    }

All fields except image_t1 and image_t2 are OPTIONAL.
The implementation supports datasets where only some labels exist.
"""

import os
import json
import copy
import math
from typing import Dict, Optional, List

import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

from geochat.constants import (
    IGNORE_INDEX, IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN,
)
from geochat.mm_utils import tokenizer_image_token
from geochat.change_detection.geochat_integration import (
    CHANGE_TOKEN_INDEX, DEFAULT_CHANGE_TOKEN,
)


class BiTemporalChangeDataset(Dataset):
    """
    Dataset for bitemporal change detection training.

    JSON format (list of dicts):
    [
        {
            "image_t1": "path/to/t1.png",
            "image_t2": "path/to/t2.png",
            "change_mask": "path/to/change.png",       # optional
            "semantic_t1": "path/to/sem_t1.png",        # optional
            "semantic_t2": "path/to/sem_t2.png",        # optional
            "cloud_mask_t1": "path/to/cloud_t1.png",    # optional
            "cloud_mask_t2": "path/to/cloud_t2.png",    # optional
            "conversations": [                          # optional (Stage 3+)
                {"from": "human", "value": "<image>\n<change>\nWhat changed?"},
                {"from": "gpt", "value": "A new building appeared..."}
            ],
            "metadata": {"t1_date": "2019-03", "t2_date": "2023-03"}
        },
        ...
    ]
    """

    def __init__(
        self,
        data_path: str,
        image_folder: str,
        image_processor,
        tokenizer,
        image_size: int = 504,
        spatial_size: int = 36,
        training_stage: int = 1,
        is_train: bool = True,
    ):
        super().__init__()
        self.data = json.load(open(data_path, "r"))
        self.image_folder = image_folder
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.image_size = image_size
        self.spatial_size = spatial_size
        self.training_stage = training_stage
        self.is_train = is_train

    def __len__(self):
        return len(self.data)

    def _load_and_process_image(self, path: str) -> torch.Tensor:
        """Load image and apply GeoChat's preprocessing."""
        full_path = os.path.join(self.image_folder, path).strip()
        image = Image.open(full_path).convert("RGB")
        # Apply GeoChat's image processing (pad to square, resize to 504)
        from geochat.mm_utils import expand2square
        image = expand2square(
            image, tuple(int(x * 255) for x in self.image_processor.image_mean)
        )
        processed = self.image_processor.preprocess(
            image,
            do_resize=True,
            crop_size={"height": self.image_size, "width": self.image_size},
            size={"shortest_edge": self.image_size},
            return_tensors="pt",
        )["pixel_values"][0]
        return processed

    def _load_mask(self, path: str, as_binary: bool = True) -> Optional[torch.Tensor]:
        """Load a mask image and convert to tensor."""
        if path is None:
            return None
        full_path = os.path.join(self.image_folder, path).strip()
        if not os.path.exists(full_path):
            return None
        mask = np.array(Image.open(full_path).convert("L"))
        if as_binary:
            mask = (mask > 127).astype(np.float32)
        return torch.from_numpy(mask)

    def _load_semantic_mask(self, path: str) -> Optional[torch.Tensor]:
        """Load semantic segmentation mask and convert RGB palette to class indices (0..6)."""
        if path is None:
            return None
        full_path = os.path.join(self.image_folder, path).strip()
        if not os.path.exists(full_path):
            return None
        mask = np.array(Image.open(full_path))
        if len(mask.shape) == 3 and mask.shape[2] >= 3:
            # Map official SECOND RGB palette to class indices:
            # 0: unchanged [255, 255, 255]
            # 1: water [0, 0, 255]
            # 2: ground / NVG [128, 128, 128]
            # 3: low vegetation [0, 128, 0]
            # 4: tree [0, 255, 0]
            # 5: building [128, 0, 0]
            # 6: sports field / playground [255, 0, 0]
            packed = (
                mask[:, :, 0].astype(np.int32) * 65536
                + mask[:, :, 1].astype(np.int32) * 256
                + mask[:, :, 2].astype(np.int32)
            )
            class_map = np.zeros(mask.shape[:2], dtype=np.int64)
            lookup = {
                255 * 65536 + 255 * 256 + 255: 0,
                0 * 65536 + 0 * 256 + 255: 1,
                128 * 65536 + 128 * 256 + 128: 2,
                0 * 65536 + 128 * 256 + 0: 3,
                0 * 65536 + 255 * 256 + 0: 4,
                128 * 65536 + 0 * 256 + 0: 5,
                255 * 65536 + 0 * 256 + 0: 6,
            }
            for code, cls_id in lookup.items():
                class_map[packed == code] = cls_id
            return torch.from_numpy(class_map).long()
        elif len(mask.shape) == 3:
            mask = mask[:, :, 0]
        return torch.from_numpy(mask).long()

    def _downsample_mask_to_patches(
        self, mask: torch.Tensor, min_area_ratio: float = 0.08
    ) -> torch.Tensor:
        """Downsample pixel-level mask to patch-level using area thresholding.
        
        Requires at least 8% of the 14x14 patch to be changed (approx 16 pixels),
        preventing single-pixel boundary registration noise from triggering positive patches.
        """
        if mask is None:
            return None
        mask_float = mask.float().unsqueeze(0).unsqueeze(0)
        avg_pooled = torch.nn.functional.adaptive_avg_pool2d(
            mask_float, (self.spatial_size, self.spatial_size)
        )
        return (avg_pooled >= min_area_ratio).float().squeeze(0).squeeze(0)

    def _downsample_semantic_to_patches(
        self, mask: torch.Tensor
    ) -> torch.Tensor:
        """Downsample semantic mask to patch-level using mode (majority vote)."""
        if mask is None:
            return None
        h, w = mask.shape
        # Simple approach: reshape and take mode per patch
        patch_h = h // self.spatial_size
        patch_w = w // self.spatial_size
        # Crop to exact multiple
        mask = mask[: patch_h * self.spatial_size, : patch_w * self.spatial_size]
        patches = mask.reshape(
            self.spatial_size, patch_h, self.spatial_size, patch_w
        )
        patches = patches.permute(0, 2, 1, 3).reshape(
            self.spatial_size * self.spatial_size, -1
        )
        # Mode: most frequent class per patch
        result = torch.mode(patches, dim=1).values
        return result  # [N]

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        sample = self.data[idx]

        # ── Load images ──────────────────────────────────────────────
        image_t1 = self._load_and_process_image(sample["image_t1"])
        image_t2 = self._load_and_process_image(sample["image_t2"])

        # ── Load raw masks ───────────────────────────────────────────
        change_mask = self._load_mask(sample.get("change_mask"))
        cloud_t1 = self._load_mask(sample.get("cloud_mask_t1"))
        cloud_t2 = self._load_mask(sample.get("cloud_mask_t2"))

        sem_t1 = None
        sem_t2 = None
        if self.training_stage >= 2:
            sem_t1 = self._load_semantic_mask(sample.get("semantic_t1"))
            sem_t2 = self._load_semantic_mask(sample.get("semantic_t2"))

        # ── Synchronized Geometric Augmentations (Train Split Only) ───
        if self.is_train:
            # Horizontal flip
            if torch.rand(1).item() > 0.5:
                image_t1 = torch.flip(image_t1, dims=[-1])
                image_t2 = torch.flip(image_t2, dims=[-1])
                if change_mask is not None:
                    change_mask = torch.flip(change_mask, dims=[-1])
                if cloud_t1 is not None:
                    cloud_t1 = torch.flip(cloud_t1, dims=[-1])
                if cloud_t2 is not None:
                    cloud_t2 = torch.flip(cloud_t2, dims=[-1])
                if sem_t1 is not None:
                    sem_t1 = torch.flip(sem_t1, dims=[-1])
                if sem_t2 is not None:
                    sem_t2 = torch.flip(sem_t2, dims=[-1])

            # Vertical flip
            if torch.rand(1).item() > 0.5:
                image_t1 = torch.flip(image_t1, dims=[-2])
                image_t2 = torch.flip(image_t2, dims=[-2])
                if change_mask is not None:
                    change_mask = torch.flip(change_mask, dims=[-2])
                if cloud_t1 is not None:
                    cloud_t1 = torch.flip(cloud_t1, dims=[-2])
                if cloud_t2 is not None:
                    cloud_t2 = torch.flip(cloud_t2, dims=[-2])
                if sem_t1 is not None:
                    sem_t1 = torch.flip(sem_t1, dims=[-2])
                if sem_t2 is not None:
                    sem_t2 = torch.flip(sem_t2, dims=[-2])

            # Random 90° rotations (k in {0, 1, 2, 3})
            k = int(torch.randint(0, 4, (1,)).item())
            if k > 0:
                image_t1 = torch.rot90(image_t1, k=k, dims=[-2, -1])
                image_t2 = torch.rot90(image_t2, k=k, dims=[-2, -1])
                if change_mask is not None:
                    change_mask = torch.rot90(change_mask, k=k, dims=[-2, -1])
                if cloud_t1 is not None:
                    cloud_t1 = torch.rot90(cloud_t1, k=k, dims=[-2, -1])
                if cloud_t2 is not None:
                    cloud_t2 = torch.rot90(cloud_t2, k=k, dims=[-2, -1])
                if sem_t1 is not None:
                    sem_t1 = torch.rot90(sem_t1, k=k, dims=[-2, -1])
                if sem_t2 is not None:
                    sem_t2 = torch.rot90(sem_t2, k=k, dims=[-2, -1])

        data_dict = {
            "image_t1": image_t1,
            "image_t2": image_t2,
        }

        # ── Process masks (Stage 1+) ───────────────────────────────────
        if change_mask is not None:
            change_mask_patches = self._downsample_mask_to_patches(change_mask)
            change_mask_patches = change_mask_patches.reshape(-1)
            data_dict["change_mask"] = change_mask_patches.unsqueeze(-1)  # [N, 1]

        if cloud_t1 is not None:
            data_dict["cloud_mask_t1"] = cloud_t1
        if cloud_t2 is not None:
            data_dict["cloud_mask_t2"] = cloud_t2

        # ── Semantic masks (Stage 2+) ────────────────────────────────
        if self.training_stage >= 2:
            if sem_t1 is not None:
                data_dict["semantic_t1"] = self._downsample_semantic_to_patches(sem_t1)
            if sem_t2 is not None:
                data_dict["semantic_t2"] = self._downsample_semantic_to_patches(sem_t2)
            if sem_t1 is not None and sem_t2 is not None:
                # 49-class land-cover transition index (t1_class * 7 + t2_class)
                data_dict["transition"] = data_dict["semantic_t1"] * 7 + data_dict["semantic_t2"]

        # ── Conversations (Stage 3+: VQA) ────────────────────────────
        if self.training_stage >= 3 and "conversations" in sample:
            conversations = copy.deepcopy(sample["conversations"])
            # Ensure <image> and <change> tokens are present
            for conv in conversations:
                if conv["from"] == "human":
                    if DEFAULT_IMAGE_TOKEN not in conv["value"]:
                        conv["value"] = DEFAULT_IMAGE_TOKEN + "\n" + conv["value"]
                    if DEFAULT_CHANGE_TOKEN not in conv["value"]:
                        # Insert <change> after <image>
                        conv["value"] = conv["value"].replace(
                            DEFAULT_IMAGE_TOKEN,
                            DEFAULT_IMAGE_TOKEN + "\n" + DEFAULT_CHANGE_TOKEN,
                        )
            data_dict["conversations"] = conversations

            # Tokenize for LM training
            from geochat.conversation import conv_templates
            conv = conv_templates["vicuna_v1"].copy()
            roles = {"human": conv.roles[0], "gpt": conv.roles[1]}

            conv.messages = []
            for j, sentence in enumerate(conversations):
                role = roles[sentence["from"]]
                conv.append_message(role, sentence["value"])

            prompt = conv.get_prompt()

            # Tokenize with image and change token placeholders
            input_ids = self._tokenize_with_change(prompt)
            data_dict["input_ids"] = input_ids

            # Labels: mask human turns
            labels = input_ids.clone()
            sep = conv.sep + conv.roles[1] + ": "
            total_len = int(labels.ne(self.tokenizer.pad_token_id).sum())
            rounds = prompt.split(conv.sep2)
            cur_len = 1
            labels[:cur_len] = IGNORE_INDEX
            for rou in rounds:
                if rou == "":
                    break
                parts = rou.split(sep)
                if len(parts) != 2:
                    break
                parts[0] += sep
                round_len = len(self._tokenize_with_change(rou))
                instruction_len = len(self._tokenize_with_change(parts[0])) - 2
                labels[cur_len: cur_len + instruction_len] = IGNORE_INDEX
                cur_len += round_len
            labels[cur_len:] = IGNORE_INDEX
            data_dict["labels"] = labels

        # Also pass T2 as the "image" for GeoChat's standard visual path
        # GeoChat sees T2 (the current state), change module provides temporal context
        data_dict["image"] = image_t2

        return data_dict

    def _tokenize_with_change(self, prompt: str) -> torch.Tensor:
        """
        Tokenize prompt, replacing <image> with IMAGE_TOKEN_INDEX
        and <change> with CHANGE_TOKEN_INDEX.
        """
        # First handle <change> token
        parts = prompt.split(DEFAULT_CHANGE_TOKEN)
        if len(parts) == 1:
            # No change token — standard tokenization
            return tokenizer_image_token(prompt, self.tokenizer, return_tensors="pt")

        # Tokenize each part with image token handling, insert change token index
        all_ids = []
        for i, part in enumerate(parts):
            part_ids = tokenizer_image_token(part, self.tokenizer, return_tensors="pt")
            all_ids.append(part_ids)
            if i < len(parts) - 1:
                all_ids.append(torch.tensor([CHANGE_TOKEN_INDEX], dtype=torch.long))

        return torch.cat(all_ids)


class BiTemporalDataCollator:
    """Collates bitemporal samples for batch training."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, instances: List[Dict]) -> Dict[str, torch.Tensor]:
        batch = {}

        # Stack images
        batch["image_t1"] = torch.stack([inst["image_t1"] for inst in instances])
        batch["image_t2"] = torch.stack([inst["image_t2"] for inst in instances])

        # Standard GeoChat image (T2)
        batch["images"] = torch.stack([inst["image"] for inst in instances])

        # Change masks (if available)
        if "change_mask" in instances[0]:
            batch["change_targets"] = torch.stack(
                [inst["change_mask"] for inst in instances]
            )

        # Cloud masks
        if "cloud_mask_t1" in instances[0]:
            batch["cloud_mask_t1"] = torch.stack(
                [inst["cloud_mask_t1"] for inst in instances]
            )
        if "cloud_mask_t2" in instances[0]:
            batch["cloud_mask_t2"] = torch.stack(
                [inst["cloud_mask_t2"] for inst in instances]
            )

        # Semantic targets
        semantic_targets = {}
        if "semantic_t1" in instances[0]:
            semantic_targets["semantic_t1"] = torch.stack(
                [inst["semantic_t1"] for inst in instances]
            )
        if "semantic_t2" in instances[0]:
            semantic_targets["semantic_t2"] = torch.stack(
                [inst["semantic_t2"] for inst in instances]
            )
        if "transition" in instances[0]:
            semantic_targets["transition"] = torch.stack(
                [inst["transition"] for inst in instances]
            )
        if semantic_targets:
            batch["semantic_targets"] = semantic_targets

        # Tokenized text (Stage 3+)
        if "input_ids" in instances[0]:
            input_ids = [inst["input_ids"] for inst in instances]
            labels = [inst["labels"] for inst in instances]
            input_ids = torch.nn.utils.rnn.pad_sequence(
                input_ids, batch_first=True,
                padding_value=self.tokenizer.pad_token_id,
            )
            labels = torch.nn.utils.rnn.pad_sequence(
                labels, batch_first=True,
                padding_value=IGNORE_INDEX,
            )
            batch["input_ids"] = input_ids
            batch["labels"] = labels
            batch["attention_mask"] = input_ids.ne(self.tokenizer.pad_token_id)

        return batch
