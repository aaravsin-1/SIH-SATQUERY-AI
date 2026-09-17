"""
CDVQA dataset adapter.

Converts CDVQA annotations (Yuan et al. 2022) into the conversation-format
JSON expected by BiTemporalChangeDataset for Stage 3/4 training.

CDVQA structure:
    cdvqa/
    ├── train_images.json     # image records (blocks of 16 per pair)
    ├── train_questions.json  # question text + type + answers_ids
    ├── train_answers.json    # answer text + question_id
    ├── val_images.json
    ├── val_questions.json
    ├── val_answers.json
    ├── test_images.json
    ├── test_questions.json
    └── test_answers.json

The actual images come from the SECOND dataset (separate download).

Block layout (16 consecutive image records = 1 bi-temporal pair):
    offset +0:  pair-level questions (compare both images)
    offset +1:  T1-only questions
    offset +2:  T2-only questions
    offset +3:  increase_or_not
    offset +4:  decrease_or_not
    offset +5:  smallest change (pair)
    offset +6:  largest change (pair)
    offset +7:  smallest change (T1)
    offset +8:  largest change (T1)
    offset +9:  smallest change (T2)
    offset +10: largest change (T2)
    offset +11: change_to_what
    offset +12: change_ratio (overall)
    offset +13: change_ratio_unchanged
    offset +14: change_ratio_types T1
    offset +15: change_ratio_types T2

Usage:
    python -m geochat.change_detection.datasets.cdvqa \
        --cdvqa_root /path/to/cdvqa \
        --second_root /path/to/SECOND \
        --output_dir data/cdvqa_prepared \
        --splits train val
"""

import os
import json
import random
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict


# Question types relevant for change VQA
# These are the change-focused question types we care about
CHANGE_QUESTION_TYPES = {
    "pair",             # Compare both images
    "increase_or_not",  # Did X increase?
    "decrease_or_not",  # Did X decrease?
    "smallest_change",  # What had the smallest change?
    "largest_change",   # What had the largest change?
    "change_to_what",   # What did X change to?
    "change_ratio",     # What % changed?
}

# Map offset to question category
OFFSET_TO_CATEGORY = {
    0: "pair",
    1: "t1_only",
    2: "t2_only",
    3: "increase_or_not",
    4: "decrease_or_not",
    5: "smallest_change_pair",
    6: "largest_change_pair",
    7: "smallest_change_t1",
    8: "largest_change_t1",
    9: "smallest_change_t2",
    10: "largest_change_t2",
    11: "change_to_what",
    12: "change_ratio",
    13: "change_ratio_unchanged",
    14: "change_ratio_types_t1",
    15: "change_ratio_types_t2",
}

RECORDS_PER_PAIR = 16


def _find_json(root: Path, split: str, kind: str) -> Path:
    """Find JSON file with case-insensitive matching (Train_images.json or train_images.json)."""
    candidates = [
        root / f"{split}_{kind}.json",
        root / f"{split.capitalize()}_{kind}.json",
        root / f"{split.upper()}_{kind}.json",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find {split}_{kind}.json in {root}. "
        f"Tried: {[str(c) for c in candidates]}"
    )


def _unwrap_json(data) -> list:
    """Handle both flat list and wrapped dict (e.g. {"images": [...]})."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # Return the first list-valued key
        for v in data.values():
            if isinstance(v, list):
                return v
    raise ValueError(f"Unexpected JSON structure: {type(data)}")


def load_cdvqa_split(
    cdvqa_root: str,
    split: str,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Load one split (train/val/test) of CDVQA annotations."""
    root = Path(cdvqa_root)
    images = _unwrap_json(json.load(open(_find_json(root, split, "images"))))
    questions = _unwrap_json(json.load(open(_find_json(root, split, "questions"))))
    answers = _unwrap_json(json.load(open(_find_json(root, split, "answers"))))
    return images, questions, answers


def parse_cdvqa_pairs(
    images: List[Dict],
    questions: List[Dict],
    answers: List[Dict],
) -> List[Dict]:
    """
    Parse CDVQA annotations into per-pair question-answer groups.

    Returns:
        List of dicts, one per bi-temporal pair:
        {
            "file_name": "05330.png",
            "pair_img_id": 1024,
            "t1_img_id": 1025,
            "t2_img_id": 1026,
            "qa_pairs": [
                {
                    "question": "What changed?",
                    "answer": "building increased",
                    "type": "pair",
                    "category": "pair",
                }
            ]
        }
    """
    # Build lookup: question_id → answer
    answer_by_qid = {}
    for ans in answers:
        qid = ans.get("question_id", ans.get("id"))
        answer_text = ans.get("answer", ans.get("text", ""))
        answer_by_qid[qid] = answer_text

    # Build lookup: img_id → list of questions
    questions_by_img = defaultdict(list)
    for q in questions:
        img_id = q.get("img_id", q.get("image_id"))
        questions_by_img[img_id].append(q)

    # Parse image blocks (every 16 records = 1 pair)
    pairs = []
    num_blocks = len(images) // RECORDS_PER_PAIR

    for block_idx in range(num_blocks):
        base = block_idx * RECORDS_PER_PAIR
        pair_record = images[base]  # offset +0: pair-level
        t1_record = images[base + 1]  # offset +1: T1
        t2_record = images[base + 2]  # offset +2: T2

        file_name = pair_record.get("file_name", pair_record.get("filename", ""))
        pair_img_id = pair_record.get("id", pair_record.get("img_id"))
        t1_img_id = t1_record.get("id", t1_record.get("img_id"))
        t2_img_id = t2_record.get("id", t2_record.get("img_id"))

        pair_data = {
            "file_name": file_name,
            "pair_img_id": pair_img_id,
            "t1_img_id": t1_img_id,
            "t2_img_id": t2_img_id,
            "qa_pairs": [],
        }

        # Collect QA pairs from all 16 image records in this block
        for offset in range(RECORDS_PER_PAIR):
            record = images[base + offset]
            rec_id = record.get("id", record.get("img_id"))
            category = OFFSET_TO_CATEGORY.get(offset, f"offset_{offset}")

            for q in questions_by_img.get(rec_id, []):
                q_id = q.get("id", q.get("question_id"))
                q_text = q.get("question", q.get("text", ""))
                q_type = q.get("type", category)

                # Get answer
                # answers_ids can be a single id or list
                ans_ids = q.get("answers_ids", q.get("answer_ids", []))
                if isinstance(ans_ids, int):
                    ans_ids = [ans_ids]

                for aid in ans_ids:
                    answer_text = answer_by_qid.get(aid, "")
                    if answer_text:
                        pair_data["qa_pairs"].append({
                            "question": q_text,
                            "answer": str(answer_text),
                            "type": str(q_type),
                            "category": category,
                            "question_id": q_id,
                        })
                        break  # Take first valid answer

                # If no answer found via answer_ids, check direct answer field
                if not ans_ids:
                    direct_answer = q.get("answer", "")
                    if direct_answer:
                        pair_data["qa_pairs"].append({
                            "question": q_text,
                            "answer": str(direct_answer),
                            "type": str(q_type),
                            "category": category,
                            "question_id": q_id,
                        })

        pairs.append(pair_data)

    return pairs


def detect_second_image_folders(second_root: str) -> Tuple[str, str]:
    """Detect SECOND's T1/T2 folder names."""
    root = Path(second_root)
    candidates = [
        ("im1", "im2"),
        ("A", "B"),
        ("t1", "t2"),
        ("image1", "image2"),
        ("T1", "T2"),
    ]
    for c1, c2 in candidates:
        if (root / c1).is_dir() and (root / c2).is_dir():
            return c1, c2
    raise FileNotFoundError(
        f"Could not detect T1/T2 folders in {second_root}"
    )


def build_conversation(question: str, answer: str, include_change: bool = True) -> List[Dict]:
    """
    Build a GeoChat conversation entry with <image> and <change> placeholders.

    The template matches GeoChat's expected format:
        human: <image>\n<change>\n{question}
        gpt: {answer}
    """
    if include_change:
        human_value = f"<image>\n<change>\n{question}"
    else:
        human_value = f"<image>\n{question}"

    return [
        {"from": "human", "value": human_value},
        {"from": "gpt", "value": answer},
    ]


def prepare_cdvqa_dataset(
    cdvqa_root: str,
    second_root: str,
    output_dir: str,
    splits: List[str] = None,
    max_qa_per_pair: int = 8,
    change_only: bool = False,
    include_change_token: bool = True,
    seed: int = 42,
) -> Dict[str, str]:
    """
    Convert CDVQA annotations + SECOND images into BiTemporalChangeDataset format.

    Creates one JSON per split with conversation-format entries for Stage 3/4.

    Args:
        cdvqa_root: Path to CDVQA annotation JSONs
        second_root: Path to SECOND dataset (for image paths)
        output_dir: Where to write output JSONs
        splits: Which splits to process (default: ["train", "val"])
        max_qa_per_pair: Max QA pairs per image pair (to limit training cost)
        change_only: If True, keep only change-related questions
        include_change_token: If True, add <change> placeholder for change tokens
        seed: Random seed for QA subsampling

    Returns:
        Dict mapping split name to output JSON path
    """
    os.makedirs(output_dir, exist_ok=True)
    if splits is None:
        splits = ["train", "val"]

    random.seed(seed)

    # Detect SECOND folder structure
    t1_dir, t2_dir = detect_second_image_folders(second_root)
    print(f"SECOND folders: T1={t1_dir}, T2={t2_dir}")

    # Check for label/change mask folders
    root = Path(second_root)
    label1_dir = label2_dir = None
    for l1, l2 in [("label1", "label2"), ("labels1", "labels2"), ("gt1", "gt2")]:
        if (root / l1).is_dir() and (root / l2).is_dir():
            label1_dir, label2_dir = l1, l2
            break

    outputs = {}
    for split in splits:
        print(f"\nProcessing {split} split...")
        try:
            images, questions, answers = load_cdvqa_split(cdvqa_root, split)
        except FileNotFoundError as e:
            print(f"  Skipping {split}: {e}")
            continue

        pairs = parse_cdvqa_pairs(images, questions, answers)
        print(f"  Parsed {len(pairs)} pairs with "
              f"{sum(len(p['qa_pairs']) for p in pairs)} total QA pairs")

        records = []
        skipped = 0
        for pair in pairs:
            fname = pair["file_name"]
            # Verify image exists
            t1_path = os.path.join(t1_dir, fname)
            t2_path = os.path.join(t2_dir, fname)

            if not os.path.exists(os.path.join(second_root, t1_path)):
                skipped += 1
                continue

            qa_list = pair["qa_pairs"]
            if not qa_list:
                continue

            # Filter to change-related questions only
            if change_only:
                change_categories = {
                    "pair", "increase_or_not", "decrease_or_not",
                    "smallest_change_pair", "largest_change_pair",
                    "change_to_what", "change_ratio",
                }
                qa_list = [
                    qa for qa in qa_list
                    if qa["category"] in change_categories
                ]
                if not qa_list:
                    continue

            # Subsample if too many
            if len(qa_list) > max_qa_per_pair:
                qa_list = random.sample(qa_list, max_qa_per_pair)

            # Create one training record per QA pair
            for qa in qa_list:
                record = {
                    "image_t1": t1_path,
                    "image_t2": t2_path,
                    "conversations": build_conversation(
                        qa["question"], qa["answer"],
                        include_change=include_change_token,
                    ),
                    "metadata": {
                        "source": "cdvqa",
                        "split": split,
                        "question_type": qa["type"],
                        "category": qa["category"],
                        "file_name": fname,
                    },
                }

                # Add semantic labels if available
                if label1_dir:
                    record["semantic_t1"] = os.path.join(label1_dir, fname)
                    record["semantic_t2"] = os.path.join(label2_dir, fname)

                # Add change mask if previously generated
                change_mask_path = os.path.join("change_masks", fname)
                if os.path.exists(os.path.join(second_root, change_mask_path)):
                    record["change_mask"] = change_mask_path

                records.append(record)

        if skipped > 0:
            print(f"  Skipped {skipped} pairs (images not found in SECOND)")

        # Shuffle records
        random.shuffle(records)

        out_path = os.path.join(output_dir, f"{split}_cdvqa.json")
        with open(out_path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"  Saved {len(records)} records to {out_path}")
        outputs[split] = out_path

    # Save stats
    stats = {
        "cdvqa_root": cdvqa_root,
        "second_root": second_root,
        "change_only": change_only,
        "max_qa_per_pair": max_qa_per_pair,
        "splits": {
            split: {
                "records": len(json.load(open(outputs[split])))
            }
            for split in outputs
        },
    }
    stats_path = os.path.join(output_dir, "cdvqa_stats.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nStats saved to {stats_path}")

    return outputs


class CDVQADataset:
    """
    CDVQA dataset wrapper for evaluation.

    Loads annotations and provides evaluation-ready (question, answer, image_pair)
    tuples for CDVQA benchmark evaluation.
    """

    def __init__(self, cdvqa_root: str, split: str = "val"):
        self.root = Path(cdvqa_root)
        self.split = split

        images, questions, answers = load_cdvqa_split(cdvqa_root, split)
        self.pairs = parse_cdvqa_pairs(images, questions, answers)
        self.all_qa = []
        for pair in self.pairs:
            for qa in pair["qa_pairs"]:
                self.all_qa.append({
                    "file_name": pair["file_name"],
                    **qa,
                })

    def __len__(self):
        return len(self.all_qa)

    def __getitem__(self, idx) -> Dict:
        return self.all_qa[idx]

    def get_by_type(self, question_type: str) -> List[Dict]:
        """Filter QA pairs by question type/category."""
        return [qa for qa in self.all_qa if qa["category"] == question_type]

    @property
    def num_pairs(self) -> int:
        return len(self.pairs)

    @property
    def question_types(self) -> List[str]:
        return sorted(set(qa["category"] for qa in self.all_qa))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare CDVQA dataset")
    parser.add_argument("--cdvqa_root", type=str, required=True,
                        help="Path to CDVQA annotation JSONs")
    parser.add_argument("--second_root", type=str, required=True,
                        help="Path to SECOND dataset images")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--splits", nargs="+", default=["train", "val"])
    parser.add_argument("--max_qa_per_pair", type=int, default=8)
    parser.add_argument("--change_only", action="store_true",
                        help="Keep only change-related questions")
    parser.add_argument("--no_change_token", action="store_true",
                        help="Omit <change> token (for Stage 3 baseline)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    prepare_cdvqa_dataset(
        cdvqa_root=args.cdvqa_root,
        second_root=args.second_root,
        output_dir=args.output_dir,
        splits=args.splits,
        max_qa_per_pair=args.max_qa_per_pair,
        change_only=args.change_only,
        include_change_token=not args.no_change_token,
        seed=args.seed,
    )
