"""
SatQueryAI - Bitemporal Change Detection: One-Click Setup & Training
=====================================================================

This script handles everything needed to train the change detection module:
  1. Installs Python dependencies
  2. Downloads SECOND dataset (2.3 GB) from Google Drive
  3. Clones CDVQA dataset from GitHub
  4. Prepares both datasets (generates change masks, conversation records)
  5. Runs the 4-stage training pipeline

Usage:
    # Full setup + Stage 1 training (default):
    python setup_and_train.py

    # Skip downloads if datasets already exist:
    python setup_and_train.py --skip-download

    # Run a specific stage only (assumes data is ready):
    python setup_and_train.py --stage 2 --skip-download

    # Custom GPU / batch size:
    python setup_and_train.py --device cuda:1 --batch-size 2

    # Just prepare data, don't train:
    python setup_and_train.py --prep-only

Requirements:
    - Python 3.10+
    - NVIDIA GPU with >= 6 GB VRAM (8+ GB recommended)
    - ~5 GB disk space for datasets
    - WinRAR or 7-Zip installed (for SECOND dataset extraction on Windows)
    - Internet connection (for initial downloads)

Team: SatQueryAI (SIH)
"""

import argparse
import os
import sys
import subprocess
import shutil
import platform

# ── Paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(SCRIPT_DIR)
SECOND_DIR = os.path.join(PARENT_DIR, "SECOND")
CDVQA_DIR = os.path.join(PARENT_DIR, "CDVQA")
SECOND_PREPARED = os.path.join(SCRIPT_DIR, "data", "second_prepared")
CDVQA_PREPARED = os.path.join(SCRIPT_DIR, "data", "cdvqa_prepared")

# Google Drive file ID for SECOND dataset
SECOND_GDRIVE_ID = "1cTMJJFMHVkFm0AGOQ7txtzqR9eSsdJwt"


def run(cmd, desc=None, check=True):
    """Run a shell command with logging."""
    if desc:
        print(f"\n{'='*60}")
        print(f"  {desc}")
        print(f"{'='*60}")
    print(f"  $ {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=False)
    if check and result.returncode != 0:
        print(f"  [FAILED] Exit code {result.returncode}")
        sys.exit(1)
    return result


def install_dependencies():
    """Install Python dependencies."""
    req_file = os.path.join(SCRIPT_DIR, "requirements_cd.txt")
    run(
        f"{sys.executable} -m pip install -r {req_file}",
        "Installing dependencies",
    )


def download_second():
    """Download and extract SECOND dataset."""
    if os.path.isdir(SECOND_DIR) and os.path.isdir(os.path.join(SECOND_DIR, "im1")):
        print(f"\n  SECOND dataset already exists at {SECOND_DIR}, skipping download.")
        return

    print(f"\n{'='*60}")
    print(f"  Downloading SECOND dataset (~2.3 GB)")
    print(f"{'='*60}")

    os.makedirs(SECOND_DIR, exist_ok=True)
    archive_path = os.path.join(PARENT_DIR, "SECOND_download.rar")

    # Download with gdown
    run(f"{sys.executable} -m gdown {SECOND_GDRIVE_ID} -O {archive_path}")

    # Extract - the file is RAR despite common .zip naming
    print("  Extracting SECOND dataset (RAR archive)...")
    extracted = False

    if platform.system() == "Windows":
        # Try WinRAR
        winrar = r"C:\Program Files\WinRAR\UnRAR.exe"
        if os.path.exists(winrar):
            run(f'"{winrar}" x -o+ "{archive_path}" "{SECOND_DIR}\\"')
            extracted = True
        else:
            # Try 7-Zip
            sevenzip = r"C:\Program Files\7-Zip\7z.exe"
            if os.path.exists(sevenzip):
                run(f'"{sevenzip}" x "{archive_path}" -o"{SECOND_DIR}" -y')
                extracted = True
    else:
        # Linux/Mac
        if shutil.which("unrar"):
            run(f'unrar x -o+ "{archive_path}" "{SECOND_DIR}/"')
            extracted = True
        elif shutil.which("7z"):
            run(f'7z x "{archive_path}" -o"{SECOND_DIR}" -y')
            extracted = True

    if not extracted:
        print("\n  [ERROR] Could not find WinRAR, 7-Zip, or unrar to extract the archive.")
        print(f"  Please manually extract {archive_path} to {SECOND_DIR}/")
        print("  Expected structure: SECOND/im1/, SECOND/im2/, SECOND/label1/, SECOND/label2/")
        sys.exit(1)

    # Handle nested folder (some archives extract into a subfolder)
    for subfolder in ["SECOND", "second"]:
        nested = os.path.join(SECOND_DIR, subfolder)
        if os.path.isdir(nested) and os.path.isdir(os.path.join(nested, "im1")):
            for item in os.listdir(nested):
                src = os.path.join(nested, item)
                dst = os.path.join(SECOND_DIR, item)
                if not os.path.exists(dst):
                    shutil.move(src, dst)
            shutil.rmtree(nested, ignore_errors=True)
            break

    # Clean up archive
    if os.path.exists(archive_path):
        os.remove(archive_path)

    # Verify
    for folder in ["im1", "im2", "label1", "label2"]:
        path = os.path.join(SECOND_DIR, folder)
        if not os.path.isdir(path):
            print(f"  [ERROR] Expected folder not found: {path}")
            print("  Please check the extraction and try again.")
            sys.exit(1)

    count = len(os.listdir(os.path.join(SECOND_DIR, "im1")))
    print(f"  SECOND dataset ready: {count} image pairs")


def download_cdvqa():
    """Clone CDVQA dataset from GitHub."""
    if os.path.isdir(CDVQA_DIR):
        print(f"\n  CDVQA dataset already exists at {CDVQA_DIR}, skipping clone.")
        return

    run(
        f"git clone https://github.com/YZHJessica/CDVQA.git {CDVQA_DIR}",
        "Cloning CDVQA dataset from GitHub",
    )


def prepare_data():
    """Run dataset preparation (generate change masks, conversation records)."""
    # Add project root to path
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)

    # Need to stub geochat to avoid broken import chain
    import types
    if "geochat" not in sys.modules:
        _geochat = types.ModuleType("geochat")
        _geochat.__path__ = [os.path.join(SCRIPT_DIR, "geochat")]
        _geochat.__package__ = "geochat"
        sys.modules["geochat"] = _geochat
        for mod in ["geochat.constants", "geochat.mm_utils", "geochat.conversation",
                     "geochat.model"]:
            sys.modules[mod] = types.ModuleType(mod)
        sys.modules["geochat.constants"].IGNORE_INDEX = -100
        sys.modules["geochat.constants"].IMAGE_TOKEN_INDEX = -200
        sys.modules["geochat.constants"].DEFAULT_IMAGE_TOKEN = "<image>"
        sys.modules["geochat.constants"].DEFAULT_IM_START_TOKEN = "<im_start>"
        sys.modules["geochat.constants"].DEFAULT_IM_END_TOKEN = "<im_end>"

    # ── Prepare SECOND ─────────────────────────────────────────────
    if os.path.isfile(os.path.join(SECOND_PREPARED, "train.json")):
        print(f"\n  SECOND data already prepared at {SECOND_PREPARED}, skipping.")
    else:
        print(f"\n{'='*60}")
        print(f"  Preparing SECOND dataset")
        print(f"{'='*60}")
        from geochat.change_detection.datasets.second import prepare_second_dataset
        prepare_second_dataset(SECOND_DIR, SECOND_PREPARED)

    # ── Create junction/symlink for change_masks ───────────────────
    masks_link = os.path.join(SECOND_DIR, "change_masks")
    masks_target = os.path.join(SECOND_PREPARED, "change_masks")
    if not os.path.exists(masks_link) and os.path.isdir(masks_target):
        print("  Creating symlink for change_masks...")
        if platform.system() == "Windows":
            # Junction on Windows (doesn't require admin)
            subprocess.run(
                f'mklink /J "{masks_link}" "{masks_target}"',
                shell=True, capture_output=True,
            )
        else:
            os.symlink(masks_target, masks_link)

    # ── Prepare CDVQA ──────────────────────────────────────────────
    if os.path.isfile(os.path.join(CDVQA_PREPARED, "train_cdvqa.json")):
        print(f"\n  CDVQA data already prepared at {CDVQA_PREPARED}, skipping.")
    else:
        print(f"\n{'='*60}")
        print(f"  Preparing CDVQA dataset")
        print(f"{'='*60}")
        from geochat.change_detection.datasets.cdvqa import prepare_cdvqa_dataset
        prepare_cdvqa_dataset(CDVQA_DIR, CDVQA_PREPARED, SECOND_DIR)


def run_training(stage, args):
    """Launch training for a specific stage."""
    cmd_parts = [
        sys.executable, "-u", "train_change.py",
        "--device", args.device,
        "--num_workers", "0",
        "--fp16",
        "--log_interval", "50",
    ]

    if stage == 1:
        cmd_parts += [
            "--data_path", os.path.join(SECOND_PREPARED, "train.json"),
            "--val_data_path", os.path.join(SECOND_PREPARED, "val.json"),
            "--image_folder", SECOND_DIR,
            "--output_dir", os.path.join(SCRIPT_DIR, "checkpoints", "stage1"),
            "--training_stage", "1",
            "--epochs", "50",
            "--batch_size", str(args.batch_size),
            "--lr", "1e-4",
            "--loss_type", "focal",
            "--focal_gamma", "2.0",
        ]
    elif stage == 2:
        stage1_ckpt = os.path.join(SCRIPT_DIR, "checkpoints", "stage1", "best.pth")
        if not os.path.isfile(stage1_ckpt):
            print(f"  [ERROR] Stage 1 checkpoint not found: {stage1_ckpt}")
            print("  Run Stage 1 first.")
            sys.exit(1)
        cmd_parts += [
            "--data_path", os.path.join(SECOND_PREPARED, "train.json"),
            "--val_data_path", os.path.join(SECOND_PREPARED, "val.json"),
            "--image_folder", SECOND_DIR,
            "--change_ckpt", stage1_ckpt,
            "--output_dir", os.path.join(SCRIPT_DIR, "checkpoints", "stage2"),
            "--training_stage", "2",
            "--epochs", "30",
            "--batch_size", str(args.batch_size),
            "--lr", "5e-5",
            "--loss_type", "focal",
            "--focal_gamma", "2.0",
        ]
    elif stage == 3:
        stage2_ckpt = os.path.join(SCRIPT_DIR, "checkpoints", "stage2", "best.pth")
        if not os.path.isfile(stage2_ckpt):
            print(f"  [ERROR] Stage 2 checkpoint not found: {stage2_ckpt}")
            sys.exit(1)
        if not args.model_path:
            print("  [ERROR] Stage 3 requires --model-path pointing to GeoChat-7B weights.")
            sys.exit(1)
        cmd_parts += [
            "--data_path", os.path.join(CDVQA_PREPARED, "train_cdvqa.json"),
            "--val_data_path", os.path.join(CDVQA_PREPARED, "val_cdvqa.json"),
            "--image_folder", SECOND_DIR,
            "--model_path", args.model_path,
            "--change_ckpt", stage2_ckpt,
            "--output_dir", os.path.join(SCRIPT_DIR, "checkpoints", "stage3"),
            "--training_stage", "3",
            "--epochs", "10",
            "--batch_size", str(max(1, args.batch_size // 2)),
            "--lr", "2e-5",
            "--grad_accum", "4",
        ]
    elif stage == 4:
        stage3_ckpt = os.path.join(SCRIPT_DIR, "checkpoints", "stage3", "best.pth")
        if not os.path.isfile(stage3_ckpt):
            print(f"  [ERROR] Stage 3 checkpoint not found: {stage3_ckpt}")
            sys.exit(1)
        if not args.model_path:
            print("  [ERROR] Stage 4 requires --model-path pointing to GeoChat-7B weights.")
            sys.exit(1)
        cmd_parts += [
            "--data_path", os.path.join(CDVQA_PREPARED, "train_cdvqa.json"),
            "--val_data_path", os.path.join(CDVQA_PREPARED, "val_cdvqa.json"),
            "--image_folder", SECOND_DIR,
            "--model_path", args.model_path,
            "--change_ckpt", stage3_ckpt,
            "--output_dir", os.path.join(SCRIPT_DIR, "checkpoints", "stage4"),
            "--training_stage", "4",
            "--epochs", "5",
            "--batch_size", "1",
            "--lr", "1e-5",
            "--grad_accum", "8",
            "--lora_r", "16",
            "--lora_alpha", "32",
        ]

    cmd = " ".join(cmd_parts)
    run(cmd, f"Training Stage {stage}")


def main():
    parser = argparse.ArgumentParser(
        description="SatQueryAI Change Detection - Setup & Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python setup_and_train.py                      # Full setup + Stage 1
  python setup_and_train.py --stage 1 2          # Run Stages 1 and 2
  python setup_and_train.py --skip-download       # Skip dataset downloads
  python setup_and_train.py --prep-only           # Only prepare data
  python setup_and_train.py --stage 3 --model-path /path/to/geochat-7b
        """,
    )
    parser.add_argument(
        "--stage", type=int, nargs="+", default=[1],
        help="Training stage(s) to run: 1=binary CD, 2=semantic, 3=alignment, 4=LoRA (default: 1)",
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip dataset downloads (assumes they exist)",
    )
    parser.add_argument(
        "--skip-install", action="store_true",
        help="Skip pip install of dependencies",
    )
    parser.add_argument(
        "--prep-only", action="store_true",
        help="Only download and prepare data, don't train",
    )
    parser.add_argument(
        "--device", default="cuda",
        help="Device to train on (default: cuda)",
    )
    parser.add_argument(
        "--batch-size", type=int, default=4,
        help="Batch size (default: 4, reduce to 2 if OOM)",
    )
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to GeoChat-7B model weights (required for Stage 3/4)",
    )
    args = parser.parse_args()

    print("""
    ############################################################
      SatQueryAI - Bitemporal Change Detection
      Setup & Training Pipeline
    ############################################################
    """)

    # Change to script directory
    os.chdir(SCRIPT_DIR)

    # Step 1: Install deps
    if not args.skip_install:
        install_dependencies()

    # Step 2: Download datasets
    if not args.skip_download:
        download_second()
        download_cdvqa()

    # Step 3: Prepare data
    prepare_data()

    if args.prep_only:
        print("\n  Data preparation complete. Exiting (--prep-only).")
        return

    # Step 4: Train
    for stage in sorted(args.stage):
        if stage not in [1, 2, 3, 4]:
            print(f"  [ERROR] Invalid stage: {stage}. Must be 1-4.")
            sys.exit(1)
        run_training(stage, args)

    print(f"\n  All done! Checkpoints saved to checkpoints/")


if __name__ == "__main__":
    main()
