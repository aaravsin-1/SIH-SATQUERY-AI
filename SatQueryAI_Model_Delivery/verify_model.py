#!/usr/bin/env python3
"""
SatQueryAI — Model Verification & Pipeline Onboarding Suite
Designed for Team Leads & Engineers to verify Stage 4 LoRA and ChangeModule weights.

Usage:
    python verify_model.py
"""

import os
import sys
import time
import json
from typing import List, Dict, Any
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from infer_change import SatQueryAIPipeline


def check_prerequisites(base_model_path: str, lora_path: str, change_ckpt: str) -> bool:
    print("=" * 65)
    print("       SatQueryAI Model Onboarding & Verification Suite       ")
    print("=" * 65)
    print(f"Python Version: {sys.version.split()[0]}")
    
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA Available: {'YES' if cuda_avail else 'NO'}")
    if cuda_avail:
        print(f"GPU Device:     {torch.cuda.get_device_name(0)}")
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Total VRAM:     {vram_gb:.2f} GB")
    else:
        print("⚠️ Warning: Running on CPU. Inference will be slow.")

    print("\nChecking Model Artifacts...")
    all_ok = True

    # 1. Base weights
    if os.path.exists(base_model_path):
        print(f"  ✅ Base GeoChat weights found: {base_model_path}")
    else:
        print(f"  ❌ Base GeoChat weights missing at {base_model_path}")
        print("     To download base weights:")
        print("       git lfs install")
        print("       git clone https://huggingface.co/MBZUAI/geochat-7B checkpoints/geochat-7B")
        all_ok = False

    # 2. Stage 4 LoRA adapters
    adapter_file = os.path.join(lora_path, "adapter_model.safetensors")
    if os.path.exists(adapter_file) or os.path.exists(os.path.join(lora_path, "adapter_model.bin")):
        print(f"  ✅ Stage 4 LoRA adapters found: {lora_path}")
    else:
        print(f"  ❌ LoRA adapter weights missing at {lora_path}")
        all_ok = False

    # 3. Stage 4 ChangeModule
    if os.path.exists(change_ckpt):
        print(f"  ✅ Stage 4 ChangeModule checkpoint found: {change_ckpt}")
    else:
        print(f"  ❌ ChangeModule checkpoint missing at {change_ckpt}")
        all_ok = False

    print("=" * 65)
    return all_ok


def run_verification():
    base_model_path = "./checkpoints/geochat-7B"
    lora_path = "./checkpoints/stage4/lora_best"
    change_ckpt = "./checkpoints/stage4/best.pth"

    if not check_prerequisites(base_model_path, lora_path, change_ckpt):
        print("\n❌ Prerequisites check failed. Please resolve the missing checkpoints before verifying.")
        sys.exit(1)

    print("\nInitializing SatQueryAI Pipeline (4-bit mode)...")
    t0 = time.time()
    try:
        pipeline = SatQueryAIPipeline(
            base_model_path=base_model_path,
            lora_path=lora_path,
            change_ckpt_path=change_ckpt,
            device="cuda" if torch.cuda.is_available() else "cpu",
            load_4bit=True,
        )
    except Exception as e:
        print(f"\n❌ Error initializing pipeline: {e}")
        sys.exit(1)

    load_time = time.time() - t0
    print(f"Pipeline initialized successfully in {load_time:.2f}s.\n")

    # Benchmark test cases
    test_cases = [
        {
            "id": 1,
            "category": "Building Change Detection",
            "t1": "demo_samples/test_sceneA_before.png",
            "t2": "demo_samples/test_sceneA_after.png",
            "prompt": "Have the areas of buildings changed?",
            "expected": "yes",
        },
        {
            "id": 2,
            "category": "Class Invariance (No-Change)",
            "t1": "demo_samples/test_sceneA_before.png",
            "t2": "demo_samples/test_sceneA_after.png",
            "prompt": "Have the areas of water changed?",
            "expected": "no",
        },
        {
            "id": 3,
            "category": "Industrial Expansion",
            "t1": "demo_samples/test_sceneB_before.png",
            "t2": "demo_samples/test_sceneB_after.png",
            "prompt": "Are there changes in the areas of buildings?",
            "expected": "yes",
        },
        {
            "id": 4,
            "category": "Class Invariance (No-Change)",
            "t1": "demo_samples/test_sceneB_before.png",
            "t2": "demo_samples/test_sceneB_after.png",
            "prompt": "Have the areas of water decreased?",
            "expected": "no",
        },
        {
            "id": 5,
            "category": "Semantic Change Attribution",
            "t1": "demo_samples/scene1_before.png",
            "t2": "demo_samples/scene1_after.png",
            "prompt": "What type of change is the largest in the post-change image?",
            "expected": "buildings",
        },
        {
            "id": 6,
            "category": "Vegetation / Land Disturbance",
            "t1": "demo_samples/test_sceneC_before.png",
            "t2": "demo_samples/test_sceneC_after.png",
            "prompt": "Did the area of tree change?",
            "expected": "yes",
        },
    ]

    print("Running Automated Model Verification Benchmark (6 Tests)...")
    print("-" * 65)

    results = []
    passed_count = 0
    os.makedirs("demo_samples/verification_outputs", exist_ok=True)

    for tc in test_cases:
        print(f"Test {tc['id']}/{len(test_cases)}: [{tc['category']}]")
        print(f"  Q: '{tc['prompt']}'")
        
        t_start = time.time()
        res = pipeline.predict(
            image_t1=tc["t1"],
            image_t2=tc["t2"],
            prompt=tc["prompt"],
        )
        elapsed = time.time() - t_start

        predicted = (res["answer"] or "").strip().lower()
        expected = tc["expected"].strip().lower()

        # Save verification heatmap
        out_heat = f"demo_samples/verification_outputs/test_{tc['id']}_heatmap.png"
        res["heatmap_blended"].save(out_heat)

        # Match check
        is_pass = (predicted == expected) or (expected in predicted)
        if is_pass:
            passed_count += 1
            status_str = "PASS ✅"
        else:
            status_str = "FAIL ❌"

        print(f"  Expected: '{tc['expected']}' | Predicted: '{res['answer']}' | Conf: {res['peak_confidence']:.2%} | Time: {elapsed:.2f}s | {status_str}")
        print()

        results.append({
            "id": tc["id"],
            "category": tc["category"],
            "prompt": tc["prompt"],
            "expected": tc["expected"],
            "predicted": res["answer"],
            "peak_confidence": res["peak_confidence"],
            "status": "PASS" if is_pass else "FAIL",
            "time_sec": round(elapsed, 2),
        })

    # Summary Report
    acc = (passed_count / len(test_cases)) * 100.0
    print("=" * 65)
    print("                 VERIFICATION BENCHMARK SUMMARY                 ")
    print("=" * 65)
    print(f"  Total Test Cases: {len(test_cases)}")
    print(f"  Passed:           {passed_count} / {len(test_cases)} ({acc:.1f}%)")
    print(f"  Heatmap Artifacts: demo_samples/verification_outputs/")
    print("-" * 65)

    if acc >= 80.0:
        print("  🎉 VERIFICATION RESULT: MODEL READY FOR PIPELINE ONBOARDING!")
        print("=" * 65)
        sys.exit(0)
    else:
        print("  ⚠️ VERIFICATION RESULT: MODEL ACCURACY BELOW THRESHOLD.")
        print("=" * 65)
        sys.exit(1)


if __name__ == "__main__":
    run_verification()
