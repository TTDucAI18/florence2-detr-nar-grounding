"""
Florence-2 DETR NAR Grounding Head - Environment Test Script
============================================================
Run this script on your Linux server to quickly verify:
1. GPU availability
2. Dataset folder structure
3. Checkpoint validity (if provided via args)
"""
import argparse
import os
import torch

from config import CFG, print_config
from datasets import check_all_datasets

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt file to verify")
    args = parser.parse_args()

    if args.resume:
        CFG["RESUME_FROM"] = args.resume

    print("\n" + "="*60)
    print(" 1. HARDWARE & CONFIGURATION")
    print("="*60)
    print_config()

    print("\n" + "="*60)
    print(" 2. DATASET PATH VALIDATION")
    print("="*60)
    # This will print OK or MISSING for each required path
    check_all_datasets(CFG)

    print("\n" + "="*60)
    print(" 3. CHECKPOINT VALIDATION")
    print("="*60)
    ckpt_path = CFG.get("RESUME_FROM")
    if ckpt_path:
        if os.path.exists(ckpt_path):
            print(f"  [OK] Checkpoint file exists at: {ckpt_path}")
            try:
                print("  [..] Attempting to read checkpoint header...")
                # weights_only=False may be needed depending on how it was saved, but True is safer for checking
                ckpt = torch.load(ckpt_path, map_location="cpu")
                epoch = ckpt.get("epoch", "unknown")
                step = ckpt.get("global_step", "unknown")
                print(f"  [OK] Checkpoint is valid! (Epoch: {epoch}, Step: {step})")
            except Exception as e:
                print(f"  [ERROR] Failed to load checkpoint. It may be corrupted. Error: {e}")
        else:
            print(f"  [MISSING] Checkpoint file not found at: {ckpt_path}")
    else:
        print("  [SKIP] No checkpoint provided. (Use `python test_env.py --resume /path/to/ckpt.pt` to test)")

    print("\n" + "="*60)
    print(" ALL CHECKS COMPLETED")
    print("="*60)

if __name__ == "__main__":
    main()
