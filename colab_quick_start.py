#!/usr/bin/env python3
"""
Quick start script for Google Colab training
"""

import os
import subprocess
import sys

def install_dependencies():
    """Install all required packages"""
    print("📦 Installing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "torch", "torchaudio", "accelerate", "loguru", "pandas", "soundfile", "tqdm"])
    print("✅ Dependencies installed!")

def run_command(cmd, description):
    print(f"\n🔄 {description}")
    print(f"Command: {cmd}")
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if result.returncode == 0:
        print("✅ Success!")
        print(result.stdout)
    else:
        print("❌ Error!")
        print(result.stderr)
    return result.returncode == 0

def main():
    print("🚀 Starting Children's Speech Recognition Training on Colab")
    
    # Step 0: Install dependencies
    install_dependencies()
    
    # Step 1: Build vocabulary
    if not run_command(
        "python submission_src/build_vocab.py --train_manifest Competition_Data/train_phon_transcripts.jsonl --out outputs/shared_vocab.json",
        "Building shared vocabulary..."
    ):
        return
    
    # Step 2: Start training
    if not run_command(
        "python submission_src/train_ctc.py --arch wavlm --fold 0 --epochs 1 --train_bs 4 --eval_bs 4 --vocab_path outputs/shared_vocab.json --output_dir outputs/ctc --eval_steps 200 --save_steps 200 --no_augment",
        "Starting training..."
    ):
        return
    
    print("\n🎉 Training completed!")

if __name__ == "__main__":
    main()
