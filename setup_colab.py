#!/usr/bin/env python3
"""
Setup script for Google Colab - run this first!
"""

import os
import sys
from pathlib import Path

def setup_colab():
    print("🚀 Setting up Children's Speech Recognition for Colab...")
    
    # Install dependencies
    print("📦 Installing dependencies...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "transformers", "torch", "torchaudio", "accelerate", "loguru", "pandas", "soundfile", "tqdm"])
    
    # Check GPU
    import torch
    if torch.cuda.is_available():
        print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("⚠️  No GPU found - training will be very slow!")
    
    # Set up paths
    current_dir = Path.cwd()
    print(f"📁 Current directory: {current_dir}")
    
    # Check required files
    required_files = [
        "Competition_Data/train_phon_transcripts.jsonl",
        "Competition_Data/audio",
        "submission_src/train_ctc.py",
        "submission_src/data.py"
    ]
    
    for file_path in required_files:
        full_path = current_dir / file_path
        if full_path.exists():
            print(f"✅ {file_path}")
        else:
            print(f"❌ {file_path} - NOT FOUND!")
    
    # Create outputs directory
    outputs_dir = current_dir / "outputs"
    outputs_dir.mkdir(exist_ok=True)
    print(f"📂 Created outputs directory: {outputs_dir}")
    
    # Test data loading
    print("\n🧪 Testing data loading...")
    try:
        import sys
        sys.path.append('submission_src')
        from data import PhonCtcDataset, AudioConfig
        import pandas as pd
        
        df = pd.read_json('Competition_Data/train_phon_transcripts.jsonl', lines=True)
        audio_cfg = AudioConfig()
        ds = PhonCtcDataset(df.head(1), audio_cfg=audio_cfg, data_root=Path("Competition_Data"), train=False)
        
        sample = ds[0]
        print(f"✅ Data loading works! Sample shape: {sample['waveform'].shape}")
        print(f"   Text: {sample['text']}")
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
    
    print("\n🎯 Setup complete! You can now run training:")
    print("python colab_quick_start.py")

if __name__ == "__main__":
    setup_colab()
