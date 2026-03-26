#!/bin/bash
# CPU-optimized training script
echo "Running CPU-optimized training..."

# Use smaller model for testing
python submission_src/train_ctc.py \
    --arch wavlm \
    --fold 0 \
    --num_folds 5 \
    --vocab_path outputs/shared_vocab.json \
    --output_dir outputs/ctc \
    --epochs 1 \
    --lr 2e-5 \
    --train_bs 4 \
    --eval_bs 4 \
    --grad_accum 2 \
    --freeze_steps 400 \
    --eval_steps 100 \
    --save_steps 100 \
    --max_seconds 3.0 \
    --no_augment

echo "Training completed!"
