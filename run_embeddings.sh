#!/bin/bash
#SBATCH --job-name=lego_embeddings
#SBATCH --output=embeddings_%j.log
#SBATCH --error=embeddings_%j.err
#SBATCH --time=08:00:00
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --partition=gpu

# Load environment
cd ~/Lego_sorter
source ~/lego_env/bin/activate

# Run embedding extraction
python extract_embeddings.py \
    --model ViT-L/14@336px \
    --multi-crop 5 \
    --index dataset_index.json \
    --output embeddings.pt

echo "Embedding extraction complete!"
