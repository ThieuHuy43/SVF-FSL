# SVF-FSL: Semantic-Visual Feature Fusion for Few-Shot Learning

This repository contains the PyTorch implementation of the SVF-FSL framework for few-shot plant disease recognition.

## 1. Project Overview
SVF-FSL is a parameter-efficient framework that combines DINOv2 visual features, CLIP image features, and CLIP text features using an Adaptive Semantic-Visual Fusion (ASVF) module.

## 2. Installation
```bash
conda create -n svf-fsl python=3.10
conda activate svf-fsl
pip install -r requirements.txt
```

## 3. Dataset Preparation
The code expects datasets in standard `ImageFolder` format:
```
dataset_root/
├── class_1/
│   ├── img1.jpg
│   └── img2.jpg
└── class_2/
```

Create splits in `data/splits/` containing class names for training, validation, and testing.

## 4. Usage

### Training
```bash
python scripts/train.py --config configs/plantvillage_5way_1shot.yaml
```

### Evaluation
```bash
python scripts/eval.py --config configs/plantvillage_5way_1shot.yaml --checkpoint outputs/checkpoints/best.pth
```

### Ablation Study
```bash
python scripts/run_ablation.py --config configs/plantvillage_5way_1shot.yaml
```

### Robustness Test
```bash
python scripts/run_robustness.py --config configs/plantvillage_5way_1shot.yaml --checkpoint outputs/checkpoints/best.pth
```

