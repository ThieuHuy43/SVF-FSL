You are an expert Machine Learning Engineer and Research Engineer. Please generate a complete, clean, reproducible PyTorch codebase for the research project:

**SVF-FSL: Semantic-Visual Feature Fusion with DINOv2 and CLIP for Few-Shot Plant Disease Recognition**

The goal is to implement a few-shot plant disease recognition framework that combines DINOv2 visual features, CLIP image features, and CLIP text prompt features using an Adaptive Semantic-Visual Fusion module.

Please create a full project with the following requirements.

---

# 1. Project Objective

Implement a parameter-efficient few-shot learning framework for plant disease recognition.

The model should use:

1. **DINOv2 image encoder** as a strong self-supervised visual representation branch.
2. **CLIP image encoder** as a semantic-aligned image representation branch.
3. **CLIP text encoder** to generate class-level textual prototypes from disease-aware prompts.
4. **Adaptive Semantic-Visual Fusion module**, named **ASVF**, to dynamically combine:

   * DINOv2 visual prototype similarity
   * CLIP image prototype similarity
   * CLIP text-image similarity

The final framework should be called:

```text
SVF-FSL
```

Full name:

```text
Semantic-Visual Fusion for Few-Shot Learning
```

---

# 2. Expected Project Structure

Generate the project with this structure:

```text
SVF-FSL/
│
├── README.md
├── requirements.txt
├── configs/
│   ├── plantvillage_5way_1shot.yaml
│   ├── plantvillage_5way_5shot.yaml
│   ├── plantdoc_5way_1shot.yaml
│   └── cross_domain.yaml
│
├── data/
│   ├── README.md
│   └── splits/
│       ├── plantvillage_train.txt
│       ├── plantvillage_val.txt
│       ├── plantvillage_test.txt
│       ├── plantdoc_train.txt
│       ├── plantdoc_val.txt
│       └── plantdoc_test.txt
│
├── src/
│   ├── __init__.py
│   │
│   ├── datasets/
│   │   ├── __init__.py
│   │   ├── plant_dataset.py
│   │   ├── episodic_sampler.py
│   │   └── transforms.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── dinov2_encoder.py
│   │   ├── clip_encoder.py
│   │   ├── prompt_builder.py
│   │   ├── fusion.py
│   │   └── svf_fsl.py
│   │
│   ├── engine/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── evaluator.py
│   │   └── fewshot_episode.py
│   │
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── metrics.py
│   │   ├── logger.py
│   │   ├── seed.py
│   │   ├── checkpoint.py
│   │   └── visualization.py
│   │
│   └── analysis/
│       ├── tsne_visualization.py
│       ├── confusion_matrix.py
│       └── robustness_test.py
│
├── scripts/
│   ├── train.py
│   ├── eval.py
│   ├── extract_features.py
│   ├── run_ablation.py
│   ├── run_robustness.py
│   └── generate_figures.py
│
├── outputs/
│   ├── checkpoints/
│   ├── logs/
│   ├── results/
│   └── figures/
│
└── notebooks/
    └── demo_inference.ipynb
```

---

# 3. Dataset Requirements

Implement a flexible dataset loader for plant disease datasets stored in ImageFolder-style format:

```text
dataset_root/
├── class_1/
│   ├── image_001.jpg
│   ├── image_002.jpg
│   └── ...
├── class_2/
│   ├── image_001.jpg
│   └── ...
└── ...
```

The code should support:

* PlantVillage
* PlantDoc
* Any custom plant disease dataset in ImageFolder format

The dataset loader must:

1. Read images and labels.
2. Support train/val/test class splits.
3. Support episodic few-shot sampling.
4. Generate N-way K-shot episodes.
5. Return:

   * support images
   * support labels
   * query images
   * query labels
   * class names

Few-shot settings:

```text
5-way 1-shot
5-way 2-shot
5-way 5-shot
5-way 10-shot
5-way 16-shot
10-way 1-shot
10-way 5-shot
```

Each episode should contain:

```text
N classes
K support images per class
Q query images per class
```

Default:

```text
N = 5
K = 1 or 5
Q = 15
episodes = 600 or 1000
```

---

# 4. Model Architecture

Implement the following framework.

## 4.1 DINOv2 Visual Branch

Use pretrained DINOv2 from either:

```python
torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
```

or HuggingFace/timm if more stable.

The DINOv2 branch should output a normalized image feature:

```python
f_D = E_D(x)
```

For support images of class c, compute visual prototype:

```python
p_c_D = mean(E_D(x_i^c))
```

For query image:

```python
q_D = E_D(x_q)
```

Compute cosine similarity:

```python
s_D = cosine_similarity(q_D, p_c_D)
```

---

## 4.2 CLIP Image Branch

Use pretrained CLIP, preferably:

```python
open_clip
```

or:

```python
from transformers import CLIPModel, CLIPProcessor
```

The CLIP image branch should output:

```python
f_C = E_C_img(x)
```

For support images of class c:

```python
p_c_C = mean(E_C_img(x_i^c))
```

For query image:

```python
q_C = E_C_img(x_q)
```

Compute cosine similarity:

```python
s_C = cosine_similarity(q_C, p_c_C)
```

---

## 4.3 CLIP Text Branch

Implement a prompt builder for plant disease class names.

For a class such as:

```text
Tomato Early Blight
```

Generate multiple disease-aware prompts:

```text
a photo of a tomato leaf with early blight disease
a close-up image of a tomato leaf affected by early blight
a diseased tomato leaf showing symptoms of early blight
a field image of a tomato leaf infected with early blight
a plant disease image of tomato early blight
```

Encode prompts using CLIP text encoder:

```python
t_c = mean(E_C_text(prompt_i))
```

Normalize text prototypes.

For query image CLIP feature:

```python
q_C = E_C_img(x_q)
```

Compute text-image similarity:

```python
s_T = cosine_similarity(q_C, t_c)
```

---

## 4.4 Projection Layers

DINOv2 and CLIP may have different feature dimensions.

Implement projection heads:

```python
DINO feature dim -> common_dim
CLIP image feature dim -> common_dim
CLIP text feature dim -> common_dim
```

Default:

```python
common_dim = 512
```

Each projection head should be:

```text
Linear -> LayerNorm -> GELU -> Linear
```

or a simpler linear projection if specified in config.

Normalize all features after projection.

---

## 4.5 Adaptive Semantic-Visual Fusion Module

Implement the ASVF module.

Inputs:

```python
q_D
q_C
s_D
s_C
s_T
```

The module should predict adaptive weights:

```python
alpha, beta, gamma = softmax(MLP(concat(q_D, q_C)))
```

Then compute final class score:

```python
s_final = alpha * s_D + beta * s_C + gamma * s_T
```

Constraints:

```python
alpha + beta + gamma = 1
alpha, beta, gamma >= 0
```

Return:

```python
final_logits
fusion_weights
individual_scores
```

The fusion module should be implemented in:

```text
src/models/fusion.py
```

---

## 4.6 Full SVF-FSL Model

Implement class:

```python
class SVFFSL(nn.Module):
```

It should support:

```python
forward_episode(
    support_images,
    support_labels,
    query_images,
    class_names
)
```

Return:

```python
{
    "logits": logits,
    "fusion_weights": weights,
    "scores_dino": s_D,
    "scores_clip_image": s_C,
    "scores_clip_text": s_T
}
```

The model should support the following modes:

```text
dino_only
clip_image_only
clip_text_only
dino_clip_static_fusion
dino_clip_text_static_fusion
adaptive_fusion
```

---

# 5. Training Strategy

Use parameter-efficient training.

Default:

```text
Freeze DINOv2 backbone
Freeze CLIP image encoder
Freeze CLIP text encoder
Train only:
- projection layers
- ASVF fusion module
- optional temperature parameter
```

Training loss:

```python
CrossEntropyLoss(logits, query_labels)
```

Optional consistency loss:

```python
L_consistency = MSE(softmax(scores_dino), softmax(scores_clip_image))
```

Total loss:

```python
L_total = L_ce + eta * L_consistency
```

Default:

```python
eta = 0.0
```

The trainer should support:

* mixed precision training
* gradient clipping
* checkpoint saving
* early stopping
* logging to CSV and TensorBoard
* reproducible random seeds

---

# 6. Evaluation

Implement evaluation scripts for:

## 6.1 Main Few-Shot Evaluation

Report:

```text
mean accuracy
95% confidence interval
macro F1-score
```

For:

```text
5-way 1-shot
5-way 2-shot
5-way 5-shot
5-way 10-shot
5-way 16-shot
```

## 6.2 Cross-Domain Evaluation

Support:

```text
PlantVillage -> PlantDoc
PlantDoc -> PlantVillage
```

## 6.3 Ablation Study

Evaluate:

```text
DINOv2 only
CLIP image only
CLIP text only
DINOv2 + CLIP image static fusion
DINOv2 + CLIP image + CLIP text static fusion
Proposed ASVF
```

## 6.4 Robustness Evaluation

Apply corruptions to query images:

```text
Gaussian noise
motion blur
low light
random occlusion
JPEG compression
background clutter simulation
```

Report accuracy under each corruption.

## 6.5 Efficiency Evaluation

Report:

```text
trainable parameters
total parameters
inference time per episode
GPU memory usage
```

---

# 7. Baselines

Implement or provide clear baseline modes for:

```text
ProtoNet + ResNet-12
ProtoNet + ConvNeXt-T
ProtoNet + ViT-B/16
CLIP Zero-shot
CLIP Few-shot Adapter
DINOv2 Proto
DINOv2 + CLIP Static Fusion
Proposed ASVF
```

If implementing all baselines is too large, create modular baseline classes and clear TODO markers. However, the code should run at least the following:

```text
CLIP Zero-shot
DINOv2 Proto
CLIP Image Proto
DINOv2 + CLIP Static Fusion
Proposed ASVF
```

---

# 8. Config System

Use YAML config files.

Each config should contain:

```yaml
project:
  name: SVF-FSL
  output_dir: outputs

dataset:
  name: PlantVillage
  root: /path/to/dataset
  split_dir: data/splits
  image_size: 224

fewshot:
  n_way: 5
  k_shot: 1
  q_query: 15
  train_episodes: 1000
  val_episodes: 300
  test_episodes: 600

model:
  dino_name: dinov2_vits14
  clip_name: ViT-B-32
  common_dim: 512
  fusion: adaptive
  freeze_dino: true
  freeze_clip: true
  use_text_prompts: true
  prompt_ensemble: true

training:
  epochs: 50
  optimizer: AdamW
  lr: 0.0001
  weight_decay: 0.0001
  batch_episodes: 1
  mixed_precision: true
  grad_clip: 1.0
  seed: 42

loss:
  use_consistency: false
  consistency_weight: 0.0
  temperature: 0.07

evaluation:
  metrics:
    - accuracy
    - macro_f1
    - confidence_interval
```

---

# 9. Scripts

Generate the following scripts.

## 9.1 Training

```bash
python scripts/train.py --config configs/plantvillage_5way_1shot.yaml
```

## 9.2 Evaluation

```bash
python scripts/eval.py --config configs/plantvillage_5way_1shot.yaml --checkpoint outputs/checkpoints/best.pth
```

## 9.3 Ablation

```bash
python scripts/run_ablation.py --config configs/plantvillage_5way_5shot.yaml
```

## 9.4 Robustness

```bash
python scripts/run_robustness.py --config configs/plantvillage_5way_5shot.yaml --checkpoint outputs/checkpoints/best.pth
```

## 9.5 Figure Generation

```bash
python scripts/generate_figures.py --results outputs/results/main_results.csv
```

---

# 10. Visualization

Implement functions to generate:

1. Accuracy comparison table as CSV.
2. Performance curve across shots.
3. t-SNE visualization of embeddings.
4. Confusion matrix.
5. Robustness bar chart.
6. Fusion weight distribution plot showing alpha, beta, gamma.

Use matplotlib only.

Do not use seaborn.

Save figures to:

```text
outputs/figures/
```

---

# 11. Code Quality Requirements

The code must be:

* Clean
* Modular
* Reproducible
* Well-commented
* Easy to extend
* Compatible with CUDA and CPU fallback
* Written in Python 3.10+
* Based on PyTorch

Use type hints where helpful.

Add docstrings to all major classes and functions.

Handle errors gracefully, especially:

* missing dataset path
* missing checkpoint
* unsupported backbone
* invalid split file
* class has fewer images than required for K-shot sampling

---

# 12. README Requirements

Generate a detailed README.md containing:

1. Project overview.
2. Method summary.
3. Installation instructions.
4. Dataset preparation.
5. Expected dataset folder structure.
6. How to create splits.
7. Training commands.
8. Evaluation commands.
9. Ablation commands.
10. Robustness test commands.
11. Citation section.
12. Notes about replacing simulated results with real experiments.

---

# 13. Important Implementation Details

Please ensure:

1. Features are L2-normalized before cosine similarity.
2. Support prototypes are computed per class.
3. Query labels are remapped to episode-local class indices.
4. CLIP text features are computed once per episode class and cached if possible.
5. DINOv2 and CLIP transforms are handled properly, since they may require different normalization.
6. If DINOv2 and CLIP require different image preprocessing, maintain separate transformed versions of the same image.
7. The model should work even when text prompts are disabled.
8. The code should support both training and evaluation without changing the source code manually.
9. All paths should be configurable.
10. All outputs should be saved in structured folders.

---

# 14. Expected Output

Please generate all files in the project.

For each file, provide the full code.

Do not provide only snippets.

Make sure the code can run after installing requirements and preparing the dataset.

At the end, include a short checklist explaining:

```text
[ ] Install dependencies
[ ] Prepare dataset
[ ] Edit config paths
[ ] Run training
[ ] Run evaluation
[ ] Run ablation
[ ] Generate figures
```

---

# 15. Additional Notes

The implementation should prioritize correctness and reproducibility over excessive complexity.

If a full implementation of some baseline is too long, provide a working placeholder with a clear explanation and make sure the main proposed method runs successfully.

The most important part is that the following method works end-to-end:

```text
DINOv2 + CLIP Image + CLIP Text + Adaptive Semantic-Visual Fusion
```

Please now generate the complete project code.
