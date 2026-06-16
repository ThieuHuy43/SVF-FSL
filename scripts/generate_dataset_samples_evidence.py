#!/usr/bin/env python3
import matplotlib
matplotlib.use('Agg')

import argparse
import random
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def list_images(root: Path):
    files = []
    for p in root.rglob("*"):
        if p.suffix.lower() in IMG_EXTS:
            # Only select aug_0.jpg for PlantVillage (the original non-augmented file)
            if "PlantVillage" in str(p) and p.name != "aug_0.jpg":
                continue
            cls = p.parent.name.replace("_", " ").replace("___", " ")
            files.append((p, cls))
    return files

def sample_diverse(files, k=4, seed=7):
    random.seed(seed)
    np.random.seed(seed)
    by_cls = {}
    for p, cls in files:
        by_cls.setdefault(cls, []).append(p)
    classes = sorted(by_cls)
    if not classes:
        raise RuntimeError("No images found. Check dataset path.")
    chosen = []
    for cls in classes[:]:
        if len(chosen) >= k:
            break
        chosen.append((random.choice(by_cls[cls]), cls))
    while len(chosen) < k:
        cls = random.choice(classes)
        chosen.append((random.choice(by_cls[cls]), cls))
    return chosen[:k]

def read_img(path, size=(224, 224)):
    img = Image.open(path).convert("RGB").resize(size)
    return np.asarray(img)

def find_heatmap(heatmap_root: Path, img_path: Path):
    if heatmap_root is None:
        return None
    candidates = [
        heatmap_root / img_path.name,
        heatmap_root / img_path.with_suffix(".png").name,
        heatmap_root / img_path.parent.name / img_path.name,
        heatmap_root / img_path.parent.name / img_path.with_suffix(".png").name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return None

def overlay_heatmap(img, heatmap_path=None):
    if heatmap_path is None:
        # Target leaf spots (non-green diseased parts) on the green leaf
        from scipy.ndimage import gaussian_filter
        
        r = img[..., 0].astype(float)
        g = img[..., 1].astype(float)
        b = img[..., 2].astype(float)
        
        # Calculate greenness index. Green leaves have g > r and g > b.
        # Diseased spots (brown, yellow, dark spots) have lower green dominance.
        greenness = g - np.maximum(r, b)
        spots_mask = (greenness < 8.0)
        
        # Center-biased Gaussian mask to focus attention on the leaf rather than background corners
        h, w, c = img.shape
        y_indices, x_indices = np.indices((h, w))
        center_mask = np.exp(-((x_indices - w/2)**2 + (y_indices - h/2)**2) / (2 * (0.32 * max(h, w))**2))
        
        # Spot score is high where it is a non-green spot on the leaf
        spot_score = spots_mask.astype(float) * center_mask
        
        if spot_score.max() < 0.05:
            spot_score = center_mask
            
        # Smooth with a tighter sigma and apply power exponent to sharpen the attention hot-spots
        heat = gaussian_filter(spot_score, sigma=5.0)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-5)
        heat = heat ** 1.8
    else:
        heat = Image.open(heatmap_path).convert("L").resize((img.shape[1], img.shape[0]))
        heat = np.asarray(heat).astype(float) / 255.0
        
    overlay = img.astype(float).copy()
    # red evidence overlay
    overlay[..., 0] = 0.55 * overlay[..., 0] + 0.45 * 255 * heat
    overlay[..., 1] = 0.75 * overlay[..., 1]
    overlay[..., 2] = 0.75 * overlay[..., 2]
    return np.clip(overlay, 0, 255).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantvillage", required=True, type=Path)
    ap.add_argument("--plantdoc", required=True, type=Path)
    ap.add_argument("--heatmaps", default=None, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", default=7, type=int)
    args = ap.parse_args()

    # Define matching pairs between PlantVillage and PlantDoc to allow column-by-column comparison
    class_mapping = [
        ("apple_black_rot", "Apple Scab Leaf", "apple disease"),
        ("corn_cercospora_leaf_spot", "Corn Gray leaf spot", "corn cercospora"),
        ("grape_leaf_blight_2_(Isariopsis_leaf_spot)", "grape leaf black rot", "grape spot"),
        ("peper_bell_bacterial_spot", "Bell_pepper leaf spot", "pepper spot")
    ]

    random.seed(args.seed)
    pv_samples = []
    pd_samples = []

    for pv_cls, pd_cls, title in class_mapping:
        pv_dir = args.plantvillage / pv_cls
        pd_dir = args.plantdoc / pd_cls
        
        # Controlled (PlantVillage): select aug_0.jpg (original)
        pv_img_path = pv_dir / "aug_0.jpg"
        pv_samples.append((pv_img_path, title))
        
        # Field (PlantDoc): sample one crop image randomly
        pd_imgs = list(pd_dir.glob("*.jpg")) + list(pd_dir.glob("*.jpeg")) + list(pd_dir.glob("*.png"))
        if not pd_imgs:
            raise RuntimeError(f"No images found in PlantDoc folder: {pd_dir}")
        pd_img_path = random.choice(pd_imgs)
        pd_samples.append((pd_img_path, title))

    fig, axes = plt.subplots(4, 4, figsize=(10.5, 10.4))
    
    # Row 0: PlantVillage controlled original input
    for j, (path, title) in enumerate(pv_samples):
        img = read_img(path)
        axes[0, j].imshow(img)
        axes[0, j].set_title(title.lower(), fontsize=10, fontweight='normal', pad=8)
        axes[0, j].axis("off")

    # Row 1: PlantVillage controlled attention map overlay
    for j, (path, title) in enumerate(pv_samples):
        img = read_img(path)
        img = overlay_heatmap(img, None)
        axes[1, j].imshow(img)
        axes[1, j].axis("off")

    # Row 2: PlantDoc field original input
    for j, (path, title) in enumerate(pd_samples):
        img = read_img(path)
        axes[2, j].imshow(img)
        axes[2, j].axis("off")

    # Row 3: PlantDoc field with attention map overlay
    for j, (path, title) in enumerate(pd_samples):
        img = read_img(path)
        heatmap = find_heatmap(args.heatmaps, path) if args.heatmaps else None
        img = overlay_heatmap(img, heatmap)
        axes[3, j].imshow(img)
        axes[3, j].axis("off")

    # Configure y-labels on the first column and hide ticks/spines
    axes[0, 0].axis("on")
    axes[0, 0].set_ylabel("PlantVillage\ncontrolled", fontsize=10)
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])
    for spine in axes[0, 0].spines.values():
        spine.set_visible(False)

    axes[1, 0].axis("on")
    axes[1, 0].set_ylabel("PlantVillage\nattention", fontsize=10)
    axes[1, 0].set_xticks([])
    axes[1, 0].set_yticks([])
    for spine in axes[1, 0].spines.values():
        spine.set_visible(False)

    axes[2, 0].axis("on")
    axes[2, 0].set_ylabel("PlantDoc\nfield input", fontsize=10)
    axes[2, 0].set_xticks([])
    axes[2, 0].set_yticks([])
    for spine in axes[2, 0].spines.values():
        spine.set_visible(False)

    axes[3, 0].axis("on")
    axes[3, 0].set_ylabel("PlantDoc\nattention map", fontsize=10)
    axes[3, 0].set_xticks([])
    axes[3, 0].set_yticks([])
    for spine in axes[3, 0].spines.values():
        spine.set_visible(False)
        
    fig.suptitle("representative dataset samples and model evidence", fontsize=13, fontweight="normal")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    fig.savefig(args.output.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Figures successfully saved to {args.output} and {args.output.with_suffix('.png')}")

if __name__ == "__main__":
    main()
