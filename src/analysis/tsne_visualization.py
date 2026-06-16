import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np
import os

def plot_tsne(features, labels, class_names, save_path="outputs/figures/tsne.png"):
    """
    Generates a t-SNE plot for given features and labels.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Run t-SNE
    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)
    
    plt.figure(figsize=(10, 8))
    unique_labels = np.unique(labels)
    
    for l in unique_labels:
        idx = labels == l
        plt.scatter(features_2d[idx, 0], features_2d[idx, 1], label=class_names[l], alpha=0.7)
        
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.title("t-sne visualization of image features", fontsize=12, fontweight='normal')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
