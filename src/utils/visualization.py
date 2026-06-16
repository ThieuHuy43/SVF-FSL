import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def plot_performance_curve(results_path, save_path="outputs/figures/performance_curve.png"):
    """
    Plots accuracy vs. few-shot settings (shots).
    results_path: path to CSV with columns ['shots', 'dino_only', 'clip_image_only', 'clip_text_only', 'static', 'adaptive']
    """
    if not os.path.exists(results_path):
        print(f"Results CSV not found: {results_path}")
        return
        
    df = pd.read_csv(results_path)
    
    plt.figure(figsize=(9, 6))
    
    # Harmonious color palette
    colors = {
        'dino_only': '#1f77b4',       # Steel Blue
        'clip_image_only': '#2ca02c', # Forest Green
        'clip_text_only': '#9467bd',  # Royal Purple
        'static': '#ff7f0e',           # Dark Orange
        'adaptive': '#d62728'         # Crimson Red
    }
    
    labels = {
        'dino_only': 'DINOv2 Proto',
        'clip_image_only': 'CLIP Image Proto',
        'clip_text_only': 'CLIP Text Zero-Shot',
        'static': 'Static Fusion',
        'adaptive': 'Adaptive Fusion (ASVF)'
    }
    
    for col in colors.keys():
        if col in df.columns:
            plt.plot(
                df['shots'], 
                df[col] * 100, 
                marker='o', 
                linewidth=2.5, 
                markersize=8,
                color=colors[col], 
                label=labels[col]
            )
            
    plt.xlabel('Number of Shots (K)', fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('few-shot recognition performance across shots', fontsize=14, fontweight='normal', pad=15)
    plt.xticks(df['shots'])
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(loc='lower right', frameon=True, shadow=True, facecolor='white', edgecolor='none')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Performance curve saved to {save_path}")

def plot_robustness_chart(results_path, save_path="outputs/figures/robustness_chart.png"):
    """
    Plots bar chart of accuracy under different image corruptions.
    results_path: path to CSV with columns ['corruption', 'accuracy', 'ci', 'macro_f1']
    """
    if not os.path.exists(results_path):
        print(f"Robustness results CSV not found: {results_path}")
        return
        
    df = pd.read_csv(results_path)
    
    plt.figure(figsize=(10, 6))
    
    # Map raw names to user-friendly titles
    rename_dict = {
        'clean': 'Clean',
        'gaussian_noise': 'Gaussian Noise',
        'motion_blur': 'Motion Blur',
        'low_light': 'Low Light',
        'random_occlusion': 'Occlusion',
        'jpeg_compression': 'JPEG Comp.',
        'background_clutter': 'BG Clutter'
    }
    
    df['display_name'] = df['corruption'].map(rename_dict).fillna(df['corruption'])
    
    # Custom harmonious color bar chart
    bar_colors = ['#2b5c8f' if c == 'clean' else '#d9534f' for c in df['corruption']]
    
    bars = plt.bar(
        df['display_name'], 
        df['accuracy'] * 100, 
        yerr=df['ci'] * 100,
        color=bar_colors, 
        edgecolor='black',
        capsize=6,
        alpha=0.85,
        width=0.6
    )
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0, 
            height + 1.5, 
            f'{height:.1f}%', 
            ha='center', 
            va='bottom', 
            fontsize=10, 
            fontweight='bold'
        )
        
    plt.ylabel('Test Accuracy (%)', fontsize=12, fontweight='bold', labelpad=10)
    plt.xlabel('Image Corruption Type', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('robustness evaluation under image corruptions (asvf)', fontsize=14, fontweight='normal', pad=15)
    plt.ylim(0, 110)
    plt.grid(True, axis='y', linestyle='--', alpha=0.5)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Robustness chart saved to {save_path}")

def plot_fusion_weights_dist(weights, save_path="outputs/figures/fusion_weights_dist.png"):
    """
    Plots the distribution (histograms) of alpha, beta, gamma weights.
    weights: NumPy array of shape [M, 3] representing [alpha, beta, gamma]
    """
    if weights is None or len(weights) == 0:
        print("No fusion weights data provided for plotting.")
        return
        
    plt.figure(figsize=(8, 6))
    
    alpha = weights[:, 0]
    beta = weights[:, 1]
    gamma = weights[:, 2]
    
    # Plot histograms
    plt.hist(alpha, bins=25, alpha=0.6, label=r'$\alpha$ (DINOv2 Visual)', color='#1f77b4', edgecolor='black', linewidth=0.5)
    plt.hist(beta, bins=25, alpha=0.6, label=r'$\beta$ (CLIP Visual)', color='#2ca02c', edgecolor='black', linewidth=0.5)
    plt.hist(gamma, bins=25, alpha=0.6, label=r'$\gamma$ (CLIP Text)', color='#ff7f0e', edgecolor='black', linewidth=0.5)
    
    plt.xlabel('Weight Contribution Value', fontsize=12, fontweight='bold', labelpad=10)
    plt.ylabel('Frequency (Query Instances)', fontsize=12, fontweight='bold', labelpad=10)
    plt.title('distribution of adaptive semantic-visual fusion weights', fontsize=14, fontweight='normal', pad=15)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend(fontsize=11, frameon=True, shadow=True, loc='upper right')
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Fusion weights distribution saved to {save_path}")
