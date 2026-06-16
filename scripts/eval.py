import matplotlib
matplotlib.use('Agg')
import argparse
import os
import yaml
from types import SimpleNamespace
import numpy as np

import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logger
from src.utils.checkpoint import load_checkpoint
from src.datasets.plant_dataset import get_dataloader
from src.models.svf_fsl import SVFFSL
from src.engine.evaluator import Evaluator
from src.analysis.confusion_matrix import plot_confusion_matrix
from src.analysis.tsne_visualization import plot_tsne

def dict_to_sns(d):
    if isinstance(d, dict):
        for k, v in d.items():
            d[k] = dict_to_sns(v)
        return SimpleNamespace(**d)
    return d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint file')
    parser.add_argument('--plot', action='store_true', help='Generate analysis plots')
    parser.add_argument('--test_episodes', type=int, default=None, help='Override test episodes')
    parser.add_argument('--fusion', type=str, default=None, help='Override fusion mode')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config = dict_to_sns(yaml.safe_load(f))
        
    logger = setup_logger()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    test_split = os.path.join(config.dataset.split_dir, f"{config.dataset.name.lower()}_test.txt")
    if not os.path.exists(test_split):
        open(test_split, 'w').close()
        
    test_episodes = args.test_episodes if args.test_episodes is not None else config.fewshot.test_episodes
    
    try:
        test_loader = get_dataloader(
            config.dataset.root, test_split,
            config.fewshot.n_way, config.fewshot.k_shot, config.fewshot.q_query,
            test_episodes, config.dataset.image_size
        )
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        return
        
    model = SVFFSL(config).to(device)
    load_checkpoint(args.checkpoint, model)
    
    if args.fusion is not None:
        model.fusion_mode = args.fusion
        
    evaluator = Evaluator(model, test_loader, config, device, logger)
    results = evaluator.evaluate()
    
    # Save the basic metrics to csv
    os.makedirs(os.path.join(config.project.output_dir, 'results'), exist_ok=True)
    results_path = os.path.join(config.project.output_dir, 'results', 'evaluation_metrics.csv')
    with open(results_path, 'w') as f:
        f.write("metric,value\n")
        f.write(f"mean_acc,{results['mean_acc']}\n")
        f.write(f"ci_acc,{results['ci_acc']}\n")
        f.write(f"mean_f1,{results['mean_f1']}\n")
        f.write(f"ci_f1,{results['ci_f1']}\n")
    logger.info(f"Saved evaluation metrics to {results_path}")
    
    if args.plot:
        # Save evaluation data for figure generation
        npz_path = os.path.join(config.project.output_dir, 'results', 'evaluation_data.npz')
        np.savez(
            npz_path,
            y_true=results['y_true'],
            y_pred=results['y_pred'],
            features_dino=results['features_dino'],
            features_clip=results['features_clip'],
            features_concat=results['features_concat'],
            fusion_weights=results['fusion_weights'] if results['fusion_weights'] is not None else np.array([]),
            class_names_all=np.array(results['class_names_all'], dtype=object)
        )
        logger.info(f"Saved raw evaluation data to {npz_path}")
        
        # 1. Confusion Matrix
        unique_classes = sorted(list(set(results['y_true'])))
        class_names = [f"Class {c}" for c in unique_classes]
        if len(results['class_names_all']) > 0:
            class_names = results['class_names_all'][0]
        
        cm_path = os.path.join(config.project.output_dir, 'figures', 'cm.png')
        plot_confusion_matrix(results['y_true'], results['y_pred'], class_names, save_path=cm_path)
        logger.info(f"Saved Confusion Matrix to {cm_path}")
        
        # 2. t-SNE
        tsne_path = os.path.join(config.project.output_dir, 'figures', 'tsne.png')
        plot_tsne(results['features_concat'], results['y_true'], class_names, save_path=tsne_path)
        logger.info(f"Saved t-SNE plot to {tsne_path}")
        
        # 3. Fusion Weight distribution
        if results['fusion_weights'] is not None:
            import matplotlib.pyplot as plt
            weights = results['fusion_weights']
            plt.figure(figsize=(8, 6))
            alpha = weights[:, 0]
            beta = weights[:, 1]
            gamma = weights[:, 2]
            
            plt.hist(alpha, bins=20, alpha=0.5, label=r'$\alpha$ (DINOv2)', color='blue')
            plt.hist(beta, bins=20, alpha=0.5, label=r'$\beta$ (CLIP Image)', color='green')
            plt.hist(gamma, bins=20, alpha=0.5, label=r'$\gamma$ (CLIP Text)', color='orange')
            
            plt.xlabel('Weight Value')
            plt.ylabel('Frequency')
            plt.title('distribution of adaptive fusion weights', fontsize=14, fontweight='normal')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            
            weights_path = os.path.join(config.project.output_dir, 'figures', 'fusion_weights_dist.png')
            os.makedirs(os.path.dirname(weights_path), exist_ok=True)
            plt.savefig(weights_path, dpi=300)
            plt.close()
            logger.info(f"Saved Fusion Weights distribution to {weights_path}")
