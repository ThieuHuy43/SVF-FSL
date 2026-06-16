import matplotlib
matplotlib.use('Agg')
import argparse
import os
import yaml
from types import SimpleNamespace
import pandas as pd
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
from src.utils.visualization import (
    plot_performance_curve,
    plot_robustness_chart,
    plot_fusion_weights_dist
)

def dict_to_sns(d):
    if isinstance(d, dict):
        for k, v in d.items():
            d[k] = dict_to_sns(v)
        return SimpleNamespace(**d)
    return d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/plantvillage_5way_1shot.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default='outputs/checkpoints/best.pth', help='Path to checkpoint file')
    parser.add_argument('--test_episodes', type=int, default=10, help='Number of test episodes per evaluation (keep low for speed)')
    args = parser.parse_args()
    
    logger = setup_logger()
    logger.info("Initializing figure generation script...")
    
    with open(args.config, 'r') as f:
        config = dict_to_sns(yaml.safe_load(f))
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    test_split = os.path.join(config.dataset.split_dir, f"{config.dataset.name.lower()}_test.txt")
    if not os.path.exists(test_split):
        open(test_split, 'w').close()
        
    model = SVFFSL(config).to(device)
    load_checkpoint(args.checkpoint, model)
    
    os.makedirs(os.path.join(config.project.output_dir, 'results'), exist_ok=True)
    os.makedirs(os.path.join(config.project.output_dir, 'figures'), exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Evaluate multiple shots for performance curve and CSV table
    # -------------------------------------------------------------
    logger.info("Step 1: Running evaluations for shots K=1 and K=5...")
    shots = [1, 5]
    modes = ['dino_only', 'clip_image_only', 'clip_text_only', 'static', 'adaptive']
    
    original_k_shot = config.fewshot.k_shot
    results_across_shots = []
    
    for shot in shots:
        logger.info(f"Evaluating {shot}-shot setting...")
        config.fewshot.k_shot = shot # Dynamically update config for Evaluator
        loader = get_dataloader(
            config.dataset.root, test_split,
            config.fewshot.n_way, shot, config.fewshot.q_query,
            args.test_episodes, config.dataset.image_size
        )
        
        shot_results = {'shots': shot}
        for mode in modes:
            logger.info(f"  Mode: {mode}")
            model.fusion_mode = mode
            evaluator = Evaluator(model, loader, config, device, logger)
            res = evaluator.evaluate()
            shot_results[mode] = res['mean_acc']
            
            # For K=1 and mode=adaptive, save the plotting data (CM, t-SNE, weights)
            if shot == 1 and mode == 'adaptive':
                logger.info("  Saving detailed evaluation data for adaptive mode (K=1)...")
                
                # Confusion Matrix
                unique_classes = sorted(list(set(res['y_true'])))
                class_names = [f"Class {c}" for c in unique_classes]
                if len(res['class_names_all']) > 0:
                    class_names = res['class_names_all'][0]
                
                cm_path = os.path.join(config.project.output_dir, 'figures', 'cm.png')
                plot_confusion_matrix(res['y_true'], res['y_pred'], class_names, save_path=cm_path)
                
                # t-SNE
                tsne_path = os.path.join(config.project.output_dir, 'figures', 'tsne.png')
                plot_tsne(res['features_concat'], res['y_true'], class_names, save_path=tsne_path)
                
                # Fusion Weights Distribution
                if res['fusion_weights'] is not None:
                    plot_fusion_weights_dist(res['fusion_weights'], os.path.join(config.project.output_dir, 'figures', 'fusion_weights_dist.png'))
                    
        results_across_shots.append(shot_results)
        
    # Compile and save performance curve data
    main_results_csv = os.path.join(config.project.output_dir, 'results', 'main_results.csv')
    df_shots = pd.DataFrame(results_across_shots)
    df_shots.to_csv(main_results_csv, index=False)
    logger.info(f"Saved main results to {main_results_csv}")
    
    # Generate Performance Curve
    plot_performance_curve(main_results_csv, os.path.join(config.project.output_dir, 'figures', 'performance_curve.png'))
    
    # Save formatted Accuracy Comparison CSV Table
    acc_table_path = os.path.join(config.project.output_dir, 'results', 'accuracy_comparison.csv')
    df_table = df_shots.copy()
    for col in modes:
        df_table[col] = df_table[col].apply(lambda x: f"{x * 100:.2f}%")
    df_table.rename(columns={
        'shots': 'Shots',
        'dino_only': 'DINOv2 Proto',
        'clip_image_only': 'CLIP Image Proto',
        'clip_text_only': 'CLIP Text Zero-Shot',
        'static': 'Static Fusion',
        'adaptive': 'Adaptive Fusion (ASVF)'
    }, inplace=True)
    df_table.to_csv(acc_table_path, index=False)
    logger.info(f"Saved formatted accuracy comparison table to {acc_table_path}")
    
    # -------------------------------------------------------------
    # 2. Run Robustness Evaluations and Plot Chart
    # -------------------------------------------------------------
    logger.info("Step 2: Running robustness evaluations...")
    config.fewshot.k_shot = original_k_shot
    corruptions = ['clean', 'gaussian_noise', 'motion_blur', 'low_light', 'random_occlusion', 'jpeg_compression', 'background_clutter']
    model.fusion_mode = 'adaptive'
    robustness_results = []
    
    for c in corruptions:
        logger.info(f"Evaluating corruption: {c}...")
        try:
            loader = get_dataloader(
                config.dataset.root, test_split,
                config.fewshot.n_way, config.fewshot.k_shot, config.fewshot.q_query,
                args.test_episodes, config.dataset.image_size,
                corruption=c
            )
        except Exception as e:
            logger.error(f"Failed to load dataset for corruption {c}: {e}")
            continue
            
        evaluator = Evaluator(model, loader, config, device, logger)
        res = evaluator.evaluate()
        robustness_results.append({
            'corruption': c,
            'accuracy': res['mean_acc'],
            'ci': res['ci_acc']
        })
        
    robust_results_csv = os.path.join(config.project.output_dir, 'results', 'robustness_results.csv')
    df_robust = pd.DataFrame(robustness_results)
    df_robust.to_csv(robust_results_csv, index=False)
    logger.info(f"Saved robustness results to {robust_results_csv}")
    
    # Generate Robustness Bar Chart
    plot_robustness_chart(robust_results_csv, os.path.join(config.project.output_dir, 'figures', 'robustness_chart.png'))
    
    logger.info("All 6 figures and tables successfully generated and saved to outputs/figures/ and outputs/results/!")

if __name__ == "__main__":
    main()
