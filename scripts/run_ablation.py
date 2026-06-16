import argparse
import os
import yaml
from types import SimpleNamespace
import pandas as pd
import torch

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logger
from src.utils.checkpoint import load_checkpoint
from src.datasets.plant_dataset import get_dataloader
from src.models.svf_fsl import SVFFSL
from src.engine.evaluator import Evaluator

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
    parser.add_argument('--test_episodes', type=int, default=None, help='Override test episodes')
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
    
    modes = ['dino_only', 'clip_image_only', 'clip_text_only', 'static', 'adaptive']
    results_list = []
    
    logger.info(f"Running ablation study on config {args.config}")
    for mode in modes:
        logger.info(f"--- Testing fusion mode: {mode} ---")
        model.fusion_mode = mode
        
        evaluator = Evaluator(model, test_loader, config, device, logger)
        results = evaluator.evaluate()
        
        results_list.append({
            'mode': mode,
            'accuracy': results['mean_acc'],
            'ci': results['ci_acc'],
            'macro_f1': results['mean_f1']
        })
        
    os.makedirs(os.path.join(config.project.output_dir, 'results'), exist_ok=True)
    df = pd.DataFrame(results_list)
    ablation_path = os.path.join(config.project.output_dir, 'results', 'ablation_results.csv')
    df.to_csv(ablation_path, index=False)
    logger.info(f"Ablation study completed. Results saved to {ablation_path}")

if __name__ == "__main__":
    main()
