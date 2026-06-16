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
    
    model = SVFFSL(config).to(device)
    load_checkpoint(args.checkpoint, model)
    
    corruptions = ['clean', 'gaussian_noise', 'motion_blur', 'low_light', 'random_occlusion', 'jpeg_compression', 'background_clutter']
    results_list = []
    
    logger.info(f"Running robustness test using config {args.config} and checkpoint {args.checkpoint}")
    for c in corruptions:
        logger.info(f"--- Testing corruption: {c} ---")
        try:
            test_loader = get_dataloader(
                config.dataset.root, test_split,
                config.fewshot.n_way, config.fewshot.k_shot, config.fewshot.q_query,
                test_episodes, config.dataset.image_size,
                corruption=c
            )
        except Exception as e:
            logger.error(f"Failed to load dataset for corruption {c}: {e}")
            continue
            
        evaluator = Evaluator(model, test_loader, config, device, logger)
        results = evaluator.evaluate()
        
        results_list.append({
            'corruption': c,
            'accuracy': results['mean_acc'],
            'ci': results['ci_acc'],
            'macro_f1': results['mean_f1']
        })
        
    os.makedirs(os.path.join(config.project.output_dir, 'results'), exist_ok=True)
    df = pd.DataFrame(results_list)
    robustness_path = os.path.join(config.project.output_dir, 'results', 'robustness_results.csv')
    df.to_csv(robustness_path, index=False)
    logger.info(f"Robustness study completed. Results saved to {robustness_path}")

if __name__ == "__main__":
    main()
