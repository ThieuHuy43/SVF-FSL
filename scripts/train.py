import argparse
import os
import yaml
from types import SimpleNamespace

import torch
from torch.utils.tensorboard import SummaryWriter

import sys
# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.logger import setup_logger
from src.utils.seed import set_seed
from src.datasets.plant_dataset import get_dataloader
from src.models.svf_fsl import SVFFSL
from src.engine.trainer import Trainer

def dict_to_sns(d):
    """Recursively converts dict to SimpleNamespace for dot notation access."""
    if isinstance(d, dict):
        for k, v in d.items():
            d[k] = dict_to_sns(v)
        return SimpleNamespace(**d)
    elif isinstance(d, list):
        return [dict_to_sns(i) for i in d]
    else:
        return d

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    args = parser.parse_args()
    
    with open(args.config, 'r') as f:
        config_dict = yaml.safe_load(f)
    config = dict_to_sns(config_dict)
    
    # Setup logging and directories
    os.makedirs(config.project.output_dir, exist_ok=True)
    logger = setup_logger(save_dir=os.path.join(config.project.output_dir, 'logs'))
    logger.info(f"Loaded config from {args.config}")
    
    set_seed(config.training.seed)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Datasets
    train_split = os.path.join(config.dataset.split_dir, f"{config.dataset.name.lower()}_train.txt")
    val_split = os.path.join(config.dataset.split_dir, f"{config.dataset.name.lower()}_val.txt")
    
    # Create empty split files if they don't exist for dummy testing
    os.makedirs(os.path.dirname(train_split), exist_ok=True)
    if not os.path.exists(train_split):
        open(train_split, 'w').close()
    if not os.path.exists(val_split):
        open(val_split, 'w').close()
        
    try:
        train_loader = get_dataloader(
            config.dataset.root, train_split,
            config.fewshot.n_way, config.fewshot.k_shot, config.fewshot.q_query,
            config.fewshot.train_episodes, config.dataset.image_size
        )
        val_loader = get_dataloader(
            config.dataset.root, val_split,
            config.fewshot.n_way, config.fewshot.k_shot, config.fewshot.q_query,
            config.fewshot.val_episodes, config.dataset.image_size
        )
    except Exception as e:
        logger.error(f"Failed to load dataset: {e}")
        logger.error("Please ensure dataset root exists and splits are populated.")
        return
        
    # Model
    model = SVFFSL(config).to(device)
    
    # Optimizer (only train projection and fusion layers)
    params_to_update = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        params_to_update, 
        lr=config.training.lr, 
        weight_decay=config.training.weight_decay
    )
    
    tb_writer = SummaryWriter(log_dir=os.path.join(config.project.output_dir, 'logs', 'tensorboard'))
    
    # Trainer
    trainer = Trainer(model, train_loader, val_loader, optimizer, config, device, logger, tb_writer)
    trainer.fit()

if __name__ == "__main__":
    main()
