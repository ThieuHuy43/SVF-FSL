import os
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder
from .transforms import DualTransform
from .episodic_sampler import EpisodicSampler
from src.analysis.robustness_test import RobustnessCorruptions

class FewShotPlantDataset(Dataset):
    """
    Dataset wrapper that works with EpisodicSampler.
    Supports ImageFolder format and text splits.
    """
    def __init__(self, root, split_file=None, image_size=224, corruption=None):
        self.root = root
        self.transform = DualTransform(image_size)
        self.corruption = corruption
        
        # Base ImageFolder to get classes and paths
        self.dataset = ImageFolder(root)
        self.class_to_idx = self.dataset.class_to_idx
        self.classes = self.dataset.classes
        
        # Filter by split if provided
        self.samples = []
        if split_file and os.path.exists(split_file):
            with open(split_file, 'r') as f:
                allowed_classes = [line.strip() for line in f.readlines() if line.strip()]
            
            # Map allowed class names to indices
            allowed_indices = [self.class_to_idx[c] for c in allowed_classes if c in self.class_to_idx]
            
            for path, target in self.dataset.samples:
                if target in allowed_indices:
                    self.samples.append((path, target))
                    
            # Remap targets to contiguous indices for the current split
            unique_targets = sorted(list(set([t for p, t in self.samples])))
            self.target_mapping = {old: new for new, old in enumerate(unique_targets)}
            self.samples = [(p, self.target_mapping[t]) for p, t in self.samples]
            self.split_classes = [self.classes[old] for new, old in sorted([(v, k) for k, v in self.target_mapping.items()])]
        else:
            self.samples = self.dataset.samples
            self.split_classes = self.classes

        self.targets = [s[1] for s in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        img = Image.open(path).convert('RGB')
        
        # Apply corruption if specified
        if self.corruption:
            img = RobustnessCorruptions.apply(img, self.corruption)
            
        if self.transform is not None:
            img = self.transform(img)
            
        return img, target, self.split_classes[target]

def get_dataloader(root, split_file, n_way, k_shot, q_query, n_episodes, image_size=224, num_workers=0, corruption=None):
    """
    Creates a DataLoader that yields N-way K-shot episodes.
    """
    dataset = FewShotPlantDataset(root, split_file, image_size, corruption=corruption)
    sampler = EpisodicSampler(dataset.targets, n_way, k_shot, q_query, n_episodes)
    
    # Batch size is 1 episode. The sampler already yields all indices for 1 episode.
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return loader
