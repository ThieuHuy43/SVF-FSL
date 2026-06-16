import torch
import numpy as np

class EpisodicSampler(torch.utils.data.Sampler):
    """
    Samples N-way K-shot + Q-query episodes from a dataset.
    """
    def __init__(self, labels, n_way, k_shot, q_query, n_episodes):
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.n_episodes = n_episodes
        
        # Mapping from class to indices
        self.classes = list(set(labels))
        self.indices_per_class = {c: [] for c in self.classes}
        for i, label in enumerate(labels):
            self.indices_per_class[label].append(i)
            
        # Ensure we have enough samples per class
        min_samples = min(len(indices) for indices in self.indices_per_class.values())
        if min_samples < k_shot + q_query:
            raise ValueError(f"Not enough samples for K-shot ({k_shot}) + Q-query ({q_query}). Min samples found: {min_samples}")

    def __len__(self):
        return self.n_episodes

    def __iter__(self):
        for _ in range(self.n_episodes):
            batch = []
            classes = np.random.choice(self.classes, self.n_way, replace=False)
            
            for c in classes:
                l = self.indices_per_class[c]
                # Sample K + Q indices for this class without replacement
                indices = np.random.choice(l, self.k_shot + self.q_query, replace=False)
                batch.append(indices)
                
            # batch has shape [n_way, k_shot + q_query]
            batch = np.array(batch)
            
            # Extract support and query sets
            # For each class, the first k_shot are support, the rest are query
            support_indices = batch[:, :self.k_shot].flatten()
            query_indices = batch[:, self.k_shot:].flatten()
            
            # Yield support indices followed by query indices
            yield np.concatenate([support_indices, query_indices])
