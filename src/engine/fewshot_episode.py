import torch

def prepare_episode(batch, n_way, k_shot, q_query, device):
    """
    Splits a batch from EpisodicSampler into support and query sets.
    batch: (images_dict, targets, class_names)
    images_dict: {'dino': tensor, 'clip': tensor}
    targets: tensor
    class_names: list of tuples (since DataLoader batches them)
    """
    images_dict, targets, batched_class_names = batch
    
    # Flatten the batch dimension if batch_size=1 was used in DataLoader
    if targets.dim() == 2:
        targets = targets.squeeze(0)
        images_dict['dino'] = images_dict['dino'].squeeze(0)
        images_dict['clip'] = images_dict['clip'].squeeze(0)
        # Class names are usually a tuple of lists if batch_size=1
        class_names = [c[0] for c in batched_class_names]
    else:
        class_names = list(batched_class_names)
        
    images_dict['dino'] = images_dict['dino'].to(device)
    images_dict['clip'] = images_dict['clip'].to(device)
    targets = targets.to(device)
    
    # In EpisodicSampler, the first n_way * k_shot are support, the rest are query
    num_support = n_way * k_shot
    
    support_images = {
        'dino': images_dict['dino'][:num_support],
        'clip': images_dict['clip'][:num_support]
    }
    support_targets = targets[:num_support]
    
    query_images = {
        'dino': images_dict['dino'][num_support:],
        'clip': images_dict['clip'][num_support:]
    }
    query_targets = targets[num_support:]
    
    # Remap targets to local episode indices (0 to n_way - 1)
    unique_classes = []
    for t in support_targets:
        if t.item() not in unique_classes:
            unique_classes.append(t.item())
            
    target_mapping = {old_label: new_label for new_label, old_label in enumerate(unique_classes)}
    
    support_labels_local = torch.tensor([target_mapping[t.item()] for t in support_targets], device=device)
    query_labels_local = torch.tensor([target_mapping[t.item()] for t in query_targets], device=device)
    
    # Get unique class names in the correct order
    episode_class_names = []
    for c in unique_classes:
        # Find index of c in targets
        idx = (targets == c).nonzero(as_tuple=True)[0][0].item()
        episode_class_names.append(class_names[idx])
        
    return support_images, support_labels_local, query_images, query_labels_local, episode_class_names
