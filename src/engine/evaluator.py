import torch
import torch.nn.functional as F
from tqdm import tqdm
from .fewshot_episode import prepare_episode
from ..utils.metrics import compute_metrics, compute_confidence_interval

class Evaluator:
    def __init__(self, model, test_loader, config, device, logger):
        self.model = model
        self.test_loader = test_loader
        self.config = config
        self.device = device
        self.logger = logger
        
    def evaluate(self):
        self.model.eval()
        all_accs = []
        all_f1s = []
        
        y_true_all = []
        y_pred_all = []
        features_dino_all = []
        features_clip_all = []
        weights_all = []
        class_names_all = []
        
        n_way = self.config.fewshot.n_way
        k_shot = self.config.fewshot.k_shot
        q_query = self.config.fewshot.q_query
        
        pbar = tqdm(self.test_loader, desc="Evaluation")
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                support_images, support_labels, query_images, query_labels, class_names = prepare_episode(
                    batch, n_way, k_shot, q_query, self.device
                )
                
                with torch.cuda.amp.autocast(enabled=self.config.training.mixed_precision):
                    outputs = self.model.forward_episode(support_images, support_labels, query_images, class_names)
                    logits = outputs['logits']
                    
                _, preds = torch.max(logits, 1)
                
                y_true = query_labels.cpu().numpy()
                y_pred = preds.cpu().numpy()
                
                acc, f1 = compute_metrics(y_true, y_pred)
                
                all_accs.append(acc)
                all_f1s.append(f1)
                
                # Append visualization data
                y_true_all.extend(y_true)
                y_pred_all.extend(y_pred)
                features_dino_all.append(outputs['q_dino_proj'].cpu())
                features_clip_all.append(outputs['q_clip_img_proj'].cpu())
                
                if outputs['fusion_weights'] is not None:
                    weights_all.append(outputs['fusion_weights'].cpu())
                    
                class_names_all.append(class_names)
                
                pbar.set_postfix({'acc': f"{sum(all_accs)/len(all_accs):.4f}"})
                
        mean_acc, h_acc = compute_confidence_interval(all_accs)
        mean_f1, h_f1 = compute_confidence_interval(all_f1s)
        
        self.logger.info(f"Evaluation Results over {len(all_accs)} episodes:")
        self.logger.info(f"Accuracy: {mean_acc*100:.2f} +- {h_acc*100:.2f}%")
        self.logger.info(f"Macro F1: {mean_f1*100:.2f} +- {h_f1*100:.2f}%")
        
        import numpy as np
        features_dino = torch.cat(features_dino_all, dim=0).numpy()
        features_clip = torch.cat(features_clip_all, dim=0).numpy()
        features_concat = np.concatenate([features_dino, features_clip], axis=-1)
        
        weights = None
        if len(weights_all) > 0:
            weights = torch.cat(weights_all, dim=0).numpy()
            
        return {
            "mean_acc": mean_acc,
            "ci_acc": h_acc,
            "mean_f1": mean_f1,
            "ci_f1": h_f1,
            "y_true": np.array(y_true_all),
            "y_pred": np.array(y_pred_all),
            "features_dino": features_dino,
            "features_clip": features_clip,
            "features_concat": features_concat,
            "fusion_weights": weights,
            "class_names_all": class_names_all
        }

