import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
import os
from .fewshot_episode import prepare_episode
from ..utils.metrics import AverageMeter, compute_metrics
from ..utils.checkpoint import save_checkpoint

class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, config, device, logger, tb_writer=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.logger = logger
        self.tb_writer = tb_writer
        
        self.criterion = nn.CrossEntropyLoss()
        
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.training.mixed_precision)
        self.best_acc = 0.0
        
    def train_epoch(self, epoch):
        self.model.train()
        
        # Encoders might be frozen, ensure they stay in eval mode
        if self.config.model.freeze_dino:
            self.model.dino.eval()
        if self.config.model.freeze_clip:
            self.model.clip.eval()
            self.model.text_encoder.eval()
            
        losses = AverageMeter()
        accs = AverageMeter()
        
        n_way = self.config.fewshot.n_way
        k_shot = self.config.fewshot.k_shot
        q_query = self.config.fewshot.q_query
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Train")
        for i, batch in enumerate(pbar):
            support_images, support_labels, query_images, query_labels, class_names = prepare_episode(
                batch, n_way, k_shot, q_query, self.device
            )
            
            self.optimizer.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=self.config.training.mixed_precision):
                outputs = self.model.forward_episode(support_images, support_labels, query_images, class_names)
                logits = outputs['logits']
                
                loss = self.criterion(logits, query_labels)
                
                if self.config.loss.use_consistency and outputs['scores_clip_image'] is not None:
                    # Consistency loss between DINO and CLIP predictions
                    p_dino = F.softmax(outputs['scores_dino'], dim=-1)
                    p_clip = F.softmax(outputs['scores_clip_image'], dim=-1)
                    loss_cons = F.mse_loss(p_dino, p_clip)
                    loss = loss + self.config.loss.consistency_weight * loss_cons
                    
            self.scaler.scale(loss).backward()
            
            if self.config.training.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.training.grad_clip)
                
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Compute accuracy
            _, preds = torch.max(logits, 1)
            acc = (preds == query_labels).float().mean().item()
            
            losses.update(loss.item(), query_labels.size(0))
            accs.update(acc, query_labels.size(0))
            
            pbar.set_postfix({'loss': f"{losses.avg:.4f}", 'acc': f"{accs.avg:.4f}"})
            
        return losses.avg, accs.avg
        
    def validate(self, epoch):
        self.model.eval()
        losses = AverageMeter()
        accs = AverageMeter()
        f1s = AverageMeter()
        
        n_way = self.config.fewshot.n_way
        k_shot = self.config.fewshot.k_shot
        q_query = self.config.fewshot.q_query
        
        pbar = tqdm(self.val_loader, desc=f"Epoch {epoch} Val")
        with torch.no_grad():
            for i, batch in enumerate(pbar):
                support_images, support_labels, query_images, query_labels, class_names = prepare_episode(
                    batch, n_way, k_shot, q_query, self.device
                )
                
                with torch.cuda.amp.autocast(enabled=self.config.training.mixed_precision):
                    outputs = self.model.forward_episode(support_images, support_labels, query_images, class_names)
                    logits = outputs['logits']
                    loss = self.criterion(logits, query_labels)
                    
                _, preds = torch.max(logits, 1)
                
                y_true = query_labels.cpu().numpy()
                y_pred = preds.cpu().numpy()
                acc, f1 = compute_metrics(y_true, y_pred)
                
                losses.update(loss.item(), query_labels.size(0))
                accs.update(acc, query_labels.size(0))
                f1s.update(f1, query_labels.size(0))
                
                pbar.set_postfix({'loss': f"{losses.avg:.4f}", 'acc': f"{accs.avg:.4f}"})
                
        return losses.avg, accs.avg, f1s.avg
        
    def fit(self):
        start_epoch = 1
        epochs = self.config.training.epochs
        save_dir = os.path.join(self.config.project.output_dir, 'checkpoints')
        
        for epoch in range(start_epoch, epochs + 1):
            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, val_acc, val_f1 = self.validate(epoch)
            
            self.logger.info(f"Epoch {epoch}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            if self.tb_writer:
                self.tb_writer.add_scalar('Loss/train', train_loss, epoch)
                self.tb_writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.tb_writer.add_scalar('Loss/val', val_loss, epoch)
                self.tb_writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.tb_writer.add_scalar('F1/val', val_f1, epoch)
            
            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc = val_acc
                self.logger.info(f"--> New best model! Acc: {self.best_acc:.4f}")
                
            state = {
                'epoch': epoch,
                'state_dict': self.model.state_dict(),
                'best_acc': self.best_acc,
                'optimizer': self.optimizer.state_dict()
            }
            save_checkpoint(state, is_best, save_dir)
            
        self.logger.info(f"Training completed. Best Val Acc: {self.best_acc:.4f}")
