import torch
import torch.nn as nn
import torch.nn.functional as F

from .dinov2_encoder import DINOv2Encoder
from .clip_encoder import CLIPEncoder
from .prompt_builder import PromptBuilder, TextPromptEncoder
from .fusion import ProjectionHead, AdaptiveFusion

class SVFFSL(nn.Module):
    """
    The full Semantic-Visual Feature Fusion for Few-Shot Learning (SVF-FSL) model.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # 1. Encoders
        self.dino = DINOv2Encoder(
            model_name=config.model.dino_name, 
            freeze=config.model.freeze_dino
        )
        self.clip = CLIPEncoder(
            model_name=config.model.clip_name, 
            pretrained=getattr(config.model, 'clip_pretrained', 'laion2b_s34b_b79k'),
            freeze=config.model.freeze_clip
        )
        
        # 2. Text Prompt Encoder
        self.prompt_builder = PromptBuilder(ensemble=config.model.prompt_ensemble)
        self.text_encoder = TextPromptEncoder(self.clip, self.prompt_builder)
        
        # 3. Projection Heads
        common_dim = config.model.common_dim
        self.proj_dino = ProjectionHead(self.dino.embed_dim, common_dim)
        self.proj_clip_img = ProjectionHead(self.clip.embed_dim, common_dim)
        self.proj_clip_text = ProjectionHead(self.clip.embed_dim, common_dim)
        
        # 4. Fusion Module
        self.fusion_mode = config.model.fusion
        if self.fusion_mode == 'adaptive':
            self.asvf = AdaptiveFusion(common_dim=common_dim)
            
        # Temperature for scaling similarities
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.log(torch.tensor(1 / config.loss.temperature)))
        
    def _compute_similarity(self, query_feat, support_protos):
        """
        Computes cosine similarity scaled by temperature.
        query_feat: [Q, D]
        support_protos: [N, D]
        Returns: [Q, N]
        """
        # Features are already L2 normalized, so inner product is cosine similarity
        sim = query_feat @ support_protos.T
        return sim * self.logit_scale.exp()
        
    def forward_episode(self, support_images, support_labels, query_images, class_names):
        """
        Forward pass for a single few-shot episode.
        support_images: dict with 'dino' [N*K, C, H, W] and 'clip' [N*K, C, H, W]
        support_labels: [N*K] tensor
        query_images: dict with 'dino' [Q, C, H, W] and 'clip' [Q, C, H, W]
        class_names: list of N strings
        """
        # Extract features for Support Set
        with torch.set_grad_enabled(not self.config.model.freeze_dino):
            s_dino_feat = self.dino(support_images['dino'])
        with torch.set_grad_enabled(not self.config.model.freeze_clip):
            s_clip_img_feat = self.clip.encode_image(support_images['clip'])
            
        # Project support features
        s_dino_proj = self.proj_dino(s_dino_feat)
        s_clip_img_proj = self.proj_clip_img(s_clip_img_feat)
        
        # Compute visual prototypes (mean per class)
        unique_classes = torch.unique(support_labels)
        n_way = len(unique_classes)
        
        p_dino = torch.zeros(n_way, s_dino_proj.size(-1), device=s_dino_proj.device)
        p_clip_img = torch.zeros(n_way, s_clip_img_proj.size(-1), device=s_clip_img_proj.device)
        
        for i, c in enumerate(unique_classes):
            mask = (support_labels == c)
            p_dino[i] = F.normalize(s_dino_proj[mask].mean(dim=0), dim=-1)
            p_clip_img[i] = F.normalize(s_clip_img_proj[mask].mean(dim=0), dim=-1)
            
        # Compute text prototypes
        if self.config.model.use_text_prompts:
            with torch.set_grad_enabled(not self.config.model.freeze_clip):
                text_feat = self.text_encoder(class_names) # [N, D]
            p_clip_text = self.proj_clip_text(text_feat)
        else:
            p_clip_text = None
            
        # Extract features for Query Set
        with torch.set_grad_enabled(not self.config.model.freeze_dino):
            q_dino_feat = self.dino(query_images['dino'])
        with torch.set_grad_enabled(not self.config.model.freeze_clip):
            q_clip_img_feat = self.clip.encode_image(query_images['clip'])
            
        # Project query features
        q_dino_proj = self.proj_dino(q_dino_feat)
        q_clip_img_proj = self.proj_clip_img(q_clip_img_feat)
        
        # Compute individual similarities
        s_D = self._compute_similarity(q_dino_proj, p_dino)
        s_C = self._compute_similarity(q_clip_img_proj, p_clip_img)
        
        s_T = None
        if p_clip_text is not None:
            # query compares to text prototypes using clip image projection
            s_T = self._compute_similarity(q_clip_img_proj, p_clip_text)
            
        # Fusion
        weights = None
        if self.fusion_mode == 'dino_only':
            logits = s_D
        elif self.fusion_mode == 'clip_image_only':
            logits = s_C
        elif self.fusion_mode == 'clip_text_only' and s_T is not None:
            logits = s_T
        elif self.fusion_mode == 'static':
            if s_T is not None:
                logits = (s_D + s_C + s_T) / 3.0
            else:
                logits = (s_D + s_C) / 2.0
        elif self.fusion_mode == 'adaptive':
            if s_T is None:
                # Fallback if text is missing but adaptive is requested
                s_T = torch.zeros_like(s_D)
            logits, weights = self.asvf(q_dino_proj, q_clip_img_proj, s_D, s_C, s_T)
        else:
            raise ValueError(f"Unknown fusion mode: {self.fusion_mode}")
            
        return {
            "logits": logits,
            "fusion_weights": weights,
            "scores_dino": s_D,
            "scores_clip_image": s_C,
            "scores_clip_text": s_T,
            "q_dino_proj": q_dino_proj,
            "q_clip_img_proj": q_clip_img_proj
        }
