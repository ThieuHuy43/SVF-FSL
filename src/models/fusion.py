import torch
import torch.nn as nn
import torch.nn.functional as F

class ProjectionHead(nn.Module):
    """
    Projects features to a common dimension.
    """
    def __init__(self, in_dim, out_dim=512, complex_proj=True):
        super().__init__()
        if complex_proj:
            self.proj = nn.Sequential(
                nn.Linear(in_dim, out_dim),
                nn.LayerNorm(out_dim),
                nn.GELU(),
                nn.Linear(out_dim, out_dim)
            )
        else:
            self.proj = nn.Linear(in_dim, out_dim)
            
    def forward(self, x):
        x = self.proj(x)
        # L2 normalize after projection
        return F.normalize(x, dim=-1)

class AdaptiveFusion(nn.Module):
    """
    Adaptive Semantic-Visual Fusion (ASVF) Module.
    Predicts alpha, beta, gamma based on DINO and CLIP image query features.
    """
    def __init__(self, common_dim=512, hidden_dim=256):
        super().__init__()
        # Input is concatenation of projected DINO and CLIP query features
        self.mlp = nn.Sequential(
            nn.Linear(common_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3) # outputs 3 weights
        )
        
    def forward(self, q_dino, q_clip_img, s_D, s_C, s_T):
        """
        q_dino: [B, D]
        q_clip_img: [B, D]
        s_D: [B, N] similarity scores from DINO
        s_C: [B, N] similarity scores from CLIP image
        s_T: [B, N] similarity scores from CLIP text
        
        Returns:
        final_scores: [B, N]
        weights: [B, 3] (alpha, beta, gamma)
        """
        # Concatenate query features to predict adaptive weights
        # [B, 2*D]
        combined_q = torch.cat([q_dino, q_clip_img], dim=-1)
        
        # [B, 3]
        raw_weights = self.mlp(combined_q)
        
        # Softmax to ensure alpha + beta + gamma = 1 and >= 0
        weights = F.softmax(raw_weights, dim=-1)
        
        alpha = weights[:, 0].unsqueeze(1) # [B, 1]
        beta = weights[:, 1].unsqueeze(1)  # [B, 1]
        gamma = weights[:, 2].unsqueeze(1) # [B, 1]
        
        # Compute final fused score
        final_scores = alpha * s_D + beta * s_C + gamma * s_T
        
        return final_scores, weights
