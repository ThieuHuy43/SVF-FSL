import torch
import torch.nn as nn

class DINOv2Encoder(nn.Module):
    """
    Wrapper for pretrained DINOv2 model.
    Extracts class token and/or spatial features.
    """
    def __init__(self, model_name="dinov2_vits14", freeze=True):
        super().__init__()
        # Load from torch hub
        self.backbone = torch.hub.load("facebookresearch/dinov2", model_name)
        
        # Determine feature dimension
        if "vits" in model_name:
            self.embed_dim = 384
        elif "vitb" in model_name:
            self.embed_dim = 768
        elif "vitl" in model_name:
            self.embed_dim = 1024
        elif "vitg" in model_name:
            self.embed_dim = 1536
        else:
            self.embed_dim = 384 # fallback
            
        if freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False
                
    def forward(self, x):
        """
        Returns normalized class token feature.
        x: [B, C, H, W] tensor, typically 224x224
        """
        # Ensure x is in expected range and normalized (handled by transform)
        features = self.backbone(x)
        # L2 normalize
        features = torch.nn.functional.normalize(features, dim=-1)
        return features
