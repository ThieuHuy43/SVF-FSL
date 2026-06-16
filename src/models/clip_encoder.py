import torch
import torch.nn as nn
import open_clip

class CLIPEncoder(nn.Module):
    """
    Wrapper for pretrained OpenCLIP model.
    Handles both image and text encoding.
    """
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k", freeze=True):
        super().__init__()
        model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = model
        self.tokenizer = open_clip.get_tokenizer(model_name)
        
        # Determine feature dimension
        self.embed_dim = self.model.visual.output_dim
        
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False
                
    def encode_image(self, image):
        """
        Returns normalized image features.
        """
        features = self.model.encode_image(image)
        # L2 normalize
        features = torch.nn.functional.normalize(features, dim=-1)
        return features
        
    def encode_text(self, text):
        """
        Returns normalized text features.
        """
        # Tokenize text
        if isinstance(text, str):
            text = [text]
        tokens = self.tokenizer(text).to(next(self.model.parameters()).device)
        
        features = self.model.encode_text(tokens)
        # L2 normalize
        features = torch.nn.functional.normalize(features, dim=-1)
        return features
