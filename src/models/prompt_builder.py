import torch
import torch.nn as nn

class PromptBuilder:
    """
    Builds disease-aware prompts for plant disease recognition.
    """
    def __init__(self, ensemble=True):
        self.ensemble = ensemble
        self.templates = [
            "a photo of a plant leaf with {} disease.",
            "a close-up image of a crop leaf affected by {}.",
            "a diseased plant leaf showing symptoms of {}.",
            "a field image of a plant infected with {}.",
            "a plant disease image of {}."
        ]
        
    def generate_prompts(self, class_name):
        """
        Generates prompts for a given class name.
        """
        # Clean class name (e.g. "Tomato___Early_blight" -> "tomato early blight")
        clean_name = class_name.replace("___", " ").replace("_", " ").lower()
        
        if self.ensemble:
            return [template.format(clean_name) for template in self.templates]
        else:
            return [self.templates[0].format(clean_name)]

class TextPromptEncoder(nn.Module):
    """
    Encodes generated prompts using CLIP text encoder.
    """
    def __init__(self, clip_encoder, prompt_builder):
        super().__init__()
        self.clip_encoder = clip_encoder
        self.prompt_builder = prompt_builder
        
    def forward(self, class_names):
        """
        Returns text prototypes for a list of class names.
        Returns: [N, D] tensor of prototypes.
        """
        prototypes = []
        for class_name in class_names:
            prompts = self.prompt_builder.generate_prompts(class_name)
            # Encode all prompts for this class
            # [num_prompts, D]
            text_features = self.clip_encoder.encode_text(prompts)
            # Average to get prototype: [D]
            prototype = text_features.mean(dim=0)
            # L2 normalize again
            prototype = torch.nn.functional.normalize(prototype, dim=-1)
            prototypes.append(prototype)
            
        return torch.stack(prototypes)
