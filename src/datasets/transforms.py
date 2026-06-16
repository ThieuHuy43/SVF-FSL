import torchvision.transforms as T

def get_dinov2_transforms(image_size=224):
    """
    Returns transforms for DINOv2.
    DINOv2 uses standard ImageNet normalization.
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])

def get_clip_transforms(image_size=224):
    """
    Returns transforms for CLIP.
    CLIP (OpenAI) uses specific normalization.
    """
    return T.Compose([
        T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
    ])

class DualTransform:
    """
    Applies both DINOv2 and CLIP transforms and returns a dictionary.
    """
    def __init__(self, image_size=224):
        self.dino_transform = get_dinov2_transforms(image_size)
        self.clip_transform = get_clip_transforms(image_size)

    def __call__(self, img):
        return {
            'dino': self.dino_transform(img),
            'clip': self.clip_transform(img)
        }
