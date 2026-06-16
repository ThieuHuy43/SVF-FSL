import torchvision.transforms as T
import random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance, ImageDraw
import io

class RobustnessCorruptions:
    """
    Applies image corruptions for robustness testing.
    """
    @staticmethod
    def gaussian_noise(img, severity=1):
        img_arr = np.array(img).astype(np.float32)
        std = 15.0 * severity
        noise = np.random.normal(0, std, img_arr.shape)
        img_arr = np.clip(img_arr + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(img_arr)

    @staticmethod
    def motion_blur(img, severity=1):
        radius = 2.0 * severity
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    @staticmethod
    def low_light(img, severity=1):
        factor = max(0.05, 0.4 / severity)
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)

    @staticmethod
    def random_occlusion(img, severity=1):
        w, h = img.size
        draw = ImageDraw.Draw(img)
        size_w = int(w * random.uniform(0.1, 0.15 * severity))
        size_h = int(h * random.uniform(0.1, 0.15 * severity))
        x = random.randint(0, w - size_w)
        y = random.randint(0, h - size_h)
        draw.rectangle([x, y, x + size_w, y + size_h], fill=(0, 0, 0))
        return img

    @staticmethod
    def jpeg_compression(img, severity=1):
        quality = max(2, int(20 / severity))
        output = io.BytesIO()
        img.save(output, format="JPEG", quality=quality)
        output.seek(0)
        return Image.open(output)

    @staticmethod
    def background_clutter(img, severity=1):
        clutter = Image.fromarray(np.random.randint(0, 256, (img.height, img.width, 3), dtype=np.uint8))
        alpha = min(0.5, 0.15 * severity)
        return Image.blend(img, clutter, alpha=alpha)

    @staticmethod
    def apply(img, corruption_type, severity=1):
        if corruption_type is None or corruption_type == 'none' or corruption_type == 'clean':
            return img
        img = img.copy()
        if corruption_type == 'gaussian_noise':
            return RobustnessCorruptions.gaussian_noise(img, severity)
        elif corruption_type == 'motion_blur':
            return RobustnessCorruptions.motion_blur(img, severity)
        elif corruption_type == 'low_light':
            return RobustnessCorruptions.low_light(img, severity)
        elif corruption_type == 'random_occlusion':
            return RobustnessCorruptions.random_occlusion(img, severity)
        elif corruption_type == 'jpeg_compression':
            return RobustnessCorruptions.jpeg_compression(img, severity)
        elif corruption_type == 'background_clutter':
            return RobustnessCorruptions.background_clutter(img, severity)
        return img

