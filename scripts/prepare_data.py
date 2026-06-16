import os
import glob
import yaml
from PIL import Image
import torchvision.transforms as T
import torch

def prepare_plantdoc():
    print("--- Preparing PlantDoc Dataset ---")
    pd_src = "src/datasets/PlantDoc"
    pd_dest = "data/PlantDoc"
    os.makedirs(pd_dest, exist_ok=True)
    
    # 1. Load class names
    data_yaml_path = os.path.join(pd_src, "data.yaml")
    if not os.path.exists(data_yaml_path):
        raise FileNotFoundError(f"Missing {data_yaml_path}")
        
    with open(data_yaml_path, 'r') as f:
        data_yaml = yaml.safe_load(f)
    classes = data_yaml.get('names', [])
    print(f"Loaded {len(classes)} classes from data.yaml")
    
    # 2. Extract crops
    class_counts = {c: 0 for c in classes}
    img_to_idx = {} # Map long basenames to short indices to prevent MAX_PATH errors on Windows
    
    for split in ['train', 'valid', 'test']:
        print(f"Processing split: {split}")
        split_dir = os.path.join(pd_src, split)
        images_dir = os.path.join(split_dir, "images")
        labels_dir = os.path.join(split_dir, "labels")
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"Warning: split directory for {split} is missing images or labels")
            continue
            
        label_files = glob.glob(os.path.join(labels_dir, "*.txt"))
        for lf in label_files:
            # Get corresponding image path
            img_basename = os.path.basename(lf).replace(".txt", "")
            img_path = None
            for ext in [".jpg", ".jpeg", ".png", ".JPG", ".PNG"]:
                temp_path = os.path.join(images_dir, img_basename + ext)
                if os.path.exists(temp_path):
                    img_path = temp_path
                    break
                    
            if not img_path:
                continue
                
            if img_basename not in img_to_idx:
                img_to_idx[img_basename] = len(img_to_idx)
            img_idx = img_to_idx[img_basename]
            
            try:
                img = Image.open(img_path).convert("RGB")
                img_w, img_h = img.size
            except Exception as e:
                print(f"Failed to open image {img_path}: {e}")
                continue
                
            with open(lf, 'r') as f:
                lines = f.readlines()
                
            for bbox_idx, line in enumerate(lines):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                try:
                    cid = int(parts[0])
                    x_c, y_c, w, h = map(float, parts[1:5])
                except ValueError:
                    continue
                    
                if cid >= len(classes):
                    continue
                    
                class_name = classes[cid]
                # Convert normalized coordinates to pixel values
                xmin = max(0, int((x_c - w/2) * img_w))
                ymin = max(0, int((y_c - h/2) * img_h))
                xmax = min(img_w, int((x_c + w/2) * img_w))
                ymax = min(img_h, int((y_c + h/2) * img_h))
                
                # Make sure the bounding box is valid
                if xmax <= xmin or ymax <= ymin:
                    continue
                    
                cropped_img = img.crop((xmin, ymin, xmax, ymax))
                
                # Create destination folder
                clean_class_name = class_name.replace("/", "_").replace("\\", "_")
                dest_class_dir = os.path.join(pd_dest, clean_class_name)
                os.makedirs(dest_class_dir, exist_ok=True)
                
                # Save crop with a short filename
                crop_name = f"crop_{img_idx}_{bbox_idx}.jpg"
                cropped_img.save(os.path.join(dest_class_dir, crop_name))
                class_counts[class_name] += 1
                
    print("\nExtraction complete. Bbox counts per class:")
    valid_classes = []
    for c, count in class_counts.items():
        print(f" - {c}: {count} bboxes")
        if count >= 20: # keep classes with at least 20 bboxes
            valid_classes.append(c)
            
    print(f"\nKept {len(valid_classes)} classes out of {len(classes)} (having >= 20 bboxes)")
    
    # 3. Create class splits (Train, Val, Test disjoint)
    valid_classes.sort()
    
    # Let's divide 27 classes: 17 train, 5 val, 5 test
    train_classes = valid_classes[:17]
    val_classes = valid_classes[17:22]
    test_classes = valid_classes[22:]
    
    splits_dir = "data/splits"
    os.makedirs(splits_dir, exist_ok=True)
    
    with open(os.path.join(splits_dir, "plantdoc_train.txt"), 'w') as f:
        f.write("\n".join(train_classes) + "\n")
    with open(os.path.join(splits_dir, "plantdoc_val.txt"), 'w') as f:
        f.write("\n".join(val_classes) + "\n")
    with open(os.path.join(splits_dir, "plantdoc_test.txt"), 'w') as f:
        f.write("\n".join(test_classes) + "\n")
        
    print(f"Created PlantDoc split files in {splits_dir}")
    print(f"Train classes ({len(train_classes)}): {train_classes}")
    print(f"Val classes ({len(val_classes)}): {val_classes}")
    print(f"Test classes ({len(test_classes)}): {test_classes}")


def prepare_plantvillage():
    print("\n--- Preparing PlantVillage Dataset ---")
    pv_src = "src/datasets/PlantVillage"
    pv_dest = "data/PlantVillage"
    os.makedirs(pv_dest, exist_ok=True)
    
    # Find all images
    img_files = glob.glob(os.path.join(pv_src, "*.jpg"))
    if not img_files:
        raise FileNotFoundError(f"No .jpg files found in {pv_src}")
        
    print(f"Found {len(img_files)} base images in PlantVillage source folder")
    
    # Define augmentations to generate 100 samples per class
    aug_transform = T.Compose([
        T.RandomResizedCrop(224, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ])
    
    pv_classes = []
    for img_path in img_files:
        class_name = os.path.basename(img_path).replace(".jpg", "")
        pv_classes.append(class_name)
        
        class_dir = os.path.join(pv_dest, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        # Open source image
        img = Image.open(img_path).convert("RGB")
        # Save original as aug_0.jpg
        img.save(os.path.join(class_dir, "aug_0.jpg"))
        
        # Generate 99 augmented images
        for i in range(1, 100):
            aug_img = aug_transform(img)
            aug_img.save(os.path.join(class_dir, f"aug_{i}.jpg"))
            
        print(f"Generated 100 samples for class '{class_name}'")
        
    # Create split files containing all 5 classes
    splits_dir = "data/splits"
    os.makedirs(splits_dir, exist_ok=True)
    
    pv_classes.sort()
    for split in ['train', 'val', 'test']:
        with open(os.path.join(splits_dir, f"plantvillage_{split}.txt"), 'w') as f:
            f.write("\n".join(pv_classes) + "\n")
            
    print(f"Created PlantVillage split files in {splits_dir}")
    print(f"PlantVillage classes ({len(pv_classes)}): {pv_classes}")


if __name__ == "__main__":
    prepare_plantdoc()
    prepare_plantvillage()
    print("\nDataset preparation finished successfully!")
