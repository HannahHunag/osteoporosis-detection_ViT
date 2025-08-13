# transforms_vit.py
from torchvision.transforms import (
    Compose, RandomRotation, ToTensor, Normalize, Resize, CenterCrop, RandomHorizontalFlip
)
from PIL import Image
import numpy as np
import cv2
from transformers import ViTImageProcessor

# 模型與處理器
model_str = 'google/vit-base-patch16-224-in21k'
processor = ViTImageProcessor.from_pretrained(model_str)
target_short_size = 224

def apply_clahe(image, clip_limit=0.8):
    """對影像進行 CLAHE 處理"""
    img_array = np.array(image)
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=clip_limit)
    img_clahe = clahe.apply(img_array)
    img_clahe_rgb = np.stack([img_clahe] * 3, axis=-1)
    return Image.fromarray(img_clahe_rgb.astype(np.uint8))

class ResizeShorterSide:
    """保持比例縮放短邊為指定長度"""
    def __init__(self, short_size):
        self.short_size = short_size

    def __call__(self, img):
        w, h = img.size
        if w < h:
            new_w = self.short_size
            new_h = int(h * (self.short_size / w))
        else:
            new_h = self.short_size
            new_w = int(w * (self.short_size / h))
        return img.resize((new_w, new_h), Image.BILINEAR)

# Normalize 用 ViT 設定
normalize = Normalize(mean=processor.image_mean, std=processor.image_std)

# 訓練 transforms
_train_transforms = Compose([
    ResizeShorterSide(target_short_size),
    CenterCrop(224),
    RandomRotation(10),
    RandomHorizontalFlip(),
    ToTensor(),
    normalize
])

# 驗證 transforms
_val_transforms = Compose([
    ResizeShorterSide(target_short_size),
    CenterCrop(224),
    ToTensor(),
    normalize
])

def train_transforms(examples, clahe=True):
    transformed_images = []
    for image in examples['image']:
        if clahe:
            image = apply_clahe(image)
        transformed_images.append(_train_transforms(image))
    examples['pixel_values'] = transformed_images
    return examples

def val_transforms(examples, clahe=True):
    transformed_images = []
    for image in examples['image']:
        if clahe:
            image = apply_clahe(image)
        transformed_images.append(_val_transforms(image))
    examples['pixel_values'] = transformed_images
    return examples
