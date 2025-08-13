# utils_device.py
import torch
import random
import numpy as np
from datasets import ClassLabel

def check_gpu():
    """檢查可用 GPU 並輸出資訊"""
    if torch.cuda.is_available():
        print(f"GPU 數量: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
    else:
        print("沒有可用的 GPU")

def set_seed(seed: int = 42):
    """設置隨機種子以保證結果可重現"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True

def get_label_mappings(labels_list):
    """建立 label2id, id2label 與 ClassLabel"""
    label2id = {label: i for i, label in enumerate(labels_list)}
    id2label = {i: label for i, label in enumerate(labels_list)}
    print("Mapping of IDs to Labels:", id2label)
    print("Mapping of Labels to IDs:", label2id)
    ClassLabels = ClassLabel(num_classes=len(labels_list), names=labels_list)
    return label2id, id2label, ClassLabels

def map_label2id(example, class_labels):
    """將文字標籤轉換為整數 id"""
    example['label'] = class_labels.str2int(example['label'])
    return example
