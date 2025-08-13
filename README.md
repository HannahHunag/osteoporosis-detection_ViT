# ViT Osteoporosis Classifier

## 📌 Overview
This project trains and evaluates a **Vision Transformer (ViT)** for binary image classification (**Healthy** vs **Osteoporosis**) using **PyTorch** and **Hugging Face Transformers**. It includes:
- Multi-fold training (folds **0–5**)
- Custom preprocessing (CLAHE, resize/crop, augmentation)
- Metrics (Accuracy, F1, Precision, Recall, Specificity, AUC)
- Per-sample prediction CSV export
- Layer freezing for fine-tuning

---

## 📂 Repository Structure
```
.
├── train.py                 # Main training script (loops folds 0–5)
├── validate_model.py        # Standalone inference & evaluation
├── train_utils.py           # Trainer setup, collate_fn, metrics, timestamp
├── data_prep.py             # Data loading, split by fold, HF Dataset transforms
├── transforms_vit.py        # ViT processor, CLAHE, train/val transforms
├── utils_device.py          # GPU check, seeding, label mappings
├── requirements.txt         # Dependencies (suggested)
└── README.md
```

---

## ⚙️ Requirements
- Python ≥ 3.8  
- PyTorch ≥ 1.13  
- transformers ≥ 4.30  
- scikit-learn, pandas, numpy  
- pillow, opencv-python (cv2)  
- matplotlib, seaborn  

Install:
```bash
pip install -r requirements.txt
```

Minimal `requirements.txt` (example):
```txt
torch
transformers
datasets
scikit-learn
pandas
numpy
Pillow
opencv-python
matplotlib
seaborn
```

---

## 📦 Data Expectations

### 1) Main image dataframe (`img_df_path`, e.g., `img_df_0327.csv`)
Required columns:
- `png_path` : path to image (will be remapped internally by `chosen_part`)
- `has_osteoporosis` : one of `healthy`, `osteopenia`, `osteoporosis` (mapped to 0/0/1)
- `sex` : `FEMALE` or `MALE` (mapped to 0/1)
- `person_id` : patient/person identifier
- `folder_name` : study/series folder

### 2) Fold assignment CSV (`assign_5fold_df`)
- Contains `person_id` and assigned fold (0–5) for cross-validation.
- Used to split training and testing datasets.

---

## 🏋️ Training

The training script loops through **folds 0–5** automatically.  
Example training call in `train.py`:

```python
for chosen_fold in range(6):
    aug_df_path = f'./0327_series_aug_df/{chosen_part}_aug_fold{chosen_fold}.csv'
    train_data, test_data = prepare_data(clahe_flag, aug_df_path, mode='train', chosen_fold=chosen_fold)
    trainer, model_name = Train_Model(train_data, test_data, num_train_epochs, batch_size, lr)
    trainer.train()
```

### Important parameters
- `num_train_epochs`: e.g., 60  
- `batch_size`: e.g., 16  
- `lr` (learning rate): e.g., 3e-6  
- `model_str`: `google/vit-base-patch16-224-in21k`  
- Frozen layers: first 4 layers of ViT are frozen by default

---

## 🧪 Validation / Prediction

Standalone script `validate_model.py` can be used for evaluating a trained checkpoint:

```python
result_df = predict_all_val(
    clahe_flag=True,
    aug_df_path='./0327_series_aug_df/leg_aug_fold0.csv',
    model_name='ViT_Fold0_<timestamp>',
    chosen_fold=0
)
evaluate_model(result_df)
```

Metrics computed:
- Accuracy, Precision, Recall, F1, Specificity, AUC  
- Confusion matrix visualized with `seaborn` heatmap

---

## ⚡ Utilities

- `train_utils.py`: collate_fn, metrics calculation, timestamp generation
- `utils_device.py`: GPU check, random seed setting, label mappings

---

## 📄 References

- [Hugging Face Transformers: ViT](https://huggingface.co/docs/transformers/model_doc/vit)  
- PyTorch official documentation
