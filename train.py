# train.py
import torch
from transformers import set_seed
from utils_device import check_gpu, get_label_mappings
from data_prep import prepare_data
from train_utils import Train_Model  # collate_fn、compute_metrics、Train_Model 在這
from transformers import ViTImageProcessor

# ===== GPU 檢查 =====
check_gpu()

# ===== 隨機種子 =====
set_seed(2024)

# ===== 設定 =====
chosen_part = 'leg'
clahe_flag = True

# 訓練參數
num_train_epochs = 60
batch_size = 16
lr = 3e-6

# 模型設定
model_str = 'google/vit-base-patch16-224-in21k'
labels_list = ['Healthy', 'Osteoporosis']
label2id, id2label, ClassLabels = get_label_mappings(labels_list)
processor = ViTImageProcessor.from_pretrained(model_str)

# ===== Loop over folds =====
for chosen_fold in range(6):
    print(f"\n{'='*40}")
    print(f"🚀 開始訓練 Fold {chosen_fold}")
    print(f"{'='*40}\n")

    # 動態生成 aug_df_path
    aug_df_path = f'./0327系列的{chosen_part}_aug_df/{chosen_part}_aug_fold{chosen_fold}.csv'

    # 準備資料
    train_data, test_data = prepare_data(
        chosen_part=chosen_part,
        clahe_flag=clahe_flag,
        img_df_path='img_df_0327.csv',
        aug_df_path=aug_df_path,
        assign_5fold_df='id_test_2class_0429.csv',
        ClassLabels=ClassLabels,
        mode='train',
        chosen_fold=chosen_fold
    )

    # 訓練模型
    trainer, model_name = Train_Model(
        model_str=model_str,
        labels_list=labels_list,
        label2id=label2id,
        id2label=id2label,
        chosen_fold=chosen_fold,
        processor=processor,
        train_data=train_data,
        test_data=test_data,
        num_train_epochs=num_train_epochs,
        batch_size=batch_size,
        lr=lr
    )

    trainer.train()
    print(f"✅ Fold {chosen_fold} 訓練完成，模型存於 {model_name}")
