# validate_model.py
import torch
import os
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from transformers import ViTForImageClassification
from data_prep import prepare_data
from utils_device import get_label_mappings


def predict_all_val(
    chosen_part,
    clahe_flag,
    img_df_path,
    aug_df_path,
    assign_5fold_df,
    ClassLabels,
    model_name,
    chosen_fold
):
    """
    使用已訓練的模型對指定 fold 的驗證資料推論，並輸出 CSV。
    """
    # 找最新 checkpoint
    model_path = f'./{model_name}'
    checkpoint_folders = [
        f for f in os.listdir(model_path)
        if f.startswith("checkpoint") and os.path.isdir(os.path.join(model_path, f))
    ]
    checkpoint_folders.sort(reverse=True)
    latest_checkpoint = checkpoint_folders[0]
    ckpt_path = os.path.join(model_path, latest_checkpoint)
    print(f"Loading model from: {ckpt_path}")

    # 準備測試資料
    test_data = prepare_data(
        chosen_part=chosen_part,
        clahe_flag=clahe_flag,
        img_df_path=img_df_path,
        aug_df_path=aug_df_path,
        assign_5fold_df=assign_5fold_df,
        ClassLabels=ClassLabels,
        mode='evaluation_all',
        chosen_fold=chosen_fold
    )

    # 載入模型
    model = ViTForImageClassification.from_pretrained(ckpt_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    # 真實標籤與圖像路徑
    true_labels = [example['label'] for example in test_data]
    image_paths = [example['image'].filename for example in test_data]

    # 預測
    preds, probs_class0, probs_class1 = [], [], []
    with torch.no_grad():
        for example in test_data:
            inputs = example["pixel_values"].unsqueeze(0).to(device)
            outputs = model(inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1).squeeze(0)

            pred_label = torch.argmax(logits, dim=-1).item()
            preds.append(pred_label)
            probs_class0.append(probs[0].item())
            probs_class1.append(probs[1].item())

    # 存結果
    result_df = pd.DataFrame({
        'image': image_paths,
        'pred': preds,
        'pred_class0': probs_class0,
        'pred_class1': probs_class1,
        'label': true_labels
    })
    csv_path = f'{ckpt_path}_AllResult_1.csv'
    result_df.to_csv(csv_path, index=False)
    print(f"已存檔 {csv_path} 🚀")

    return result_df


def evaluate_model(final_df):
    """
    輸出模型評估指標與混淆矩陣。
    """
    y_true = final_df['label']
    y_pred = final_df['pred']
    y_scores = final_df['pred_class1']

    # 評估指標
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')
    conf_matrix = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = conf_matrix.ravel()
    specificity = tn / (tn + fp)
    auc = roc_auc_score(y_true, y_scores)

    print(f'Accuracy: {accuracy:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'Recall: {recall:.4f}')
    print(f'F1 Score: {f1:.4f}')
    print(f'Specificity: {specificity:.4f}')
    print(f'AUC: {auc:.4f}')

    # 畫混淆矩陣
    plt.figure(figsize=(4, 3))
    sns.heatmap(
        conf_matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=['Healthy', 'Osteo'],
        yticklabels=['Healthy', 'Osteo'],
        annot_kws={"size": 16}
    )
    plt.xlabel('Predicted Label', fontsize=14)
    plt.ylabel('True Label', fontsize=14)
    plt.xticks(fontsize=14)
    plt.yticks(rotation=90, fontsize=14)
    plt.show()


if __name__ == "__main__":
    # === 參數設定 ===
    chosen_part = 'leg'
    clahe_flag = True
    img_df_path = 'img_df_0327.csv'
    aug_df_path = 'img_df_0327.csv'
    assign_5fold_df = 'id_test_2class_0429.csv'
    labels_list = ['Healthy', 'Osteoporosis']
    label2id, id2label, ClassLabels = get_label_mappings(labels_list)

    model_name = 'ViT_Fold0_08-12_14-30'
    chosen_fold = 0

    # === 推論 ===
    final_df = predict_all_val(
        chosen_part=chosen_part,
        clahe_flag=clahe_flag,
        img_df_path=img_df_path,
        aug_df_path=aug_df_path,
        assign_5fold_df=assign_5fold_df,
        ClassLabels=ClassLabels,
        model_name=model_name,
        chosen_fold=chosen_fold
    )

    # === 評估 ===
    evaluate_model(final_df)
