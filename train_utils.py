import torch
import numpy as np
from datetime import datetime, timezone, timedelta
from sklearn.metrics import accuracy_score, f1_score
from transformers import Trainer, TrainingArguments, ViTForImageClassification

# ---------------- Collate Function ----------------
def collate_fn(examples):
    """
    將單筆樣本組成 batch，輸出 tensor 格式的 pixel_values 與 labels。
    """
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    labels = torch.tensor([example['label'] for example in examples])
    return {"pixel_values": pixel_values, "labels": labels}

# ---------------- Metrics Function ----------------
def compute_metrics(eval_pred):
    """
    計算模型評估指標：Accuracy 與 Weighted F1-score
    """
    predictions = eval_pred.predictions
    label_ids = eval_pred.label_ids
    predicted_labels = predictions.argmax(axis=1)

    acc_score = accuracy_score(label_ids, predicted_labels)
    f1 = f1_score(label_ids, predicted_labels, average="weighted")

    return {
        "accuracy": acc_score,
        "F1": f1
    }

# ---------------- Time Utility ----------------
def get_current_time():
    """
    取得當前時間字串（東八區），格式：MM-DD_HH-MM
    """
    dt1 = datetime.utcnow().replace(tzinfo=timezone.utc)
    dt2 = dt1.astimezone(timezone(timedelta(hours=8)))
    today_date = dt2.strftime('%m-%d')
    current_time = dt2.strftime('%H-%M')
    return f'{today_date}_{current_time}'

# ---------------- Train Model ----------------
def Train_Model(
    model_str,
    labels_list,
    label2id,
    id2label,
    chosen_fold,
    processor,
    train_data,
    test_data,
    num_train_epochs,
    batch_size,
    lr
):
    """
    初始化 ViT 模型、設定 Trainer 與訓練參數
    """
    # 初始化模型
    model = ViTForImageClassification.from_pretrained(
        model_str,
        num_labels=len(labels_list)
    )
    model.config.id2label = id2label
    model.config.label2id = label2id

    # 凍結前 n 層
    n = 4
    for layer in model.vit.encoder.layer[:n]:
        for param in layer.parameters():
            param.requires_grad = False
    print(f"模型層數：{len(model.vit.encoder.layer)}，凍結前 {n} 層")

    # 設定檔名與時間戳
    current_time = get_current_time()
    model_name = f"ViT_Fold{chosen_fold}_{current_time}"

    # 訓練參數
    args = TrainingArguments(
        output_dir=model_name,
        evaluation_strategy="epoch",
        learning_rate=lr,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        weight_decay=0.02,
        warmup_steps=100,
        remove_unused_columns=False,
        save_strategy='epoch',
        load_best_model_at_end=True,
        save_total_limit=1,
        metric_for_best_model="F1",
        greater_is_better=True
    )

    # 建立 Trainer
    trainer = Trainer(
        model,
        args,
        train_dataset=train_data,
        eval_dataset=test_data,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        tokenizer=processor
    )

    print(f'model_name: {model_name}')
    return trainer, model_name
