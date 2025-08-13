# data_prep.py
import pandas as pd
from datasets import Dataset, ClassLabel, Image as DatasetImage
from IPython.display import display

from utils_device import map_label2id
from transforms_vit import train_transforms, val_transforms

def prepare_data(
    chosen_part: str,
    clahe_flag: bool,
    img_df_path: str,
    aug_df_path: str,
    assign_5fold_df: str,
    ClassLabels: ClassLabel,
    mode: str = None,
    chosen_fold: int = None
):
    """
    準備 HuggingFace Dataset，支援 train / evaluation_all / evaluation_avg 三種模式
    """
    # 讀取原始資料
    df = pd.read_csv(img_df_path)
    df['has_osteoporosis'] = df['has_osteoporosis'].map({'healthy': 0, 'osteopenia': 0, 'osteoporosis': 1})
    df['sex'] = df['sex'].map({'FEMALE': 0, 'MALE': 1})
    df['png_path'] = df['png_path'].str.replace(
        r'D:\\data_micro_leg_crop',
        fr'E:\\中榮骨鬆\\data_micro_{chosen_part}_crop',
        regex=True
    )
    df = df.rename(columns={'has_osteoporosis': 'label', 'png_path': 'image'})

    # 擴增資料
    augmented_df = pd.read_csv(aug_df_path)
    if '0327' in aug_df_path:
        augmented_df['image'] = augmented_df['image'].str.replace(
            r'D:',
            fr'E:/中榮骨鬆/0327系列的{chosen_part}_aug',
            regex=True
        )
    augmented_df = augmented_df.iloc[:2000]

    print(f"現在進行 fold {chosen_fold} ，{chosen_part} 的實驗。CLAHE：{clahe_flag}")

    # 切分 fold
    test_id = pd.read_csv(assign_5fold_df)
    test_person_ids = test_id.loc[test_id['fold'] == chosen_fold, 'person_id']
    test_folder = test_id.loc[test_id['fold'] == chosen_fold, 'folder_name']
    train_set = df[~df['person_id'].isin(test_person_ids)]
    val_set = df[df['folder_name'].isin(test_folder)]

    if mode == 'train':
        # 去重：每個 person_id 僅保留第一筆
        val_set = val_set.drop_duplicates(subset=['person_id'], keep='first')

        # 刪除有骨鬆資料中每個 folder 隨機一行
        print(f"原始 train_data: {train_set.shape}。有骨鬆：{(train_set['label']==1).sum()}，沒有骨鬆：{(train_set['label']==0).sum()}")
        train_set_osteo = train_set[train_set['label'] == 1]
        train_set_healthy = train_set[train_set['label'] == 0]
        train_set_osteo = train_set_osteo.groupby('folder_name', group_keys=False).apply(
            lambda x: x.sample(n=len(x)-1) if len(x) > 1 else x
        )
        train_set = pd.concat([train_set_osteo, train_set_healthy], ignore_index=True)

        print(f"train_data(刪除後): {train_set.shape}。有骨鬆：{(train_set['label']==1).sum()}，沒有骨鬆：{(train_set['label']==0).sum()}")

        # 健康資料加上擴增
        print("幫沒有骨鬆作資料擴增......")
        train_set = pd.concat([train_set, augmented_df], ignore_index=True)

        print(f"test_data: {val_set.shape}。有骨鬆：{(val_set['label']==1).sum()}，沒有骨鬆：{(val_set['label']==0).sum()}")
        print(f"train_data: {train_set.shape}。有骨鬆：{(train_set['label']==1).sum()}，沒有骨鬆：{(train_set['label']==0).sum()}")

        # 整理 label 格式
        train_set['label'] = train_set['label'].map({1: 'Osteoporosis', 0: 'Healthy'})
        val_set['label'] = val_set['label'].map({1: 'Osteoporosis', 0: 'Healthy'})

        display(train_set.head())

        # 轉 HuggingFace Dataset
        train_set = Dataset.from_pandas(train_set).cast_column("image", DatasetImage())
        val_set = Dataset.from_pandas(val_set).cast_column("image", DatasetImage())

        train_set = train_set.map(map_label2id, fn_kwargs={"class_labels": ClassLabels}, batched=True)
        val_set = val_set.map(map_label2id, fn_kwargs={"class_labels": ClassLabels}, batched=True)

        train_data = train_set.cast_column('label', ClassLabels)
        test_data = val_set.cast_column('label', ClassLabels)

        train_data.set_transform(lambda examples: train_transforms(examples, clahe=clahe_flag))
        test_data.set_transform(lambda examples: val_transforms(examples, clahe=clahe_flag))
        return train_data, test_data

    elif mode == 'evaluation_all':
        val_set['label'] = val_set['label'].map({1: 'Osteoporosis', 0: 'Healthy'})
        val_set = Dataset.from_pandas(val_set).cast_column("image", DatasetImage())
        val_set = val_set.map(map_label2id, fn_kwargs={"class_labels": ClassLabels}, batched=True)
        test_data = val_set.cast_column('label', ClassLabels)
        test_data.set_transform(lambda examples: val_transforms(examples, clahe=clahe_flag))
        return test_data

    elif mode == 'evaluation_avg':
        # 取得所有驗證資料
        all_val = val_set.copy()
        all_val['label'] = all_val['label'].map({1: 'Osteoporosis', 0: 'Healthy'})
        all_val = Dataset.from_pandas(all_val).cast_column("image", DatasetImage())
        all_val = all_val.map(map_label2id, fn_kwargs={"class_labels": ClassLabels}, batched=True)

        # 每個 person_id 取第一筆
        val_set = val_set.drop_duplicates(subset=['person_id'], keep='first')
        val_set['label'] = val_set['label'].map({1: 'Osteoporosis', 0: 'Healthy'})
        val_set = Dataset.from_pandas(val_set).cast_column("image", DatasetImage())
        val_set = val_set.map(map_label2id, fn_kwargs={"class_labels": ClassLabels}, batched=True)

        return val_set, all_val
