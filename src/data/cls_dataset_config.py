# Downstream classification dataset metadata for linear probing / fine-tuning.
# Paths are relative to CLS_ROOT unless a per-dataset absolute layout is used.

CLS_ROOT = "/path/to/ds_data/cls"

DATASET_META = {
    "Thyroid_US": {
        "subdir": "e_04_thyroid_us", "imgdir": "images",
        "csv_train": "train_fold1.csv", "csv_val": "val_fold1.csv", "csv_test": "test_fold1.csv",
        "classes": 2, "metric": "AUC", "modality": "US", "args": {},
    },
    "Breast_US": {
        "subdir": "e_05_breast_us", "imgdir": "images",
        "csv_train": "train_fold1.csv", "csv_val": "val_fold1.csv", "csv_test": "test_fold1.csv",
        "classes": 2, "metric": "AUC", "modality": "US", "args": {},
    },
    "ACL_MRI": {
        "subdir": "e_06_acl_mri", "imgdir": "images",
        "csv_train": "train_fold1.csv", "csv_val": "val_fold1.csv", "csv_test": "test_fold1.csv",
        "classes": 2, "metric": "AUC", "modality": "MRI", "args": {},
    },
    "Meniscus_MRI": {
        "subdir": "e_07_meniscal_mri", "imgdir": "images",
        "csv_train": "train_fold1.csv", "csv_val": "val_fold1.csv", "csv_test": "test_fold1.csv",
        "classes": 2, "metric": "AUC", "modality": "MRI", "args": {},
    },
    "Axial_CT": {
        "subdir": "e_08_axial_ct", "imgdir": "images",
        "csv_train": "train.csv", "csv_val": "val.csv", "csv_test": "test.csv",
        "classes": 11, "metric": "ACC", "modality": "CT", "args": {},
    },
    "Coronal_CT": {
        "subdir": "e_09_coronal_ct", "imgdir": "images",
        "csv_train": "train.csv", "csv_val": "val.csv", "csv_test": "test.csv",
        "classes": 11, "metric": "ACC", "modality": "CT", "args": {},
    },
    "Sagittal_CT": {
        "subdir": "e_10_sagittal_ct", "imgdir": "images",
        "csv_train": "train.csv", "csv_val": "val.csv", "csv_test": "test.csv",
        "classes": 11, "metric": "ACC", "modality": "CT", "args": {},
    },
    "PCam_Path": {
        "subdir": "e_01_pcam_his", "imgdir": "images",
        "csv_train": "train.csv", "csv_val": "val.csv", "csv_test": "test.csv",
        "classes": 2, "metric": "ACC", "modality": "HIS", "args": {},
    },
    "Skin_Cancer_Path": {
        "subdir": "e_02_skin_cancer_his", "imgdir": "images",
        "csv_train": "train.csv", "csv_val": "val.csv", "csv_test": "test.csv",
        "classes": 16, "metric": "ACC", "modality": "HIS", "args": {},
    },
}
