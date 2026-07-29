"""
Configuration
===============================
"""

import torch


class Config:
    """
    Pipeline configuration - all settings in one place!

    Modify these to customize the pipeline without touching other files.
    """

    RANDOM_STATE = 42

    # Descriptor settings
    MORGAN_RADIUS = 2
    MORGAN_NBITS = 2048

    # Descriptor caching
    ENABLE_CACHE = True  # Set to False to disable caching
    CACHE_DIR = "descriptor_cache"  # Directory to store cached descriptors

    # All available descriptors to use
    AVAILABLE_DESCRIPTORS = [
        "Morgan",
        "RDKit",
        "MACCS",
        "Mordred",
        "ChemBERTa",
        "MolFormer",
        "torch_geometric",
        "chemprop",
        "ChemBERTa_PEFT",
    ]

    # Available model types
    AVAILABLE_MODELS = [
        "KNN",
        "SVM",
        "Bayesian",
        "LogisticRegression",
        "RandomForest",
        "LightGBM[default_loss]",
        "LightGBM[Focal_loss]",
        "LightGBM[LA_loss]",
        "LightGBM[LDAM_loss]",
        "LightGBM[EQ_loss]",
        "XGBoost",
        "TabPFN",
        "VNN",
        "GCN",
        "GAT",
        "GIN",
        "DMPNN",
        "DNN",
        "ChemBERTa_PEFT",
    ]

    # Which models to use (comment out to skip)
    DESCRIPTORS = [
        "Morgan",
        "RDKit",
        "MACCS",
        "Mordred",
        "ChemBERTa",
        "MolFormer",
    ]

    MODELS = [
        ("KNN", DESCRIPTORS),
        ("SVM", DESCRIPTORS),
        ("Bayesian", DESCRIPTORS),
        ("LogisticRegression", DESCRIPTORS),
        ("RandomForest", DESCRIPTORS),
        ("LightGBM[default_loss]", DESCRIPTORS),
       # ("LightGBM[Focal_loss]", DESCRIPTORS),
       # ("LightGBM[LA_loss]", DESCRIPTORS),
       # ("LightGBM[LDAM_loss]", DESCRIPTORS),
       # ("LightGBM[EQ_loss]", DESCRIPTORS),
        ("XGBoost", DESCRIPTORS),
        ("TabPFN", DESCRIPTORS),
       # ("VNN", ["Morgan"]),  # baseline
       # ("GCN", ["torch_geometric"]),
       # ("GAT", ["torch_geometric"]),
       # ("GIN", ["torch_geometric"]),
        ("DMPNN", ["chemprop"]),
       # ("DNN", DESCRIPTORS),
       # ("ChemBERTa_PEFT", ["ChemBERTa_PEFT"]),
    ]

    PARALLEL_MODELS = [(0, [model[0] for model in MODELS])]

    # Metrics to calculate
    METRICS = [
        "ROC_AUC",
        "PR_AUC",
        "Accuracy",
        "Sensitivity",
        "Specificity",
        "GMean",
        "Precision",
        "F1",
        "MCC",
        "Kappa",
    ]

    # Statistical tests settings
    STATS_METRICS = ["ROC_AUC", "MCC", "GMean"]  # Metrics to run stats on

    # Visualization settings
    VIZ_METRICS = ["ROC_AUC", "MCC", "GMean"]  # Metrics to plot
    VIZ_DPI = 300

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    LIGHTGBM_DEVICE = "cuda"  # cannot use cuda version due to https://github.com/lightgbm-org/LightGBM/issues/7122 and https://github.com/lightgbm-org/LightGBM/issues/6969
    LIGHTGBM_DEVICE_ID = -1

    # Data Cleaning & Train/Test Split
    SKIP_DATA_SPLIT = False
    TEST_SIZE = 0.2
    SPLITTED_DATA_DIR = "datasets/preprocessed"

    # Cross-validation settings
    N_REPEATS = 5
    N_FOLDS = 5
    EARLY_STOP_VAL_SIZE = 0.25

    # Model Selection
    ENABLE_HPO = True
    HPO_CV_REPEATS = 1
    HPO_METRIC = "MCC"
    MAX_NUM_TRIALS = 40
    MAX_PEFT_NUM_TRIALS = 2

    TRAIN_CUSTOM_LOSS_MODEL_FROM_SCRATCH = False
    CUSTOM_LOSS_MODEL_EPOCH = 40

    HPO_TIME_BUDGET = None  # unit: second

    # Model Training
    MAX_NUM_EPOCH = 3000

    PARALLEL_CV = {
        "GCN": N_FOLDS,
        "GAT": N_FOLDS,
        "GIN": N_FOLDS,
        "DMPNN": N_FOLDS,
        "DNN": N_FOLDS,
    }

    MOVE_DATASET_TO_GPU = True

    # Files and Directories
    MODEL_CHECKPOINTS_DIR = "model_checkpoint"

    PER_FOLD_RESULTS_FILENAME = "per_fold_results.csv"
    HP_RESULTS_FILENAME = "hp_results.csv"
    TEST_RESULTS_FILENAME = "test_results.csv"
    FILENAME_PREFIX = ""

    MAX_BATCH_SIZE = 128
    GNN_PRECISION = "32-true"  # for large batch size, use `bf16-mixed`
    PEFT_PRECISION = "bf16-mixed"

    USE_CUML = True
    CUML_MODELS = {
        "KNN",
        "SVM",
        "Bayesian",
        "LogisticRegression",
        "RandomForest",
    }

    USE_SGD = True

    TABPFN_TEST_BATCH_SIZE = 8192

    USE_SPARSE_TENSOR = False
