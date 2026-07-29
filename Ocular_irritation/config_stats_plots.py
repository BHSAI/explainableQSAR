"""All pipeline settings in one place. Edit this file to customize descriptors, models, CV, and Optuna options."""


class Config:

    # Cross-validation settings
    N_REPEATS = 5
    N_FOLDS = 5
    RANDOM_STATE = 42

    # Descriptor settings
    MORGAN_RADIUS = 2
    MORGAN_NBITS = 2048

    # Descriptor caching
    ENABLE_CACHE = True  # Set to False to disable caching
    CACHE_DIR = 'descriptor_cache'  # Directory to store cached descriptors

    # Which descriptors to use (comment out to skip)
    # Note: 'SMILES' is a pass-through for GNN models (Chemprop, CheMeleon)
    DESCRIPTORS = [
        'Morgan',
        'RDKit',
        'MACCS',
        'Mordred',
        'ChemBERTa',
        'MolFormer',
        'SMILES',
    ]

    # Which models to use (comment out to skip)
    # Note: Chemprop/CheMeleon are GNNs that operate on SMILES directly
    MODELS = [
        'KNN',
        'SVM',
        'Bayesian',
        'LogisticRegression',
        'RandomForest',
        'LightGBM[default_loss]',
        'XGBoost',
        'TabPFN',
	'DMPNN',]
#        'Chemprop',
#        'CheMeleon',
#    ]

    # Metrics to calculate
    METRICS = [
        'ROC_AUC',
        'PR_AUC',
        'Accuracy',
        'Sensitivity',
        'Specificity',
        'GMean',
        'Precision',
        'F1',
        'MCC',
        'Kappa'
    ]

    # Statistical tests settings
    STATS_METRICS = ['MCC', 'Accuracy']  # Metrics to run stats on
    STATS_DESCRIPTORS = [
        'Morgan',
        'RDKit',
        'MACCS',
        'Mordred',
        'ChemBERTa',
        'MolFormer',]

    # Visualization settings
    VIZ_METRICS = ['MCC', 'Accuracy']  # Metrics to plot
    VIZ_DPI = 300

    # Hyperparameter optimization (Optuna)
    ENABLE_OPTUNA = True   # Set to False to skip optimization
    OPTUNA_N_TRIALS = 25   # Number of Optuna trials per model-descriptor pair
    OPTUNA_METRIC = 'MCC'  # Metric to optimize
