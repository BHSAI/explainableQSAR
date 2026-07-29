"""
Search Space for all model hyperparameters
"""

import numpy as np
from optuna.trial import Trial

from config import Config


class HyperparameterFactory:
    @staticmethod
    def get_default_hp(model_name, hyperparameters=None):
        if not model_name.startswith("LightGBM"):
            return MODEL_HP_MAPPING[model_name][0]

        model_hyperparameters = hyperparameters or MODEL_HP_MAPPING[model_name.split("[")[0]][0].copy()
        model_hyperparameters.update(LIGHTGBM_LOSS_FUNC_MAPPING[model_name.split("[")[1].split("]")[0]][0])

        return model_hyperparameters

    @staticmethod
    def get_suggest_func(model_name):
        if not model_name.startswith("LightGBM") or Config.TRAIN_CUSTOM_LOSS_MODEL_FROM_SCRATCH:
            return MODEL_HP_MAPPING[model_name][1]

        def suggest_func(trial, hyperparameters=None):
            if hyperparameters is not None:
                model_hyperparameters = {k: v for k, v in hyperparameters.items() if k in LIGHTGBM_DEFAULT_HP}
            else:
                model_hyperparameters = MODEL_HP_MAPPING[model_name.split("[")[0]][1](trial)
            model_hyperparameters.update(LIGHTGBM_LOSS_FUNC_MAPPING[model_name.split("[")[1].split("]")[0]][1](trial))
            return model_hyperparameters

        return suggest_func


############################ KNN ############################

KNN_DEFAULT_HP = {
    "n_neighbors": 5,
    "weights": "uniform",
    "p": 2,
}


def suggest_knn_hp(trial: Trial) -> dict:
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 20, step=2),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        "p": trial.suggest_int("p", 1, 2),
    }


############################ SVM ############################

SVM_DEFAULT_HP = {
    "C": 1,
    "kernel": "linear",
    "class_weight": None,
}


def suggest_svm_hp(trial: Trial) -> dict:
    return {
        "C": trial.suggest_float("C", 1e-3, 1e3),
        "kernel": "linear",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


SVM_SGD_DEFAULT_HP = {
    "penalty": "l2",
    "learning_rate": "optimal",
    "class_weight": None,
}


def suggest_svm_sgd_hp(trial: Trial) -> dict:
    return {
        "penalty": trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"]),
        "learning_rate": trial.suggest_categorical("learning_rate", ["optimal", "adaptive"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


############################ Bayesian ############################

BAYESIAN_DEFAULT_HP = {
    "alpha": 1,
}


def suggest_bayesian_hp(trial: Trial) -> dict:
    return {
        "alpha": trial.suggest_float("alpha", 1e-10, 1),
    }


############################ Logistic Regression ############################

LR_DEFAULT_HP = {
    "class_weight": None,
    "solver": "lbfgs",
}


def suggest_lr_hp(trial: Trial) -> dict:
    return {
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        "solver": trial.suggest_categorical("solver", ["lbfgs", "newton-cholesky", "sag", "saga"]),
    }


LR_SGD_DEFAULT_HP = {
    "penalty": "l2",
    "learning_rate": "optimal",
    "class_weight": None,
}


def suggest_lr_sgd_hp(trial: Trial) -> dict:
    return {
        "penalty": trial.suggest_categorical("penalty", ["l2", "l1", "elasticnet"]),
        "learning_rate": trial.suggest_categorical("learning_rate", ["optimal", "adaptive"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


############################ Random Forest ############################

RF_DEFAULT_HP = {
    "n_estimators": 500,
    "max_depth": 10,
    "max_features": "sqrt",
    "class_weight": None,
}


def suggest_rf_hp(trial: Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 50),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


############################ LightGBM ############################

LIGHTGBM_DEFAULT_HP = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 1,
    "subsample_freq": 0,
    "colsample_bytree": 0.8,
    "reg_alpha": 0,
    "reg_lambda": 0,
}


def suggest_lightgbm_hp(trial: Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1),
        "subsample": trial.suggest_float("subsample", 0.5, 1),
        "subsample_freq": trial.suggest_int("subsample_freq", 0, 50, 5),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 1),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 1),
    }


LIGHTGBM_DEFAULT_LOSS_DEFAULT_HP = {
    "objective": "binary",
    "class_weight": None,
}


def suggest_lightgbm_default_loss_func_hp(trial: Trial) -> dict:
    return {
        "objective": "binary",
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


LIGHTGBM_FOCAL_LOSS_DEFAULT_HP = {
    "objective": "Focal_loss",
    "loss_func.gamma": 2,
    "class_weight": None,
}


def suggest_lightgbm_focal_loss_func_hp(trial: Trial) -> dict:
    return {
        "objective": "Focal_loss",
        "loss_func.gamma": trial.suggest_float("loss_func.gamma", 0, 10),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


LIGHTGBM_LA_LOSS_DEFAULT_HP = {
    "objective": "LA_loss",
    "loss_func.tau": 1,
    "class_weight": None,
}


def suggest_lightgbm_la_loss_func_hp(trial: Trial) -> dict:
    return {
        "objective": "LA_loss",
        "loss_func.tau": trial.suggest_float("loss_func.tau", 0, 5),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


LIGHTGBM_LDAM_LOSS_DEFAULT_HP = {
    "objective": "LDAM_loss",
    "loss_func.max_m": 10,
    "class_weight": None,
}


def suggest_lightgbm_ldam_loss_func_hp(trial: Trial) -> dict:
    return {
        "objective": "LDAM_loss",
        "loss_func.max_m": trial.suggest_float("loss_func.max_m", 0, 20),
        "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
    }


LIGHTGBM_EQ_LOSS_DEFAULT_HP = {
    "objective": "EQ_loss",
    "loss_func.gamma": 1,
    "loss_func.mu": 1,
    "loss_func.clip": True,
    "loss_func.adaptive_weighting": True,
}


def suggest_lightgbm_eq_loss_func_hp(trial: Trial) -> dict:
    return {
        "objective": "EQ_loss",
        "loss_func.gamma": trial.suggest_float("loss_func.gamma", np.exp(-3), np.exp(2), log=True),
        "loss_func.mu": trial.suggest_float("loss_func.mu", np.exp(-3), np.exp(2), log=True),
        "loss_func.clip": True,
        "loss_func.adaptive_weighting": True,
    }


############################ XGBoost ############################

XGBOOST_DEFAULT_HP = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0,
    "reg_lambda": 0,
}


def suggest_xgboost_hp(trial: Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 10, 1000),
        "max_depth": trial.suggest_int("max_depth", 3, 50),
        "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1),
        "subsample": trial.suggest_float("subsample", 0.5, 1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1),
        "reg_alpha": trial.suggest_float("reg_alpha", 0, 1),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 1),
    }


############################ TabPFN ############################

TABPFN_DEFAULT_HP = {
    "balance_probabilities": True,
}


def suggest_tabpfn_hp(trial: Trial) -> dict:
    return {
        "balance_probabilities": trial.suggest_categorical("balance_probabilities", [None, True]),
    }


############################ VNN ############################

VNN_DEFAULT_HP = {
    "smoothing_factor": 0.2,
}


def suggest_vnn_hp(trial: Trial) -> dict:
    return {
        "smoothing_factor": trial.suggest_float("smoothing_factor", 0.1, 1.0),
    }


############################ GCN ############################

GCN_DEFAULT_HP = {
    "model.gnn_dim": 128,
    "model.linear_dim": 256,
    "model.num_gnn_layer": 5,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.2,
    "model.readout_type": "mean",
    "model.use_weighted_sum": True,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
    "training.extra_graph_feature": "Mordred",
}

# GCN_DEFAULT_HP = {
#     "model.gnn_dim": 32,
#     "model.linear_dim": 32,
#     "model.num_gnn_layer": 3,
#     "model.num_linear_layer": 3,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.topk": -1,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
#     "training.use_weighted_random_sampler": False,
#     "training.loss_func": "Weighted_CE",
#     "training.extra_graph_feature": None,
# }

# the model with most parameters
# GCN_DEFAULT_HP = {
#     "model.gnn_dim": 512,
#     "model.linear_dim": 512,
#     "model.num_gnn_layer": 7,
#     "model.num_linear_layer": 7,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
# }


def suggest_gcn_hp(trial: Trial) -> dict:
    hp = {
        "model.gnn_dim": trial.suggest_int("model.gnn_dim", 16, 512, step=16),
        "model.linear_dim": trial.suggest_int("model.linear_dim", 16, 512, 16),
        "model.num_gnn_layer": trial.suggest_int("model.num_gnn_layer", 3, 10),
        "model.num_linear_layer": trial.suggest_int("model.num_linear_layer", 2, 7),
        "model.dropout_rate": trial.suggest_float("model.dropout_rate", 0.1, 0.5),
        "model.readout_type": trial.suggest_categorical("model.readout_type", ["add", "mean", "max"]),
        "model.use_weighted_sum": trial.suggest_categorical("model.use_weighted_sum", [False, True]),
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": trial.suggest_categorical("training.use_weighted_random_sampler", [False, True]),
        "training.loss_func": trial.suggest_categorical("training.loss_func", ["CE", "Weighted_CE", "Focal"]),
        "training.extra_graph_feature": trial.suggest_categorical("training.extra_graph_feature", [None, "Morgan", "RDKit", "MACCS", "Mordred", "ChemBERTa", "MolFormer"]),
    }
    if hp["training.loss_func"] == "Focal":
        hp["training.loss_func.Focal_loss.alpha"] = trial.suggest_float("training.loss_func.Focal_loss.alpha", 0, 1)
        hp["training.loss_func.Focal_loss.gamma"] = trial.suggest_float("training.loss_func.Focal_loss.gamma", 0, 5, step=0.5)
    return hp


############################ GAT ############################

GAT_DEFAULT_HP = {
    "model.gat_head_dim": 32,
    "model.linear_dim": 256,
    "model.num_gnn_layer": 5,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.2,
    "model.readout_type": "mean",
    "model.use_weighted_sum": True,
    "model.num_attn_heads": 6,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
    "training.extra_graph_feature": "Mordred",
}

# GAT_DEFAULT_HP = {
#     "model.gat_head_dim": 16,
#     "model.linear_dim": 32,
#     "model.num_gnn_layer": 3,
#     "model.num_linear_layer": 3,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.topk": -1,
#     "model.num_attn_heads": 3,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
#     "training.use_weighted_random_sampler": False,
#     "training.loss_func": "CE",
#     "training.extra_graph_feature": "Morgan",
# }

# the model with most parameters
# GAT_DEFAULT_HP = {
#     "model.gat_head_dim": 64,
#     "model.linear_dim": 512,
#     "model.num_gnn_layer": 7,
#     "model.num_linear_layer": 7,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.num_attn_heads": 8,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
# }


def suggest_gat_hp(trial: Trial) -> dict:
    hp = {
        "model.gat_head_dim": trial.suggest_int("model.gat_head_dim", 8, 64, step=8),
        "model.linear_dim": trial.suggest_int("model.linear_dim", 16, 512, step=16),
        "model.num_gnn_layer": trial.suggest_int("model.num_gnn_layer", 3, 10),
        "model.num_linear_layer": trial.suggest_int("model.num_linear_layer", 2, 7),
        "model.dropout_rate": trial.suggest_float("model.dropout_rate", 0.1, 0.5),
        "model.readout_type": trial.suggest_categorical("model.readout_type", ["add", "mean", "max"]),
        "model.use_weighted_sum": trial.suggest_categorical("model.use_weighted_sum", [False, True]),
        "model.num_attn_heads": trial.suggest_int("model.num_attn_heads", 2, 8),
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": trial.suggest_categorical("training.use_weighted_random_sampler", [False, True]),
        "training.loss_func": trial.suggest_categorical("training.loss_func", ["CE", "Weighted_CE", "Focal"]),
        "training.extra_graph_feature": trial.suggest_categorical("training.extra_graph_feature", [None, "Morgan", "RDKit", "MACCS", "Mordred", "ChemBERTa", "MolFormer"]),
    }
    if hp["training.loss_func"] == "Focal":
        hp["training.loss_func.Focal_loss.alpha"] = trial.suggest_float("training.loss_func.Focal_loss.alpha", 0, 1)
        hp["training.loss_func.Focal_loss.gamma"] = trial.suggest_float("training.loss_func.Focal_loss.gamma", 0, 5, step=0.5)
    return hp


############################ GIN ############################

GIN_DEFAULT_HP = {
    "model.gin_mlp_dim": 128,
    "model.gin_mlp_num_layer": 2,
    "model.train_eps": False,
    "model.linear_dim": 256,
    "model.num_gnn_layer": 5,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.2,
    "model.readout_type": "mean",
    "model.use_weighted_sum": True,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
    "training.extra_graph_feature": "Mordred",
}

# GIN_DEFAULT_HP = {
#     "model.gin_mlp_dim": 32,
#     "model.gin_mlp_num_layer": 2,
#     "model.train_eps": False,
#     "model.linear_dim": 32,
#     "model.num_gnn_layer": 3,
#     "model.num_linear_layer": 3,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.topk": -1,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
#     "training.use_weighted_random_sampler": False,
#     "training.loss_func": "Focal",
#     "training.loss_func.Focal_loss.alpha": 0.25,
#     "training.loss_func.Focal_loss.gamma": 2,
#     "training.extra_graph_feature": None,
# }

# the model with most parameters
# GIN_DEFAULT_HP = {
#     "model.gin_mlp_dim": 512,
#     "model.gin_mlp_num_layer": 5,
#     "model.train_eps": True,
#     "model.linear_dim": 512,
#     "model.num_gnn_layer": 7,
#     "model.num_linear_layer": 7,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
# }


def suggest_gin_hp(trial: Trial) -> dict:
    hp = {
        "model.gin_mlp_dim": trial.suggest_int("model.gin_mlp_dim", 16, 512, step=16),
        "model.gin_mlp_num_layer": trial.suggest_int("model.gin_mlp_num_layer", 2, 5),
        "model.train_eps": trial.suggest_categorical("model.train_eps", [False, True]),
        "model.linear_dim": trial.suggest_int("model.linear_dim", 16, 512, step=16),
        "model.num_gnn_layer": trial.suggest_int("model.num_gnn_layer", 3, 10),
        "model.num_linear_layer": trial.suggest_int("model.num_linear_layer", 2, 7),
        "model.dropout_rate": trial.suggest_float("model.dropout_rate", 0.1, 0.5),
        "model.readout_type": trial.suggest_categorical("model.readout_type", ["add", "mean", "max"]),
        "model.use_weighted_sum": trial.suggest_categorical("model.use_weighted_sum", [False, True]),
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": trial.suggest_categorical("training.use_weighted_random_sampler", [False, True]),
        "training.loss_func": trial.suggest_categorical("training.loss_func", ["CE", "Weighted_CE", "Focal"]),
        "training.extra_graph_feature": trial.suggest_categorical("training.extra_graph_feature", [None, "Morgan", "RDKit", "MACCS", "Mordred", "ChemBERTa", "MolFormer"]),
    }
    if hp["training.loss_func"] == "Focal":
        hp["training.loss_func.Focal_loss.alpha"] = trial.suggest_float("training.loss_func.Focal_loss.alpha", 0, 1)
        hp["training.loss_func.Focal_loss.gamma"] = trial.suggest_float("training.loss_func.Focal_loss.gamma", 0, 5, step=0.5)
    return hp


############################ DMPNN ############################

DMPNN_DEFAULT_HP = {
    "model.gnn_dim": 128,
    "model.num_gnn_layer": 5,
    "model.linear_dim": 256,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.2,
    "model.readout_type": "mean",
    "model.use_batch_norm": True,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
    "training.extra_graph_feature": None,
}


# DMPNN_DEFAULT_HP = {
#     "model.gnn_dim": 32,
#     "model.num_gnn_layer": 3,
#     "model.linear_dim": 32,
#     "model.num_linear_layer": 3,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.use_batch_norm": True,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
#     "training.use_weighted_random_sampler": True,
#     "training.loss_func": "CE",
#     "training.extra_graph_feature": "Mordred",
# }

# the model with most parameters
# DMPNN_DEFAULT_HP = {
#     "model.gnn_dim": 512,
#     "model.num_gnn_layer": 7,
#     "model.linear_dim": 512,
#     "model.num_linear_layer": 7,
#     "model.dropout_rate": 0.5,
#     "model.readout_type": "add",
#     "model.use_batch_norm": True,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
# }


def suggest_dmpnn_hp(trial: Trial) -> dict:
    hp = {
        "model.gnn_dim": trial.suggest_int("model.gnn_dim", 16, 512, step=16),
        "model.num_gnn_layer": trial.suggest_int("model.num_gnn_layer", 3, 10),
        "model.linear_dim": trial.suggest_int("model.linear_dim", 16, 512, step=16),
        "model.num_linear_layer": trial.suggest_int("model.num_linear_layer", 2, 7),
        "model.dropout_rate": trial.suggest_float("model.dropout_rate", 0.0, 0.5),
        "model.readout_type": trial.suggest_categorical("model.readout_type", ["add", "mean", "norm"]),
        "model.use_batch_norm": trial.suggest_categorical("model.use_batch_norm", [False, True]),
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": trial.suggest_categorical("training.use_weighted_random_sampler", [False, True]),
        "training.loss_func": trial.suggest_categorical("training.loss_func", ["CE", "Weighted_CE", "Focal"]),
        "training.extra_graph_feature": None,
    }
    if hp["training.loss_func"] == "Focal":
        hp["training.loss_func.Focal_loss.alpha"] = trial.suggest_float("training.loss_func.Focal_loss.alpha", 0, 1)
        hp["training.loss_func.Focal_loss.gamma"] = trial.suggest_float("training.loss_func.Focal_loss.gamma", 0, 5, step=0.5)
    return hp


############################ DNN ############################

DNN_DEFAULT_HP = {
    "model.linear_dim": 32,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.5,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
}


def suggest_dnn_hp(trial: Trial) -> dict:
    hp = {
        "model.linear_dim": trial.suggest_int("model.linear_dim", 16, 512, step=16),
        "model.num_linear_layer": trial.suggest_int("model.num_linear_layer", 2, 7),
        "model.dropout_rate": trial.suggest_float("model.dropout_rate", 0.0, 0.5),
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": trial.suggest_categorical("training.use_weighted_random_sampler", [False, True]),
        "training.loss_func": trial.suggest_categorical("training.loss_func", ["CE", "Weighted_CE", "Focal"]),
    }
    if hp["training.loss_func"] == "Focal":
        hp["training.loss_func.Focal_loss.alpha"] = trial.suggest_float("training.loss_func.Focal_loss.alpha", 0, 1)
        hp["training.loss_func.Focal_loss.gamma"] = trial.suggest_float("training.loss_func.Focal_loss.gamma", 0, 5, step=0.5)
    return hp


############################ ChemBERTa_PEFT ############################

CHEMBERTA_PEFT_DEFAULT_HP = {
    "model.lora_r": 8,
    "model.lora_dropout": 0.1,
    "model.linear_dim": 256,
    "model.num_linear_layer": 3,
    "model.dropout_rate": 0.2,
    "training.batch_size": Config.MAX_BATCH_SIZE,
    "training.lr": 1e-3,
    "training.use_weighted_random_sampler": True,
    "training.loss_func": "CE",
}

# the model with most parameters
# CHEMBERTA_PEFT_DEFAULT_HP = {
#     "model.lora_r": 32,
#     "model.lora_dropout": 0.1,
#     "model.linear_dim": 512,
#     "model.num_linear_layer": 7,
#     "model.dropout_rate": 0.3,
#     "training.batch_size": Config.MAX_BATCH_SIZE,
#     "training.lr": 1e-3,
#     "training.use_weighted_random_sampler": True,
#     "training.loss_func": "CE",
# }


def suggest_chemberta_peft_hp(trial: Trial) -> dict:
    hp = {
        "model.lora_r": trial.suggest_categorical("model.lora_r", [2, 4, 8, 16, 32]),
        "model.lora_dropout": 0.1,
        "model.linear_dim": 256,
        "model.num_linear_layer": 3,
        "model.dropout_rate": 0.2,
        "training.batch_size": Config.MAX_BATCH_SIZE,
        "training.lr": trial.suggest_float("training.lr", 1e-4, 1e-2),
        "training.use_weighted_random_sampler": True,
        "training.loss_func": "CE",
    }
    return hp


MODEL_HP_MAPPING = {
    "KNN": (KNN_DEFAULT_HP, suggest_knn_hp),
    "SVM": (SVM_DEFAULT_HP, suggest_svm_hp) if not Config.USE_SGD else (SVM_SGD_DEFAULT_HP, suggest_svm_sgd_hp),
    "Bayesian": (BAYESIAN_DEFAULT_HP, suggest_bayesian_hp),
    "LogisticRegression": (LR_DEFAULT_HP, suggest_lr_hp) if not Config.USE_SGD else (LR_SGD_DEFAULT_HP, suggest_lr_sgd_hp),
    "RandomForest": (RF_DEFAULT_HP, suggest_rf_hp),
    "LightGBM": (LIGHTGBM_DEFAULT_HP, suggest_lightgbm_hp),
    "XGBoost": (XGBOOST_DEFAULT_HP, suggest_xgboost_hp),
    "TabPFN": (TABPFN_DEFAULT_HP, suggest_tabpfn_hp),
    "VNN": (VNN_DEFAULT_HP, suggest_vnn_hp),
    "GCN": (GCN_DEFAULT_HP, suggest_gcn_hp),
    "GAT": (GAT_DEFAULT_HP, suggest_gat_hp),
    "GIN": (GIN_DEFAULT_HP, suggest_gin_hp),
    "DMPNN": (DMPNN_DEFAULT_HP, suggest_dmpnn_hp),
    "DNN": (DNN_DEFAULT_HP, suggest_dnn_hp),
    "ChemBERTa_PEFT": (CHEMBERTA_PEFT_DEFAULT_HP, suggest_chemberta_peft_hp),
}

LIGHTGBM_LOSS_FUNC_MAPPING = {
    "default_loss": (LIGHTGBM_DEFAULT_LOSS_DEFAULT_HP, suggest_lightgbm_default_loss_func_hp),
    "Focal_loss": (LIGHTGBM_FOCAL_LOSS_DEFAULT_HP, suggest_lightgbm_focal_loss_func_hp),
    "LA_loss": (LIGHTGBM_LA_LOSS_DEFAULT_HP, suggest_lightgbm_la_loss_func_hp),
    "LDAM_loss": (LIGHTGBM_LDAM_LOSS_DEFAULT_HP, suggest_lightgbm_ldam_loss_func_hp),
    "EQ_loss": (LIGHTGBM_EQ_LOSS_DEFAULT_HP, suggest_lightgbm_eq_loss_func_hp),
}
