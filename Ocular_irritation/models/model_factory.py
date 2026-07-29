"""
Model Factory
===============

Handles all model creation, training, and evaluation.

Supported models:
- KNN
- SVM
- Bayesian (BernoulliNB)
- Logistic Regression
- Random Forest
- LightGBM
- XGBoost
- TabPFN
"""

import os
import pickle
import random
import time
import warnings

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from xgboost import XGBClassifier, callback

from config import Config
from models.base_models.similarity import SimilarityMatching
from models.lightgbm_wrapper import LightGBMWrapper
from models.torch_wrapper import TorchModel
from models.vnn_wrapper import VNNModel
from pipeline.metrics import calculate_metrics
from pipeline.preprocess import runtime_preprocess

if Config.DEVICE != "cpu":
    import cupy

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", category=UserWarning)


class ModelFactory:
    """Factory for creating ML models."""

    @staticmethod
    def create_knn(model_hyperparameters):
        """Create K-Nearest Neighbors classifier."""
        return KNeighborsClassifier(n_jobs=-1, **model_hyperparameters)

    @staticmethod
    def create_svm(model_hyperparameters, random_state=42):
        """Create Support Vector Machine classifier."""
        if Config.USE_SGD:
            return SGDClassifier(loss="hinge", n_jobs=-1, early_stopping=True, random_state=random_state, **model_hyperparameters)

        return SVC(probability=True, random_state=random_state, cache_size=8192, **model_hyperparameters)

    @staticmethod
    def create_bayesian(model_hyperparameters):
        """Create Bayesian (BernoulliNB) classifier."""
        return BernoulliNB(**model_hyperparameters)

    @staticmethod
    def create_logistic_regression(model_hyperparameters, random_state=42):
        """Create Logistic Regression classifier."""
        if Config.USE_SGD:
            return SGDClassifier(loss="log_loss", n_jobs=-1, early_stopping=True, random_state=random_state, **model_hyperparameters)

        return LogisticRegression(n_jobs=-1, max_iter=10000, random_state=random_state, **model_hyperparameters)

    @staticmethod
    def create_random_forest(model_hyperparameters, random_state=42):
        """Create Random Forest classifier."""
        return RandomForestClassifier(n_jobs=-1, random_state=random_state, **model_hyperparameters)

    @staticmethod
    def create_lightgbm(model_hyperparameters, descriptor_name, random_state=42):
        """Create LightGBM classifier."""
        return LightGBMWrapper(model_hyperparameters, descriptor_name, random_state)

    @staticmethod
    def create_xgboost(model_hyperparameters, random_state=42):
        """Create XGBoost classifier."""
        return XGBClassifier(
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
            device=Config.DEVICE,
            callbacks=[
                callback.EarlyStopping(
                    rounds=100,
                    metric_name="logloss",
                    data_name="validation_0",
                    save_best=True,
                )
            ],
            **model_hyperparameters,
        )

    @staticmethod
    def create_tabpfn(model_hyperparameters, random_state=42):
        """Create TabPFN classifier."""
        #return TabPFNClassifier.create_default_for_version(
        #    ModelVersion.V2_5,
        return TabPFNClassifier(
            model_path="/home/plu/.cache/tabpfn/tabpfn-v3-classifier-v3_20260417_binary.ckpt",
            ignore_pretraining_limits=True,
            device=Config.DEVICE,
            fit_mode="low_memory",
            memory_saving_mode=True,
            random_state=random_state,
            **model_hyperparameters,
        )

    @staticmethod
    def create_vnn(model_hyperparameters):
        """Create VNN classifier."""
        return VNNModel(**model_hyperparameters)

    @staticmethod
    def create_gcn(model_hyperparameters):
        """Create GCN classifier."""
        return TorchModel(
            "gcn",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "torch_geometric",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_gat(model_hyperparameters):
        """Create GAT classifier."""
        return TorchModel(
            "gat",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "torch_geometric",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_gin(model_hyperparameters):
        """Create GIN classifier."""
        return TorchModel(
            "gin",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "torch_geometric",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_dmpnn(model_hyperparameters):
        """Create DMPNN classifier."""
        return TorchModel(
            "dmpnn",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "chemprop",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_dnn(model_hyperparameters):
        """Create DNN classifier."""
        return TorchModel(
            "dnn",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "torch",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_chemberta_peft(model_hyperparameters):
        """Create ChemBERTa classifier."""
        return TorchModel(
            "chemberta_peft",
            {
                "training.max_num_epoch": Config.MAX_NUM_EPOCH,
                "training.early_stop_patience": 100,
                "ecosystem": "chemberta_peft",
                **{k: v for k, v in model_hyperparameters.items() if k.startswith("training.")},
            },
            {k[6:]: v for k, v in model_hyperparameters.items() if k.startswith("model.")},
        )

    @staticmethod
    def create_similarity_matching(model_hyperparameters):
        """Create SimilarityMatching classifier."""
        return SimilarityMatching(random_state=42, **model_hyperparameters)

    @classmethod
    def create(cls, model_name, model_hyperparameters, descriptor_name, random_state=42):
        """
        Create model by name.

        Args:
            model_name: One of ['KNN', 'SVM', 'Bayesian', 'LogisticRegression',
                                'RandomForest', 'LightGBM', 'XGBoost', 'TabPFN']
            random_state: Random seed
            device: Device for TabPFN ('cpu' or 'cuda')
            **kwargs: Additional model-specific arguments

        Returns:
            Scikit-learn compatible model
        """
        np.random.seed(Config.RANDOM_STATE)
        random.seed(Config.RANDOM_STATE)
        torch.manual_seed(Config.RANDOM_STATE)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        factories = {
            "KNN": cls.create_knn,
            "SVM": cls.create_svm,
            "Bayesian": cls.create_bayesian,
            "LogisticRegression": cls.create_logistic_regression,
            "RandomForest": cls.create_random_forest,
            "LightGBM[default_loss]": cls.create_lightgbm,
            "LightGBM[Focal_loss]": cls.create_lightgbm,
            "LightGBM[LA_loss]": cls.create_lightgbm,
            "LightGBM[LDAM_loss]": cls.create_lightgbm,
            "LightGBM[EQ_loss]": cls.create_lightgbm,
            "XGBoost": cls.create_xgboost,
            "TabPFN": cls.create_tabpfn,
            "VNN": cls.create_vnn,
            "GCN": cls.create_gcn,
            "GAT": cls.create_gat,
            "GIN": cls.create_gin,
            "DMPNN": cls.create_dmpnn,
            "DNN": cls.create_dnn,
            "ChemBERTa_PEFT": cls.create_chemberta_peft,
        }

        if model_name not in factories:
            raise ValueError(f"Unknown model: {model_name}")

        # Pass appropriate arguments
        if model_name in {"KNN", "Bayesian", "VNN", "GCN", "GAT", "GIN", "DMPNN", "DNN", "ChemBERTa_PEFT"}:
            return factories[model_name](model_hyperparameters)
        elif model_name.startswith("LightGBM"):
            return factories[model_name](model_hyperparameters, descriptor_name, random_state=random_state)
        else:
            return factories[model_name](model_hyperparameters, random_state=random_state)

    @staticmethod
    def train_and_evaluate(
        fold_index,
        runtime_cache_dir,
        model,
        model_name,
        descriptor_name,
        X_train,
        X_test,
        y_train,
        y_test,
        random_seed,
        output_dir=None,
        is_final_model=False,
    ):
        np.random.seed(Config.RANDOM_STATE)
        random.seed(Config.RANDOM_STATE)
        torch.manual_seed(Config.RANDOM_STATE)
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        warnings.filterwarnings("ignore", category=UserWarning)

        start_time = time.perf_counter()

        if hasattr(model, "require_es_val_dataset") and model.require_es_val_dataset:
            X_es_train, X_es_val, X_test, _, y_es_train, _ = runtime_preprocess(
                fold_index,
                runtime_cache_dir,
                descriptor_name,
                X_train,
                X_test,
                y_train=y_train,
                random_state=random_seed,
                need_val=True,
                output_dir=output_dir,
                model_name=model_name,
                is_final_model=is_final_model,
            )

            model = model.create_new_model_with_input_info(
                len(X_es_train[0][0]),
                sum(y_es_train) / len(y_es_train),
                X_es_train.descriptors[model.training_kwargs["training.extra_graph_feature"]].shape[1] if model.training_kwargs.get("training.extra_graph_feature", None) is not None else 0,
            )

            model.fit(X_es_train, X_es_val)
        elif model_name.startswith("LightGBM"):
            X_es_train, X_es_val, X_test, _, y_es_train, y_es_val = runtime_preprocess(
                fold_index,
                runtime_cache_dir,
                descriptor_name,
                X_train,
                X_test,
                y_train=y_train,
                random_state=random_seed,
                need_val=True,
                output_dir=output_dir,
                is_final_model=is_final_model,
            )
            model.fit(X_es_train, y_es_train, X_es_val, y_es_val)
        elif model_name == "XGBoost":
            X_es_train, X_es_val, X_test, _, y_es_train, y_es_val = runtime_preprocess(
                fold_index,
                runtime_cache_dir,
                descriptor_name,
                X_train,
                X_test,
                y_train=y_train,
                random_state=random_seed,
                need_val=True,
                output_dir=output_dir,
                is_final_model=is_final_model,
            )
            if Config.DEVICE == "cpu":
                model.fit(X_es_train, y_es_train, eval_set=[(X_es_val, y_es_val)], verbose=False)
            else:
                model.fit(cupy.array(X_es_train), y_es_train, eval_set=[(cupy.array(X_es_val), y_es_val)], verbose=False)
        else:
            X_train, _, X_test, _, _, _ = runtime_preprocess(
                fold_index,
                runtime_cache_dir,
                descriptor_name,
                X_train,
                X_test,
                output_dir=output_dir,
                is_final_model=is_final_model,
            )
            model.fit(X_train, y_train)

        if output_dir is not None:
            with open(os.path.join(output_dir, ("final_" if is_final_model else "") + model_name + "_" + descriptor_name + ".pkl"), "wb") as f:
                if isinstance(model, TorchModel):
                    model.model = model.model.to("cpu")
                    pickle.dump(model.export(), f)
                    model.model = model.model.to(Config.DEVICE)
                else:
                    if Config.DEVICE != "cpu":
                        if model_name == "XGBoost":
                            model.set_params(device="cpu")
                        elif model_name == "TabPFN":
                            model.to("cpu")

                    pickle.dump(model, f)

                    if Config.DEVICE != "cpu":
                        if model_name == "XGBoost":
                            model.set_params(device=Config.DEVICE)
                        elif model_name == "TabPFN":
                            model.to(Config.DEVICE)

        # Predictions
        if model_name == "XGBoost" and Config.DEVICE != "cpu":
            y_test_prob = cupy.asnumpy(model.predict_proba(cupy.array(X_test)))[:, 1]
            y_test_pred = (y_test_prob > 0.5).astype(int)
        elif model_name == "SVM" and Config.USE_SGD:
            # only skip the prob when using SGD for SVM
            y_test_prob = None
            y_test_pred = model.predict(X_test)
        elif model_name == "TabPFN":
            retry_count = 0
            batch_size = Config.TABPFN_TEST_BATCH_SIZE

            while retry_count < 3:
                try:
                    y_test_prob = []

                    for i in range(0, len(X_test), batch_size):
                        y_test_prob.append(model.predict_proba(X_test[i : i + batch_size]))

                    y_test_prob = np.concatenate(y_test_prob)[:, 1]
                    y_test_pred = (y_test_prob > 0.5).astype(int)
                    break
                except Exception as e:
                    retry_count += 1
                    batch_size = batch_size // 2
                    print(e)
        elif model_name.lower().startswith("lightgbm"):
            # lightgbm with custom loss function has its own threshold
            y_test_prob = model.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_prob > model.threshold).astype(int)
        else:
            y_test_prob = model.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_prob > 0.5).astype(int)

        print(f"fit time: {time.perf_counter() - start_time:.0f} seconds", flush=True)

        # Metrics
        try:
            metrics = calculate_metrics(y_test, y_test_pred, y_test_prob)

            # print(f"{metrics = }", flush=True)

            return metrics
        except Exception as e:
            print(e)
            return None
