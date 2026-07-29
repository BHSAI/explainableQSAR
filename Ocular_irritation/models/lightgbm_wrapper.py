"""
A wrapper for lightgbm model with different loss function
===============================
"""

import lightgbm as lgb
import numpy as np
from scipy import optimize as opt
from scipy.special import expit
from sklearn.metrics import matthews_corrcoef
from sklearn.preprocessing import binarize

from config import Config
from models.gradientboosting_loss_func import loss_wrapper


class LightGBMWrapper:
    def __init__(self, hyperparameters, descriptor_name, random_state):
        # create the loss func
        self.loss_func = None
        self.model = None

        self.loss_func_name = hyperparameters["objective"]
        self.loss_func_hyperparameters = {k[10:]: v for k, v in hyperparameters.items() if k.startswith("loss_func.") and k != "objective"}
        self.model_hyperparameters = {k: v for k, v in hyperparameters.items() if not k.startswith("loss_func.") and k != "objective"}

        self.random_state = random_state

        self.flipped_label = False

        self.threshold = 0.5

        self.device = "cpu" if descriptor_name in {"Morgan", "RDKit"} else Config.LIGHTGBM_DEVICE

    def fit(self, X_train, y_train, X_val, y_val):
        y_train = y_train.astype(int)
        y_val = y_val.astype(int)

        lightGBM_hyperparameters = {
            "random_state": self.random_state,
            "n_jobs": -1,
            "verbose": -1,
            "device_type": self.device,
            "gpu_device_id": Config.LIGHTGBM_DEVICE_ID,
            "max_bin": 63,
            "deterministic": True,
            "force_row_wise": True,
            **self.model_hyperparameters,
        }

        if self.loss_func_name == "binary":
            self.model = lgb.train(
                lightGBM_hyperparameters,
                lgb.Dataset(X_train, y_train),
                num_boost_round=Config.MAX_NUM_EPOCH,
                valid_sets=lgb.Dataset(X_val, y_val),
                callbacks=[lgb.early_stopping(100)],
            )
        else:
            if sum(y_train) > len(y_train) / 2:
                self.flipped_label = True
                y_train = 1 - y_train
                y_val = 1 - y_val

            self.loss_func = loss_wrapper(self.loss_func_name, y_true=y_train, **self.loss_func_hyperparameters)

            self.model = lgb.train(
                {"objective": self.loss_func.get_gradient, **lightGBM_hyperparameters},
                lgb.Dataset(X_train, y_train),
                num_boost_round=Config.MAX_NUM_EPOCH,
                valid_sets=lgb.Dataset(X_val, y_val),
                feval=self.loss_func.get_metric,
                callbacks=[lgb.early_stopping(100)],
            )

            # adjust the prob threshold using val dataset
            proba = expit(self.model.predict(X_val) + self.loss_func.loss_function.init_score)
            res = opt.minimize_scalar(
                lambda p: -matthews_corrcoef(
                    y_val,
                    binarize(proba.reshape(-1, 1), threshold=p),
                ),
                bounds=(0, 1),
                method="bounded",
            )
            self.threshold = res.x

    def predict(self, X_test):
        return (self.predict_proba(X_test)[:, 1] > self.threshold).astype(int)

    def predict_proba(self, X_test):
        if self.loss_func_name == "binary":
            proba = self.model.predict(X_test)
            return np.column_stack((1 - proba, proba))

        proba = expit(self.model.predict(X_test) + self.loss_func.loss_function.init_score)
        if self.flipped_label:
            return np.column_stack((proba, 1 - proba))
        return np.column_stack((1 - proba, proba))
