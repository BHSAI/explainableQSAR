"""
similarity.py

Creation Date: 04/28/2026

Author: Yulin Zhao
"""

import numpy as np
from scipy import optimize as opt
from scipy.sparse import coo_array
from sklearn.metrics import matthews_corrcoef
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import binarize

from models.base_models.vnn import tanimoto_matrix


class SimilarityMatching:
    def __init__(
        self,
        similarity_algo,
        weight_algo="similarity",
        random_state=42,
        smoothing_factor=0.2,
    ):
        similarity_algo = similarity_algo.lower()
        if similarity_algo == "cosine":
            self.similarity_func = cosine_similarity
        elif similarity_algo == "tanimoto":
            self.similarity_func = lambda x, y: tanimoto_matrix(coo_array(x), coo_array(y))
        else:
            raise ValueError(f"Unknown similarity func: {similarity_algo}")

        weight_algo = weight_algo.lower()
        if weight_algo == "similarity":
            self.weight_func = lambda x: x
        elif weight_algo == "inverse_dist":
            self.weight_func = lambda x: 1 / (1 - x + 1e-10)
        elif weight_algo == "gaussian":
            self.weight_func = lambda x: np.exp(-(((1 - x) / smoothing_factor) ** 2))
        else:
            raise ValueError(f"Unknown weight func: {weight_algo}")

        self.random_state = random_state

        self.X_train = None
        self.y_train = None
        self.threshold = 0.5

    def fit(self, X_train, y_train):
        self.X_train = X_train
        self.y_train = y_train

        _X_train, _X_val, _y_train, _y_val = train_test_split(
            X_train,
            y_train,
            test_size=0.25,
            random_state=self.random_state,
            stratify=y_train,
        )

        weight = self.weight_func(self.similarity_func(_X_train, _X_val))

        res = opt.minimize_scalar(
            lambda p: -matthews_corrcoef(
                _y_val,
                binarize(((weight.T @ _y_train) / weight.sum(axis=0)).reshape(-1, 1), threshold=p),
            ),
            bounds=(0, 1),
            method="bounded",
        )
        self.threshold = res.x

    def predict(self, X_test):
        weight = self.weight_func(self.similarity_func(self.X_train, X_test))

        return ((weight.T @ self.y_train) / weight.sum(axis=0) > self.threshold).astype(int)
