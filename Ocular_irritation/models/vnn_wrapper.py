"""
A wrapper for VNN Model
===============================
"""

import numpy as np

from models.base_models.vnn import VariableNearestNeighborsClassifier


class VNNModel:
    def __init__(self, smoothing_factor=0.2, **_):
        self.model = VariableNearestNeighborsClassifier(smoothing_factor)

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        proba = self.model.predict_proba(X)
        return np.column_stack((1 - proba, proba))
