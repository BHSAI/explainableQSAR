"""
dataset.py

Creation Date: 05/04/2026

Author: Yulin Zhao
"""

from torch.utils.data import Dataset
import numpy as np
from chemprop.data import MoleculeDatapoint


class GNNDataset(Dataset):
    def __init__(self, graphs, descriptors, extra_graph_features=None):
        self.graphs = graphs
        self.descriptors = descriptors
        self.extra_graph_features = extra_graph_features

        self.shape = (len(graphs),)

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        if self.extra_graph_features is None:
            return self.graphs[index], None
        return self.graphs[index], self.descriptors[self.extra_graph_features][index]

    def split(self, index: int):
        return (
            GNNDataset(
                self.graphs[:index],
                {k: v[:index] for k, v in self.descriptors.items()},
                extra_graph_features=self.extra_graph_features,
            ),
            GNNDataset(
                self.graphs[index:],
                {k: v[index:] for k, v in self.descriptors.items()},
                extra_graph_features=self.extra_graph_features,
            ),
        )

    def select(self, indicies: np.ndarray):
        return GNNDataset(
            [self.graphs[i] for i in indicies],
            {k: v[indicies] for k, v in self.descriptors.items()},
            extra_graph_features=self.extra_graph_features,
        )

    def __str__(self):
        if isinstance(self.graphs[0], MoleculeDatapoint):
            return str([d.name for d in self.graphs])
        return str(self.graphs)
