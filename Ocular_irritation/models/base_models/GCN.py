"""
GCN.py

Creation Date: 02/26/2026

Author: Yulin Zhao
"""

from torch.nn import Linear, Module, ModuleList, ReLU, Dropout, Sigmoid, Softmax
from torch_geometric.nn import GCNConv, global_add_pool, global_max_pool, global_mean_pool
import torch
from torch.nn import Parameter


class GCN(Module):
    def __init__(
        self,
        node_dim=9,
        gnn_dim=32,
        linear_dim=32,
        num_gnn_layer=3,
        num_linear_layer=3,
        dropout_rate=0.5,
        readout_type="add",
        use_weighted_sum=False,
        extra_graph_feature_dim=0,
    ):
        super().__init__()
        self.dropout_rate = dropout_rate

        self.gnn_list = ModuleList(
            [
                GCNConv(
                    node_dim if i == 0 else gnn_dim,
                    gnn_dim,
                    normalize=False,
                    add_self_loops=False,
                )
                for i in range(num_gnn_layer)
            ]
        )
        self.softmax = Softmax(dim=0)

        self.linear_list = ModuleList(
            [
                Linear(
                    gnn_dim + extra_graph_feature_dim if i == 0 else linear_dim,
                    1 if i == num_linear_layer - 1 else linear_dim,
                )
                for i in range(num_linear_layer)
            ]
        )
        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)

        self.sigmoid = Sigmoid()

        self.weight = Parameter(torch.randn(gnn_dim, 1)) if use_weighted_sum else None

        match readout_type:
            case "mean":
                self.readout_layer = global_mean_pool
            case "add":
                self.readout_layer = global_add_pool
            case "max":
                self.readout_layer = global_max_pool
            case _:
                raise ValueError(f"Unknown readout type: {readout_type}")

    def forward(self, x, edge_index, batch, batch_size, extra_graph_features=None):
        for gnn in self.gnn_list:
            x = self.relu(gnn(x, edge_index))

        if self.weight is not None:
            x = x * self.softmax(x @ self.weight)

        x = self.readout_layer(x, batch, batch_size)

        if extra_graph_features is not None:
            x = torch.cat((x, extra_graph_features), dim=1)

        for index, linear in enumerate(self.linear_list):
            if index != len(self.linear_list) - 1:
                x = linear(x)
                x = self.relu(x)
                x = self.dropout(x)
            else:
                x = linear(x)

        return x if self.training else self.sigmoid(x)
