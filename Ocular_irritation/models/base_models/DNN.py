"""
DNN.py

Creation Date: 04/28/2026

Author: Yulin Zhao
"""

from torch.nn import Linear, Module, ModuleList, ReLU, Dropout, Sigmoid


class DNN(Module):
    def __init__(self, input_dim, linear_dim=32, num_linear_layer=3, dropout_rate=0.5):
        super().__init__()

        self.linear_list = ModuleList(
            [
                Linear(
                    input_dim if i == 0 else linear_dim,
                    1 if i == num_linear_layer - 1 else linear_dim,
                )
                for i in range(num_linear_layer)
            ]
        )
        self.relu = ReLU()
        self.dropout = Dropout(dropout_rate)

        self.sigmoid = Sigmoid()

    def forward(self, x):
        for index, linear in enumerate(self.linear_list):
            if index != len(self.linear_list) - 1:
                x = linear(x)
                x = self.relu(x)
                x = self.dropout(x)
            else:
                x = linear(x)

        return x if self.training else self.sigmoid(x)
