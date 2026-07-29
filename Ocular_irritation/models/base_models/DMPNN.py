"""
DMPNNs.py

Creation Date: 03/05/2026

Author: Yulin Zhao
"""

from chemprop.models import MPNN
from chemprop.nn import BinaryClassificationFFNBase, BondMessagePassing
from chemprop.nn.agg import MeanAggregation, NormAggregation, SumAggregation
from torch.nn import Module, Sigmoid
from torch import Tensor
from chemprop.nn.metrics import BCELoss, BinaryAUROC


class MLP(BinaryClassificationFFNBase):
    n_targets = 1
    _T_default_criterion = BCELoss
    _T_default_metric = BinaryAUROC

    def train_step(self, Z: Tensor) -> Tensor:
        return super().forward(Z)


class DMPNN(Module):
    def __init__(
        self,
        gnn_dim=300,
        num_gnn_layer=3,
        linear_dim=300,
        num_linear_layer=3,
        dropout_rate=0.0,
        readout_type="add",
        use_batch_norm=False,
    ):
        super().__init__()

        message_passing = BondMessagePassing(d_h=gnn_dim, depth=num_gnn_layer)

        match readout_type:
            case "mean":
                readout_layer = MeanAggregation()
            case "add":
                readout_layer = SumAggregation()
            case "norm":
                readout_layer = NormAggregation()
            case _:
                raise ValueError(f"Unknown readout type: {readout_type}")

        mlp = MLP(
            input_dim=gnn_dim,
            hidden_dim=linear_dim,
            n_layers=num_linear_layer,
            dropout=dropout_rate,
        )

        self.model = MPNN(
            message_passing,
            readout_layer,
            mlp,
            use_batch_norm,
            None,
        )

        self.sigmoid = Sigmoid()

    def forward(self, *x):
        x = self.model(*x)
        return x if self.training else self.sigmoid(x)
