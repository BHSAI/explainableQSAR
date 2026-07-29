"""
lightning_wrapper.py

Creation Date: 04/28/2026

Author: Yulin Zhao
"""

import os

import torch
from lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from torch.optim import Adam

from models.torch_loss_func import FocalLoss, LabelSmoothingBCEWithLogitsLoss

from config import Config
from models.base_models.DMPNN import DMPNN
from models.base_models.DNN import DNN
from models.base_models.GAT import GAT
from models.base_models.GCN import GCN
from models.base_models.GIN import GIN
from models.base_models.ChemBERTa_PEFT import ChemBERTa_PEFT

from torch.optim.lr_scheduler import ReduceLROnPlateau


class LightningWrapper(LightningModule):
    """
    A class that wraps a torch module to lightning module
    """

    def __init__(
        self,
        model_name: str,
        training_kwargs: dict,
        model_kwargs: dict,
        input_dim: int,
        to_compile: bool,
        pos_weight: torch.tensor,
        extra_graph_feature_dim: int,
    ):
        super().__init__()
        self.save_hyperparameters()

        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

        # use tf32 if possible
        if torch.cuda.is_tf32_supported():
            print("\nEnabled TF32...\n", flush=True)

            torch.backends.fp32_precision = "tf32"
            torch.backends.cuda.matmul.fp32_precision = "tf32"
            torch.backends.cudnn.fp32_precision = "tf32"

            torch.set_float32_matmul_precision("high")

        # optimize the training speed
        torch.autograd.profiler.profile(enabled=False)
        torch.autograd.set_detect_anomaly(mode=False)

        self.training_kwargs = training_kwargs

        match training_kwargs.get("training.loss_func", "CE"):
            case "CE":
                self.criterion = BCEWithLogitsLoss()
            case "Weighted_CE":
                self.criterion = BCEWithLogitsLoss(pos_weight=pos_weight)
            case "Focal":
                self.criterion = FocalLoss(
                    alpha=training_kwargs["training.loss_func.Focal_loss.alpha"],
                    gamma=training_kwargs["training.loss_func.Focal_loss.gamma"],
                )
            case "LabelSmoothing_CE":
                self.criterion = LabelSmoothingBCEWithLogitsLoss(
                    label_smoothing=training_kwargs["training.loss_func.LabelSmoothing.LabelSmoothing"],
                )
            case "Weighted_LabelSmoothing_CE":
                self.criterion = LabelSmoothingBCEWithLogitsLoss(
                    label_smoothing=training_kwargs["training.loss_func.LabelSmoothing.LabelSmoothing"],
                    pos_weight=pos_weight,
                )
            case _:
                raise ValueError(f"Unknown loss function name: {training_kwargs["training.loss_func"]}")

        match model_name.lower():
            case "gcn":
                self.model = (
                    torch.compile(
                        GCN(
                            extra_graph_feature_dim=extra_graph_feature_dim,
                            **model_kwargs,
                        ),
                        dynamic=True,
                        mode="max-autotune-no-cudagraphs",
                    )
                    if to_compile
                    else GCN(
                        extra_graph_feature_dim=extra_graph_feature_dim,
                        **model_kwargs,
                    )
                )
            case "gat":
                self.model = (
                    torch.compile(
                        GAT(
                            extra_graph_feature_dim=extra_graph_feature_dim,
                            **model_kwargs,
                        ),
                        dynamic=True,
                        mode="max-autotune-no-cudagraphs",
                    )
                    if to_compile
                    else GAT(
                        extra_graph_feature_dim=extra_graph_feature_dim,
                        **model_kwargs,
                    )
                )
            case "gin":
                self.model = (
                    torch.compile(
                        GIN(
                            extra_graph_feature_dim=extra_graph_feature_dim,
                            **model_kwargs,
                        ),
                        dynamic=True,
                        mode="max-autotune-no-cudagraphs",
                    )
                    if to_compile
                    else GIN(
                        extra_graph_feature_dim=extra_graph_feature_dim,
                        **model_kwargs,
                    )
                )
            case "dmpnn":
                self.model = (
                    torch.compile(
                        DMPNN(**model_kwargs),
                        dynamic=True,
                        mode="max-autotune-no-cudagraphs",
                    )
                    if to_compile
                    else DMPNN(**model_kwargs)
                )
            case "dnn":
                if input_dim != -1:
                    self.model = (
                        torch.compile(
                            DNN(input_dim, **model_kwargs),
                            mode="max-autotune-no-cudagraphs",
                        )
                        if to_compile
                        else DNN(input_dim, **model_kwargs)
                    )
            case "chemberta_peft":
                self.model = (
                    torch.compile(
                        ChemBERTa_PEFT(**model_kwargs),
                        mode="max-autotune-no-cudagraphs",
                    )
                    if to_compile
                    else ChemBERTa_PEFT(**model_kwargs)
                )
            case _:
                raise ValueError(f"Unknown model name: {model_name}")

        self.model_name = model_name.lower()

    def forward(self, batch):
        loss = None

        match self.training_kwargs["ecosystem"]:
            case "torch_geometric":
                graphs, extra_graph_features = batch
                if extra_graph_features is not None:
                    extra_graph_features = extra_graph_features.to(Config.DEVICE)
                graphs = graphs.to(Config.DEVICE)

                preds = self.model(
                    graphs.x,
                    graphs.adj_t if Config.USE_SPARSE_TENSOR else graphs.edge_index,
                    graphs.batch,
                    graphs.batch_size,
                    extra_graph_features=extra_graph_features,
                ).reshape(-1)

                if graphs.y is not None:
                    loss = self.criterion(preds, torch.tensor(graphs.y, device=Config.DEVICE, dtype=torch.float))
            case "chemprop":
                graphs, _ = batch
                bmg, V_d, X_d, *_ = graphs
                bmg.to(Config.DEVICE)
                if V_d is not None:
                    V_d.to(Config.DEVICE)
                if X_d is not None:
                    X_d.to(Config.DEVICE)

                preds = self.model(bmg, V_d, X_d).reshape(-1)

                if graphs.Y is not None:
                    loss = self.criterion(preds, graphs.Y.to(device=Config.DEVICE, dtype=torch.float))
            case "torch":
                x = batch[0].to(Config.DEVICE)

                preds = self.model(x).reshape(-1)
                if len(batch) > 1:
                    loss = self.criterion(preds, batch[1].to(device=Config.DEVICE, dtype=torch.float))
            case "chemberta_peft":
                input_ids, attention_mask = batch[:2]
                input_ids, attention_mask = input_ids.to(Config.DEVICE), attention_mask.to(Config.DEVICE)

                preds = self.model(input_ids, attention_mask).reshape(-1)
                if len(batch) > 2:
                    loss = self.criterion(preds, batch[2].to(device=Config.DEVICE, dtype=torch.float))
            case _:
                raise ValueError(f"Unknown ecosystem: {self.training_kwargs["ecosystem"]}")

        return preds, loss

    def training_step(self, batch, _):
        _, loss = self(batch)
        self.log("train_loss", loss, prog_bar=True, on_epoch=True, on_step=False)
        return loss

    def validation_step(self, batch, _):
        _, loss = self(batch)
        self.log("val_loss", loss, prog_bar=True, on_epoch=True, on_step=False)

    def configure_optimizers(self):
        optimizer = Adam(
            self.model.parameters(),
            lr=self.training_kwargs["training.lr"],
            fused=True,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": ReduceLROnPlateau(optimizer, factor=0.5, patience=20),
                "monitor": "val_loss",
                "interval": "epoch",
                "frequency": 1,
            },
        }
