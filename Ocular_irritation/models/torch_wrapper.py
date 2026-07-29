"""
Wrapper for custom base model
===============================
"""

import logging
import os
import random
import string
import pickle

import numpy as np
import torch
from chemprop.data.collate import collate_batch
from lightning import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks.early_stopping import EarlyStopping
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch_geometric.loader.dataloader import Collater
from torch_geometric.transforms import AddSelfLoops, NormalizeFeatures, ToSparseTensor

from config import Config
from models.lightning_wrapper import LightningWrapper
from pipeline.dataset import GNNDataset


class TorchModel:
    def __init__(
        self,
        model_name,
        training_kwargs,
        model_kwargs,
        input_dim=-1,
        to_compile=True,
        pos_weight=torch.tensor(1.0),
        extra_graph_feature_dim=0,
        pretrained_model=None,
    ):
        self.model_name = model_name
        self.training_kwargs = training_kwargs
        self.model_kwargs = model_kwargs

        self.model = (
            LightningWrapper(
                model_name,
                training_kwargs,
                model_kwargs,
                input_dim,
                to_compile,
                pos_weight,
                extra_graph_feature_dim,
            )
            if pretrained_model is None
            else pretrained_model
        )

        match training_kwargs["ecosystem"]:
            case "torch_geometric":
                self.collate_fn = lambda dataset: (lambda batch: self.custom_collate(Collater(dataset, None, None), batch))
                self.get_ys = lambda x: torch.tensor([data.y for data in x.graphs])
                self.precision = Config.GNN_PRECISION
            case "chemprop":
                self.collate_fn = lambda _: (lambda batch: self.custom_collate(collate_batch, batch))
                self.get_ys = lambda x: torch.tensor(x.graphs.Y)
                self.precision = Config.GNN_PRECISION
            case "torch":
                self.collate_fn = lambda _: None
                self.get_ys = lambda x: x.tensors[1]
                self.precision = "32-true"
            case "chemberta_peft":
                self.collate_fn = lambda _: None
                self.get_ys = lambda x: x.tensors[2]
                self.precision = Config.PEFT_PRECISION
            case _:
                raise ValueError(f"Unknown ecosystem: {training_kwargs["ecosystem"]}")

        # create checkpoint path
        random.seed()
        self.checkpoint_path = f"{self.generate_temp_file_name()}.pt"
        while os.path.exists(
            os.path.join(
                Config.MODEL_CHECKPOINTS_DIR,
                self.checkpoint_path,
            )
        ):
            self.checkpoint_path = f"{self.generate_temp_file_name()}.pt"

        # set the randomness
        random.seed(Config.RANDOM_STATE)

        self.require_es_val_dataset = True

        # set logging level
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)

        self.generator = torch.Generator()
        self.generator.manual_seed(Config.RANDOM_STATE)

    def export(self):
        return {
            "model_name": self.model_name,
            "training_kwargs": self.training_kwargs,
            "model_kwargs": self.model_kwargs,
            "model": self.model,
        }

    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            model_info = pickle.load(f)
        return TorchModel(
            model_info["model_name"],
            model_info["training_kwargs"],
            model_info["model_kwargs"],
            pretrained_model=model_info["model"],
        )

    def custom_collate(self, graph_collate, batch):
        graphs, extra_graph_features = zip(*batch)
        if extra_graph_features[0] is None:
            return graph_collate(graphs), None
        return graph_collate(graphs), torch.stack(extra_graph_features)

    def create_new_model_with_input_info(
        self,
        input_dim,
        pos_weight,
        extra_graph_feature_dim,
    ):
        return TorchModel(
            self.model_name,
            self.training_kwargs,
            self.model_kwargs,
            input_dim=input_dim,
            pos_weight=torch.tensor(pos_weight),
            extra_graph_feature_dim=extra_graph_feature_dim,
        )

    def generate_temp_file_name(self):
        characters = string.ascii_letters + string.digits
        return "".join(random.choice(characters) for _ in range(18))

    def _get_transforms(self):
        if self.model_name.lower() == "gcn":
            if Config.USE_SPARSE_TENSOR:
                return lambda x: ToSparseTensor()(AddSelfLoops()(NormalizeFeatures()(x)))
            return lambda x: AddSelfLoops()(NormalizeFeatures()(x))
        elif self.model_name.lower() == "gat":
            if Config.USE_SPARSE_TENSOR:
                return lambda x: ToSparseTensor()(AddSelfLoops()(x))
            return AddSelfLoops()
        elif self.model_name.lower() == "gin":
            if Config.USE_SPARSE_TENSOR:
                return ToSparseTensor()
            return None
        else:
            return None

    def fit(self, X_train, X_val):
        if isinstance(X_train, GNNDataset):
            X_train.extra_graph_features = self.training_kwargs["training.extra_graph_feature"]
        if isinstance(X_val, GNNDataset):
            X_val.extra_graph_features = self.training_kwargs["training.extra_graph_feature"]

        # apply necessary transformation before training
        transforms = self._get_transforms()
        if transforms is not None:
            X_train.graphs = [transforms(data) for data in X_train.graphs]
            X_val.graphs = [transforms(data) for data in X_val.graphs]

        # move dataset to GPU if necessary
        if Config.MOVE_DATASET_TO_GPU:
            match self.training_kwargs["ecosystem"]:
                case "torch_geometric":
                    X_train.graphs = [data.to(Config.DEVICE, non_blocking=True) for data in X_train.graphs]
                    X_val.graphs = [data.to(Config.DEVICE, non_blocking=True) for data in X_val.graphs]

                    descriptor_name = self.training_kwargs["training.extra_graph_feature"]
                    if descriptor_name is not None:
                        X_train.descriptors[descriptor_name] = X_train.descriptors[descriptor_name].to(Config.DEVICE, non_blocking=True)
                        X_val.descriptors[descriptor_name] = X_val.descriptors[descriptor_name].to(Config.DEVICE, non_blocking=True)
                case "torch":
                    X_train.tensors = (X_train.tensors[0].to(Config.DEVICE, non_blocking=True), X_train.tensors[1])
                    X_val.tensors = (X_val.tensors[0].to(Config.DEVICE, non_blocking=True), X_val.tensors[1])
                case "chemberta_peft":
                    X_train.tensors = (
                        X_train.tensors[0].to(Config.DEVICE, non_blocking=True),
                        X_train.tensors[1].to(Config.DEVICE, non_blocking=True),
                        X_train.tensors[2].to(Config.DEVICE, non_blocking=True),
                    )
                    X_val.tensors = (
                        X_val.tensors[0].to(Config.DEVICE, non_blocking=True),
                        X_val.tensors[1].to(Config.DEVICE, non_blocking=True),
                        X_val.tensors[2].to(Config.DEVICE, non_blocking=True),
                    )
                case _:
                    pass

        # build the train and val dataloader
        if self.training_kwargs["training.use_weighted_random_sampler"]:
            ys = self.get_ys(X_train)
            weights = 1 / torch.tensor([len(torch.where(ys == t)[0]) for t in torch.unique(ys)])
            weights = torch.tensor([weights[int(y)] for y in ys])
            train_loader = DataLoader(
                X_train,
                batch_size=self.training_kwargs["training.batch_size"],
                sampler=WeightedRandomSampler(
                    weights,
                    num_samples=len(X_train),
                    generator=self.generator,
                ),
                collate_fn=self.collate_fn(X_train),
            )
        else:
            train_loader = DataLoader(
                X_train,
                batch_size=self.training_kwargs["training.batch_size"],
                shuffle=True,
                collate_fn=self.collate_fn(X_train),
            )

        val_loader = DataLoader(
            X_val,
            batch_size=self.training_kwargs["training.batch_size"] * 2,
            shuffle=False,
            collate_fn=self.collate_fn(X_val),
        )

        # train the model
        trainer = Trainer(
            callbacks=[
                EarlyStopping(
                    monitor="val_loss",
                    patience=self.training_kwargs["training.early_stop_patience"],
                    verbose=True,
                ),
                ModelCheckpoint(
                    monitor="val_loss",
                    dirpath=Config.MODEL_CHECKPOINTS_DIR,
                    filename=self.checkpoint_path,
                    save_weights_only=True,
                    enable_version_counter=False,
                ),
            ],
            max_epochs=self.training_kwargs["training.max_num_epoch"],
            enable_progress_bar=False,
            enable_model_summary=False,
            deterministic=True,
            num_sanity_val_steps=0,
            devices=1,
            logger=False,
            precision=self.precision,
        )
        trainer.fit(self.model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        self.model = LightningWrapper.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)

    def predict(self, X_test):
        return (self.predict_proba(X_test)[:, 1] > 0.5).astype(int)

    def predict_proba(self, X_test):
        if isinstance(X_test, GNNDataset):
            X_test.extra_graph_features = self.training_kwargs["training.extra_graph_feature"]

        # apply necessary transformation
        transforms = self._get_transforms()
        if transforms is not None:
            X_test.graphs = [transforms(data) for data in X_test.graphs]

        # build the test dataloader
        test_loader = DataLoader(
            X_test,
            batch_size=self.training_kwargs["training.batch_size"] * 2,
            shuffle=False,
            collate_fn=self.collate_fn(X_test),
        )

        # get the predictions
        preds = []
        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                batch_preds, _ = self.model(batch)
                preds.append(batch_preds.to(device="cpu").numpy())
        proba = np.concatenate(preds)

        # convert it to sklearn-like prob output format
        return np.column_stack((1 - proba, proba))
