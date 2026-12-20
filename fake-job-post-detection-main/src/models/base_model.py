#!/usr/bin/env python3
"""
Base model classes for the Fake Job Post Detection System.

Neural-network training uses mini-batches to avoid full-dataset LSTM
forward passes that can exhaust CPU/GPU memory. Traditional ML behaviour
is kept in TraditionalMLModel.
"""

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


class BaseModel(ABC):
    """Abstract base class for PyTorch models."""

    def __init__(self, config_path: str = "config.yaml"):
        self.config = self._load_config(config_path)
        self.model = None
        self.is_trained = False
        self.device = self._get_device()

    def _load_config(self, config_path: str) -> dict:
        try:
            with open(config_path, "r", encoding="utf-8") as file:
                return yaml.safe_load(file) or {}
        except FileNotFoundError:
            logger.warning("Config file %s not found; using defaults.", config_path)
            return {}

    def _get_device(self) -> torch.device:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @abstractmethod
    def build_model(self, input_dim: int) -> nn.Module:
        """Build and return the PyTorch model."""

    @abstractmethod
    def prepare_data(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Convert features and optional labels to tensors."""

    @staticmethod
    def _safe_output_shape(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Normalize model output to (batch, 1), matching BCE targets."""
        if outputs.ndim == 1:
            outputs = outputs.unsqueeze(1)
        if targets.ndim == 1:
            targets = targets.unsqueeze(1)
        return outputs

    def _run_inference_tensor(self, X_tensor: torch.Tensor, batch_size: int = 64) -> np.ndarray:
        """Run inference in chunks to avoid large activation allocations."""
        if self.model is None:
            raise ValueError("Model has not been initialized.")

        self.model.eval()
        results = []
        with torch.inference_mode():
            for start in range(0, len(X_tensor), batch_size):
                batch = X_tensor[start:start + batch_size].to(self.device)
                output = self.model(batch)
                output = output.reshape(-1)
                results.append(output.detach().cpu().numpy())

        if not results:
            return np.asarray([], dtype=np.float32)
        return np.concatenate(results).astype(np.float32, copy=False)

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Train a PyTorch model using mini-batches."""
        logger.info("Starting mini-batch model training...")

        if len(X_train) == 0:
            raise ValueError("X_train is empty.")
        if len(X_train) != len(y_train):
            raise ValueError("X_train and y_train must contain the same number of rows.")

        X_train_tensor, y_train_tensor = self.prepare_data(X_train, y_train)
        if y_train_tensor is None:
            raise ValueError("prepare_data must return training labels.")

        X_val_tensor = y_val_tensor = None
        if X_val is not None and y_val is not None:
            if len(X_val) != len(y_val):
                raise ValueError("X_val and y_val must contain the same number of rows.")
            X_val_tensor, y_val_tensor = self.prepare_data(X_val, y_val)

        # Keep the full tensors on CPU when possible; only each mini-batch
        # is transferred to the accelerator/CPU model device.
        X_train_tensor = X_train_tensor.detach().cpu().contiguous()
        y_train_tensor = y_train_tensor.detach().cpu().long().reshape(-1)
        if X_val_tensor is not None:
            X_val_tensor = X_val_tensor.detach().cpu().contiguous()
            y_val_tensor = y_val_tensor.detach().cpu().long().reshape(-1)

        if self.model is None:
            self.model = self.build_model(int(X_train.shape[1]))
        self.model.to(self.device)

        training_cfg = self.config.get("training", {}) or {}
        learning_rate = float(kwargs.get(
            "learning_rate", training_cfg.get("learning_rate", 0.001)
        ))
        num_epochs = int(kwargs.get(
            "num_epochs", training_cfg.get("num_epochs", 10)
        ))
        batch_size = int(kwargs.get(
            "batch_size", training_cfg.get("batch_size", 8)
        ))
        batch_size = max(2, batch_size)
        if num_epochs < 1:
            raise ValueError("num_epochs must be at least 1.")

        train_loader = DataLoader(
            TensorDataset(X_train_tensor, y_train_tensor),
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
            drop_last=False,
        )

        val_loader = None
        if X_val_tensor is not None:
            val_loader = DataLoader(
                TensorDataset(X_val_tensor, y_val_tensor),
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=(self.device.type == "cuda"),
                drop_last=False,
            )

        criterion = nn.BCELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        for epoch in range(num_epochs):
            self.model.train()
            total_loss = 0.0
            total_correct = 0
            total_seen = 0

            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True).float().reshape(-1, 1)

                optimizer.zero_grad(set_to_none=True)
                outputs = self.model(batch_X)
                outputs = self._safe_output_shape(outputs, batch_y)

                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()

                count = batch_y.size(0)
                total_loss += loss.item() * count
                predicted = (outputs.detach() >= 0.5).float()
                total_correct += (predicted == batch_y).sum().item()
                total_seen += count

            epoch_train_loss = total_loss / max(total_seen, 1)
            epoch_train_acc = total_correct / max(total_seen, 1)
            history["train_loss"].append(epoch_train_loss)
            history["train_acc"].append(epoch_train_acc)

            log_message = (
                f"Epoch {epoch + 1}/{num_epochs} - "
                f"Train Loss: {epoch_train_loss:.4f}, "
                f"Train Acc: {epoch_train_acc:.4f}"
            )

            if val_loader is not None:
                self.model.eval()
                val_loss_sum = 0.0
                val_correct = 0
                val_seen = 0

                with torch.inference_mode():
                    for batch_X, batch_y in val_loader:
                        batch_X = batch_X.to(self.device, non_blocking=True)
                        batch_y = batch_y.to(self.device, non_blocking=True).float().reshape(-1, 1)

                        val_outputs = self.model(batch_X)
                        val_outputs = self._safe_output_shape(val_outputs, batch_y)
                        batch_loss = criterion(val_outputs, batch_y)

                        count = batch_y.size(0)
                        val_loss_sum += batch_loss.item() * count
                        val_predicted = (val_outputs >= 0.5).float()
                        val_correct += (val_predicted == batch_y).sum().item()
                        val_seen += count

                epoch_val_loss = val_loss_sum / max(val_seen, 1)
                epoch_val_acc = val_correct / max(val_seen, 1)
                history["val_loss"].append(epoch_val_loss)
                history["val_acc"].append(epoch_val_acc)

                log_message += (
                    f", Val Loss: {epoch_val_loss:.4f}, "
                    f"Val Acc: {epoch_val_acc:.4f}"
                )

            logger.info(log_message)

        self.is_trained = True
        logger.info("Mini-batch training completed.")
        return history

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        X_tensor, _ = self.prepare_data(X)
        probabilities = self._run_inference_tensor(X_tensor)
        return (probabilities >= 0.5).astype(np.int64)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        X_tensor, _ = self.prepare_data(X)
        return self._run_inference_tensor(X_tensor)

    def save_model(self, filepath: str):
        if not self.is_trained:
            raise ValueError("Model must be trained before saving.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        input_dim = getattr(self.model, "input_dim", None)
        if input_dim is None and hasattr(self.model, "lstm"):
            input_dim = getattr(self.model.lstm, "input_size", None)
        state = {
            "model_state_dict": self.model.state_dict(),
            "config": self.config,
            "is_trained": self.is_trained,
            "input_dim": input_dim,
        }
        torch.save(state, filepath)
        logger.info("Model saved to %s", filepath)

    def load_model(self, filepath: str):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        try:
            state = torch.load(filepath, map_location=self.device, weights_only=False)
        except TypeError:
            state = torch.load(filepath, map_location=self.device)

        self.config = state.get("config", self.config)
        if self.model is None:
            input_dim = state.get("input_dim")
            if input_dim is None:
                # Infer the input size from the saved LSTM input-weight matrix.
                for key, value in state["model_state_dict"].items():
                    if key.endswith("lstm.weight_ih_l0"):
                        input_dim = int(value.shape[1])
                        break
            if input_dim is None:
                raise ValueError(
                    "Cannot infer saved model input dimension. "
                    "Rebuild the model with the original feature dimension."
                )
            self.model = self.build_model(int(input_dim)).to(self.device)

        self.model.load_state_dict(state["model_state_dict"])
        self.is_trained = bool(state.get("is_trained", True))
        logger.info("Model loaded from %s", filepath)

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score
        )

        y_true = np.asarray(y).reshape(-1).astype(int)
        probabilities = self.predict_proba(X).reshape(-1)
        predictions = (probabilities >= 0.5).astype(int)

        metrics = {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "precision": float(precision_score(y_true, predictions, zero_division=0)),
            "recall": float(recall_score(y_true, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(y_true, probabilities))
                if len(np.unique(y_true)) == 2 else float("nan")
            ),
        }
        return metrics


class TraditionalMLModel(BaseModel):
    """Base class for scikit-learn models; retains their existing behaviour."""

    def __init__(self, config_path: str = "config.yaml"):
        super().__init__(config_path)
        self.model = None
        self.scaler = None

    def build_model(self, input_dim: int) -> nn.Module:
        return nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def prepare_data(
        self, X: pd.DataFrame, y: Optional[pd.Series] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        X_array = np.asarray(X, dtype=np.float32)
        y_array = None if y is None else np.asarray(y, dtype=np.int32)
        return X_array, y_array

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        logger.info("Starting traditional ML model training...")
        X_train_array, y_train_array = self.prepare_data(X_train, y_train)
        self.model.fit(X_train_array, y_train_array)
        self.is_trained = True

        train_predictions = self.model.predict(X_train_array)
        train_acc = float((train_predictions == y_train_array).mean())
        history = {"train_acc": [train_acc]}

        if X_val is not None and y_val is not None:
            X_val_array, y_val_array = self.prepare_data(X_val, y_val)
            val_predictions = self.model.predict(X_val_array)
            val_acc = float((val_predictions == y_val_array).mean())
            history["val_acc"] = [val_acc]
            logger.info(
                "Training completed - Train Acc: %.4f, Val Acc: %.4f",
                train_acc, val_acc
            )
        else:
            logger.info("Training completed - Train Acc: %.4f", train_acc)
        return history

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        X_array, _ = self.prepare_data(X)
        return self.model.predict(X_array)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions.")
        X_array, _ = self.prepare_data(X)
        return self.model.predict_proba(X_array)[:, 1]

    def save_model(self, filepath: str):
        if not self.is_trained:
            raise ValueError("Model must be trained before saving.")
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        state = {
            "model": self.model,
            "config": self.config,
            "is_trained": self.is_trained,
        }
        with open(filepath, "wb") as file:
            pickle.dump(state, file)
        logger.info("Traditional ML model saved to %s", filepath)

    def load_model(self, filepath: str):
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        with open(filepath, "rb") as file:
            state = pickle.load(file)
        self.model = state["model"]
        self.config = state.get("config", self.config)
        self.is_trained = bool(state.get("is_trained", True))
        logger.info("Traditional ML model loaded from %s", filepath)
