#!/usr/bin/env python3
"""
Training script for the Fake Job Post Detection System.

Run from the project root:
    python -m src.models.train --model all
    python -m src.models.train --model lstm
    python -m src.models.train --model random_forest
    python -m src.models.train --model xgboost

This script uses the existing LSTMClassifier and TraditionalMLModel APIs.
GRU, CNN and BERT are deliberately not included in --model all because
their compatible implementations/data pipelines are not present in the
uploaded training script.
"""

import argparse
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    confusion_matrix,
    classification_report,
)
from sklearn.utils.class_weight import compute_class_weight

from .lstm_model import LSTMClassifier
from .base_model import TraditionalMLModel

warnings.filterwarnings("ignore", category=FutureWarning)

LOGGER = logging.getLogger("fake_job_trainer")


def setup_logging(config: dict) -> None:
    """Configure console and optional file logging."""
    logging_cfg = config.get("logging", {}) or {}
    level_name = str(logging_cfg.get("level", "INFO")).upper()
    level = getattr(logging, level_name, logging.INFO)

    handlers: List[logging.Handler] = [logging.StreamHandler()]

    log_file = Path(logging_cfg.get("file_path", "logs/app.log"))
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format=logging_cfg.get(
            "format", "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        ),
        handlers=handlers,
        force=True,
    )


class ModelTrainer:
    """Train, evaluate, compare and save supported models."""

    DEFAULT_MODELS = ["logistic", "random_forest", "xgboost", "lstm"]

    def __init__(self, config_path: str = "config.yaml"):
        self.config_path = config_path
        self.config = self._load_config(config_path)
        setup_logging(self.config)

        # Import here so the script can be run as a module from project root.
        from src.data.preprocess import DataPreprocessor

        self.preprocessor = DataPreprocessor(config_path)
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict[str, Any]] = {}

        paths_cfg = self.config.get("paths", {}) or {}
        self.models_dir = Path(paths_cfg.get("models_dir", "models"))
        self.results_dir = Path(paths_cfg.get("results_dir", "results"))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.results_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _load_config(config_path: str) -> dict:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {path.resolve()}"
            )
        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    def _processed_file(self, filename: str) -> Path:
        """Resolve processed data file from project root."""
        return Path("data") / "processed" / filename

    def load_data(self) -> Tuple[tuple, tuple, tuple]:
        """Load the already-preprocessed train, validation and test CSV files."""
        LOGGER.info("Loading processed datasets...")

        files = {
            "train": self._processed_file("train_processed.csv"),
            "validation": self._processed_file("validation_processed.csv"),
            "test": self._processed_file("test_processed.csv"),
        }

        frames: Dict[str, pd.DataFrame] = {}
        for split, path in files.items():
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {split} data: {path}. "
                    "Run the preprocessing script first."
                )
            frame = self.preprocessor.load_data(str(path))
            if not isinstance(frame, pd.DataFrame):
                frame = pd.DataFrame(frame)
            if "fraudulent" not in frame.columns:
                raise ValueError(
                    f"'fraudulent' target column not found in {path}. "
                    f"Available columns: {list(frame.columns)[:10]}"
                )
            if frame.empty:
                raise ValueError(f"{path} is empty.")
            frames[split] = frame

        train_df = frames["train"]
        val_df = frames["validation"]
        test_df = frames["test"]

        feature_columns = [c for c in train_df.columns if c != "fraudulent"]
        if not feature_columns:
            raise ValueError("No feature columns found in processed training data.")

        # Ensure validation/test have exactly the same feature columns and order.
        for split, frame in frames.items():
            missing = set(feature_columns) - set(frame.columns)
            extra = set(frame.columns) - set(feature_columns) - {"fraudulent"}
            if missing or extra:
                raise ValueError(
                    f"Feature columns mismatch in {split}: "
                    f"missing={sorted(missing)[:10]}, extra={sorted(extra)[:10]}"
                )

        def split_xy(frame: pd.DataFrame):
            X = frame.loc[:, feature_columns].copy()
            y = pd.to_numeric(frame["fraudulent"], errors="raise").astype("int64")
            # Sparse TF-IDF columns may be stored as mixed dtypes; normalize.
            X = X.replace([np.inf, -np.inf], 0).fillna(0)
            return X, y

        train_data = split_xy(train_df)
        val_data = split_xy(val_df)
        test_data = split_xy(test_df)

        LOGGER.info(
            "Data ready | train=%s validation=%s test=%s features=%s",
            len(train_data[0]),
            len(val_data[0]),
            len(test_data[0]),
            len(feature_columns),
        )
        LOGGER.info(
            "Train class counts: %s",
            train_data[1].value_counts().sort_index().to_dict(),
        )
        return train_data, val_data, test_data

    def _traditional_model(self, model_type: str) -> TraditionalMLModel:
        """Create a traditional estimator using config.yaml parameters."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.svm import SVC

        traditional_cfg = self.config.get("models", {}).get("traditional", {}) or {}
        random_state = int(
            traditional_cfg.get(
                "random_state",
                self.config.get("training", {}).get("random_state", 42),
            )
        )

        wrapper = TraditionalMLModel(config_path=self.config_path)

        if model_type == "logistic":
            params = traditional_cfg.get("logistic_regression", {}) or {}
            wrapper.model = LogisticRegression(
                random_state=random_state,
                max_iter=int(params.get("max_iter", 500)),
                solver=params.get("solver", "liblinear"),
                class_weight=params.get("class_weight", "balanced"),
                C=float(params.get("C", 1.0)),
            )

        elif model_type == "random_forest":
            params = traditional_cfg.get("random_forest", {}) or {}
            wrapper.model = RandomForestClassifier(
                n_estimators=int(params.get("n_estimators", 100)),
                max_depth=params.get("max_depth", 20),
                min_samples_split=int(params.get("min_samples_split", 4)),
                min_samples_leaf=int(params.get("min_samples_leaf", 2)),
                max_features=params.get("max_features", "sqrt"),
                class_weight=params.get("class_weight", "balanced_subsample"),
                n_jobs=int(params.get("n_jobs", -1)),
                random_state=random_state,
            )

        elif model_type == "svm":
            params = traditional_cfg.get("svm", {}) or {}
            wrapper.model = SVC(
                C=float(params.get("C", 1.0)),
                kernel=params.get("kernel", "linear"),
                probability=True,
                class_weight=params.get("class_weight", "balanced"),
                random_state=random_state,
            )

        elif model_type == "xgboost":
            try:
                from xgboost import XGBClassifier
            except ImportError as exc:
                raise ImportError(
                    "XGBoost is not installed. Install it with: pip install xgboost"
                ) from exc

            params = traditional_cfg.get("xgboost", {}) or {}
            y_train = self._current_y_train
            class_counts = pd.Series(y_train).value_counts()
            negatives = int(class_counts.get(0, 0))
            positives = int(class_counts.get(1, 0))
            automatic_scale = negatives / max(positives, 1)

            wrapper.model = XGBClassifier(
                n_estimators=int(params.get("n_estimators", 150)),
                max_depth=int(params.get("max_depth", 5)),
                learning_rate=float(params.get("learning_rate", 0.1)),
                subsample=float(params.get("subsample", 0.8)),
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                min_child_weight=float(params.get("min_child_weight", 1)),
                reg_lambda=float(params.get("reg_lambda", 1.0)),
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method=params.get("tree_method", "hist"),
                n_jobs=int(params.get("n_jobs", -1)),
                random_state=random_state,
                scale_pos_weight=float(
                    params.get("scale_pos_weight", automatic_scale)
                ),
            )
        else:
            raise ValueError(f"Unsupported traditional model: {model_type}")

        return wrapper

    def get_model(self, model_type: str):
        """Return a model instance using the current configuration."""
        model_type = model_type.lower()

        if model_type == "lstm":
            return LSTMClassifier(config_path=self.config_path)

        if model_type in {"logistic", "random_forest", "xgboost", "svm"}:
            return self._traditional_model(model_type)

        raise ValueError(
            f"Unsupported model '{model_type}'. Supported models: "
            f"{self.DEFAULT_MODELS + ['svm']}. "
            "GRU/CNN/BERT require their own compatible model classes and data pipeline."
        )

    def _training_parameters(self, model_type: str, overrides: dict) -> dict:
        """Get effective parameters for the existing model.train API."""
        training_cfg = self.config.get("training", {}) or {}
        model_cfg = self.config.get("models", {}).get(model_type, {}) or {}

        params = {
            "num_epochs": int(
                overrides.get(
                    "num_epochs",
                    model_cfg.get(
                        "num_epochs", training_cfg.get("num_epochs", 5)
                    ),
                )
            ),
            "learning_rate": float(
                overrides.get(
                    "learning_rate",
                    model_cfg.get(
                        "learning_rate",
                        training_cfg.get("learning_rate", 0.001),
                    ),
                )
            ),
            "batch_size": int(
                overrides.get(
                    "batch_size", training_cfg.get("batch_size", 256)
                )
            ),
        }
        return params

    def train_model(
        self,
        model_type: str,
        train_data: tuple,
        val_data: tuple,
        **overrides,
    ) -> Dict[str, Any]:
        LOGGER.info("Starting %s training...", model_type.upper())

        X_train, y_train = train_data
        X_val, y_val = val_data
        self._current_y_train = y_train

        model = self.get_model(model_type)
        params = self._training_parameters(model_type, overrides)

        # Traditional sklearn estimators ignore epochs/batch size. LSTM uses
        # these values through its existing BaseModel mini-batch train method.
        history = model.train(
            X_train, y_train, X_val, y_val, **params
        )

        extension = ".pt" if model_type == "lstm" else ".pkl"
        model_path = self.models_dir / f"{model_type}_model{extension}"
        model.save_model(str(model_path))

        self.models[model_type] = model
        self.results[model_type] = {
            "history": history,
            "model_path": str(model_path),
        }

        LOGGER.info("%s saved to %s", model_type.upper(), model_path)
        return self.results[model_type]

    @staticmethod
    def _probabilities(model, X: pd.DataFrame) -> np.ndarray:
        probabilities = np.asarray(model.predict_proba(X)).reshape(-1)
        if len(probabilities) != len(X):
            raise ValueError(
                "Model returned a probability count that does not match the test rows."
            )
        return np.clip(probabilities, 0.0, 1.0)

    def evaluate_model(self, model_type: str, test_data: tuple) -> Dict[str, float]:
        if model_type not in self.models:
            raise ValueError(f"{model_type} has not been trained in this run.")

        X_test, y_test = test_data
        y_true = np.asarray(y_test).astype(int).reshape(-1)
        probabilities = self._probabilities(self.models[model_type], X_test)

        threshold = float(
            self.config.get("evaluation", {}).get("confidence_threshold", 0.5)
        )
        predictions = (probabilities >= threshold).astype(int)

        metrics = {
            "accuracy": float(accuracy_score(y_true, predictions)),
            "precision": float(
                precision_score(y_true, predictions, zero_division=0)
            ),
            "recall": float(recall_score(y_true, predictions, zero_division=0)),
            "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(y_true, probabilities))
                if len(np.unique(y_true)) == 2
                else float("nan")
            ),
        }

        self.results[model_type]["test_metrics"] = metrics
        self.results[model_type]["predictions"] = predictions
        self.results[model_type]["probabilities"] = probabilities

        LOGGER.info(
            "%s test metrics | accuracy=%.4f precision=%.4f recall=%.4f "
            "f1=%.4f roc_auc=%.4f",
            model_type.upper(),
            metrics["accuracy"],
            metrics["precision"],
            metrics["recall"],
            metrics["f1_score"],
            metrics["roc_auc"],
        )
        LOGGER.info(
            "%s classification report:\n%s",
            model_type.upper(),
            classification_report(y_true, predictions, zero_division=0),
        )
        return metrics

    def train_all_models(
        self,
        train_data: tuple,
        val_data: tuple,
        test_data: tuple,
        model_types: Optional[List[str]] = None,
        **overrides,
    ) -> Dict[str, Any]:
        model_types = model_types or self.DEFAULT_MODELS
        all_results: Dict[str, Any] = {}

        LOGGER.info("Models selected for training: %s", model_types)

        for model_type in model_types:
            try:
                train_result = self.train_model(
                    model_type, train_data, val_data, **overrides
                )
                metrics = self.evaluate_model(model_type, test_data)
                all_results[model_type] = {
                    "train_result": train_result,
                    "test_metrics": metrics,
                }
            except Exception as exc:
                LOGGER.exception("Failed to train %s: %s", model_type, exc)
                all_results[model_type] = {"error": str(exc)}

        self.save_results()
        self.create_comparison_table()
        self.plot_roc_curves(test_data)
        return all_results

    def plot_training_history(
        self, model_type: str, save_path: Optional[str] = None
    ) -> None:
        result = self.results.get(model_type)
        if not result:
            LOGGER.warning("No training history available for %s", model_type)
            return

        history = result.get("history", {})
        train_loss = history.get("train_loss", [])
        val_loss = history.get("val_loss", [])
        train_acc = history.get("train_acc", [])
        val_acc = history.get("val_acc", [])

        # Traditional estimators only expose one train/validation accuracy.
        if not any([train_loss, val_loss, train_acc, val_acc]):
            LOGGER.info("No plottable history for %s.", model_type)
            return

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        if train_loss:
            axes[0].plot(train_loss, label="Train loss")
        if val_loss:
            axes[0].plot(val_loss, label="Validation loss")
        axes[0].set_title(f"{model_type.upper()} Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        if train_loss or val_loss:
            axes[0].legend()
        axes[0].grid(alpha=0.25)

        if train_acc:
            axes[1].plot(train_acc, marker="o", label="Train accuracy")
        if val_acc:
            axes[1].plot(val_acc, marker="o", label="Validation accuracy")
        axes[1].set_title(f"{model_type.upper()} Accuracy")
        axes[1].set_xlabel("Epoch / training run")
        axes[1].set_ylabel("Accuracy")
        if train_acc or val_acc:
            axes[1].legend()
        axes[1].grid(alpha=0.25)

        fig.tight_layout()
        output = Path(save_path) if save_path else (
            self.results_dir / f"{model_type}_training_history.png"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Training plot saved: %s", output)

    def plot_roc_curves(
        self, test_data: tuple, save_path: Optional[str] = None
    ) -> None:
        _, y_test = test_data
        y_true = np.asarray(y_test).astype(int).reshape(-1)

        if len(np.unique(y_true)) != 2:
            LOGGER.warning("ROC curve skipped: test set has only one class.")
            return

        fig, ax = plt.subplots(figsize=(8, 6))
        plotted = False

        for model_type, result in self.results.items():
            if "probabilities" not in result:
                continue
            probabilities = np.asarray(result["probabilities"]).reshape(-1)
            fpr, tpr, _ = roc_curve(y_true, probabilities)
            score = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{model_type.upper()} (AUC={score:.3f})")
            plotted = True

        if not plotted:
            plt.close(fig)
            return

        ax.plot([0, 1], [0, 1], "k--", label="Random")
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.05),
            xlabel="False Positive Rate",
            ylabel="True Positive Rate",
            title="ROC Curve - Model Comparison",
        )
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()

        output = Path(save_path) if save_path else self.results_dir / "roc_curves.png"
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("ROC curve saved: %s", output)

    def create_comparison_table(self) -> pd.DataFrame:
        rows = []
        for model_type, result in self.results.items():
            metrics = result.get("test_metrics")
            if not metrics:
                continue
            rows.append(
                {
                    "Model": model_type.upper(),
                    "Accuracy": metrics["accuracy"],
                    "Precision": metrics["precision"],
                    "Recall": metrics["recall"],
                    "F1-Score": metrics["f1_score"],
                    "ROC-AUC": metrics["roc_auc"],
                }
            )

        columns = [
            "Model", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"
        ]
        comparison = pd.DataFrame(rows, columns=columns)
        if not comparison.empty:
            comparison = comparison.sort_values(
                by="F1-Score", ascending=False
            ).reset_index(drop=True)

        output = self.results_dir / "model_comparison.csv"
        comparison.to_csv(output, index=False)
        LOGGER.info("Comparison table saved: %s", output)
        if not comparison.empty:
            print("\nMODEL COMPARISON")
            print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
        return comparison

    def save_results(
        self, save_path: str = "results/training_results.yaml"
    ) -> None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        serializable: Dict[str, Any] = {}
        for model_type, result in self.results.items():
            serializable[model_type] = {
                "model_path": result.get("model_path", ""),
                "test_metrics": {
                    key: (
                        float(value)
                        if value is not None and np.isfinite(value)
                        else None
                    )
                    for key, value in result.get("test_metrics", {}).items()
                },
                "error": result.get("error"),
            }

        with output.open("w", encoding="utf-8") as file:
            yaml.safe_dump(serializable, file, sort_keys=False)
        LOGGER.info("Training results saved: %s", output)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train fake job post detection models."
    )
    parser.add_argument(
        "--model",
        default="lstm",
        choices=[
            "lstm", "logistic", "random_forest", "xgboost", "svm", "all"
        ],
        help="Model to train. 'all' trains supported numeric-feature models.",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--config", default="config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    trainer = ModelTrainer(args.config)

    train_data, val_data, test_data = trainer.load_data()

    overrides = {}
    if args.epochs is not None:
        overrides["num_epochs"] = args.epochs
    if args.learning_rate is not None:
        overrides["learning_rate"] = args.learning_rate
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size

    if args.model == "all":
        trainer.train_all_models(
            train_data,
            val_data,
            test_data,
            model_types=trainer.DEFAULT_MODELS,
            **overrides,
        )
    else:
        trainer.train_model(args.model, train_data, val_data, **overrides)
        metrics = trainer.evaluate_model(args.model, test_data)
        trainer.plot_training_history(args.model)
        trainer.save_results()
        print(f"\n{args.model.upper()} TEST RESULTS")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

    LOGGER.info("Training run finished.")


if __name__ == "__main__":
    main()
