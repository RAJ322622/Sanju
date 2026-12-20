#!/usr/bin/env python3
"""
Prediction script for Fake Job Post Detection System.
Provides functionality to predict on new job postings.
"""

import argparse
import pandas as pd
import numpy as np
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import pickle
import warnings
warnings.filterwarnings('ignore')

# Import models and preprocessing
from .lstm_model import LSTMClassifier
from .bert_model import BERTModel
from .base_model import TraditionalMLModel

# Import data preprocessing
import sys
sys.path.append('src/data')
from data.preprocess import DataPreprocessor
# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Selected using validation data; applies only to Random Forest predictions.
RANDOM_FOREST_THRESHOLD = 0.35

class JobPostPredictor:
    """Main prediction class for the fake job post detection system."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the predictor."""
        self.config = self._load_config(config_path)
        self.preprocessor = DataPreprocessor(config_path)
        self.models = {}
        self.model_paths = {}
        
        # Load preprocessors if available
        try:
            self.preprocessor.load_preprocessors("models/preprocessors.pkl")
            logger.info("Preprocessors loaded successfully")
        except Exception as e:
            logger.warning(f"Could not load preprocessors: {e}")
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def load_model(self, model_type: str, model_path: str = None):
        """
        Load a trained model.
        
        Args:
            model_type: Type of model to load
            model_path: Path to the model file (optional)
        """
        if model_path is None:
            model_path = f"models/{model_type}_model.pkl"
        
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        logger.info(f"Loading {model_type.upper()} model from {model_path}")
        
        # Get model instance
        if model_type == 'lstm':
            model = LSTMClassifier()
        elif model_type == 'bert':
            model = BERTModel()
        elif model_type in ['logistic', 'svm', 'random_forest', 'xgboost']:
            model = TraditionalMLModel()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load the model
        model.load_model(model_path)
        
        # Store model
        self.models[model_type] = model
        self.model_paths[model_type] = model_path
        
        logger.info(f"{model_type.upper()} model loaded successfully!")
    
    def load_all_models(self, model_types: List[str] = None):
        """Load all available trained models."""
        if model_types is None:
            model_types = ['lstm', 'bert', 'logistic', 'random_forest', 'xgboost']
        
        for model_type in model_types:
            try:
                self.load_model(model_type)
            except Exception as e:
                logger.warning(f"Could not load {model_type} model: {e}")
    
    def prepare_single_job_posting(self, job_data: Dict[str, Any]) -> pd.DataFrame:
        """
        Prepare a single job posting for prediction.
        
        Args:
            job_data: Dictionary containing job posting data
            
        Returns:
            Prepared features as DataFrame
        """
        # Create DataFrame from job data
        df = pd.DataFrame([job_data])
        
        # Pass raw input once; this method performs feature engineering,
        # TF-IDF transformation, and scaling with the fitted training artifacts.
        features = self.preprocessor.feature_engineer.prepare_features_for_prediction(df)
        
        # Return features as-is (already a DataFrame with correct columns from saved preprocessors)
        # Avoid reconstructing column names which can cause misalignment with trained models
        if isinstance(features, pd.DataFrame):
            return features
        else:
            return pd.DataFrame(features)
    
    def predict_single(self, model_type: str, job_data: Dict[str, Any], threshold: Optional[float] = None) -> Dict[str, Any]:
        """
        Predict on a single job posting.
        
        Args:
            model_type: Type of model to use
            job_data: Job posting data
            
        Returns:
            Prediction results
        """
        if model_type not in self.models:
            raise ValueError(f"Model {model_type} not loaded. Call load_model first.")
        
        # Prepare the data only after confirming fitted preprocessing artifacts loaded.
        if self.preprocessor.feature_engineer.scaler is None:
            raise RuntimeError(
                "Preprocessors are not loaded. Check models/preprocessors.pkl "
                "and models/tfidf_vectorizer.pkl."
            )
        features = self.prepare_single_job_posting(job_data)
        
        # Make prediction
        model = self.models[model_type]
        prediction = model.predict(features)
        probability = model.predict_proba(features)
        
        # Format results
        # Handle both 0-dimensional and 1-dimensional arrays
        try:
            pred_value = prediction[0] if hasattr(prediction, '__len__') and len(prediction) > 0 else prediction
        except (TypeError, IndexError):
            pred_value = prediction
            
        try:
            prob_value = probability[0] if hasattr(probability, '__len__') and len(probability) > 0 else probability
        except (TypeError, IndexError):
            prob_value = probability
        
        # Use the user-selected fake-probability threshold when supplied.
        # Otherwise retain the validation-selected RF threshold and 0.50 for other models.
        decision_threshold = float(threshold) if threshold is not None else (RANDOM_FOREST_THRESHOLD if model_type == "random_forest" else 0.50)
        pred_value = int(float(prob_value) >= decision_threshold)

        result = {
            'prediction': int(pred_value),
            'probability': float(prob_value),
            'is_fake': bool(pred_value),
            'confidence': float(prob_value) if pred_value == 1 else float(1 - prob_value)
        }
        
        return result
    
    def predict_batch(
        self,
        model_type: str,
        job_data_list,
        threshold: Optional[float] = None,
        batch_size: int = 500,
    ) -> List[Dict[str, Any]]:
        """Predict a dataset in batches so feature engineering runs once per batch.

        ``job_data_list`` may be a pandas DataFrame or a list of dictionaries.
        For ``model_type='ensemble'``, probabilities from all loaded models are
        averaged per row, matching :meth:`ensemble_predict` semantics.
        """
        if isinstance(job_data_list, pd.DataFrame):
            input_df = job_data_list.copy()
        else:
            input_df = pd.DataFrame(job_data_list)

        if input_df.empty:
            return []
        if self.preprocessor.feature_engineer.scaler is None:
            raise RuntimeError(
                "Preprocessors are not loaded. Check models/preprocessors.pkl "
                "and models/tfidf_vectorizer.pkl."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

        if model_type == "ensemble":
            model_names = list(self.models.keys())
            if not model_names:
                raise ValueError("No models loaded for ensemble prediction")
        else:
            if model_type not in self.models:
                raise ValueError(f"Model {model_type} not loaded. Call load_model first.")
            model_names = [model_type]

        results: List[Dict[str, Any]] = []
        default_threshold = float(threshold) if threshold is not None else None

        # Chunking limits peak memory for TF-IDF feature matrices on large CSVs.
        # Normalize missing values before feature engineering. CSVs commonly
        # contain blank cells represented by numpy.nan; text vectorizers only
        # accept strings and otherwise raise "np.nan is an invalid document".
        text_columns = [
            "title", "company_profile", "description", "requirements", "benefits"
        ]
        # Match common CSV header capitalization without changing existing names.
        normalized_columns = {str(column).strip().lower(): column for column in input_df.columns}
        for canonical in text_columns:
            source_column = normalized_columns.get(canonical)
            if source_column is None:
                input_df[canonical] = ""
            elif source_column != canonical:
                input_df[canonical] = input_df[source_column]

        for chunk_start in range(0, len(input_df), batch_size):
            chunk = input_df.iloc[chunk_start:chunk_start + batch_size].copy()
            for column in text_columns:
                chunk[column] = chunk[column].where(chunk[column].notna(), "").astype(str)
                # pandas may stringify unusual null sentinels; convert them back to empty text.
                chunk[column] = chunk[column].replace({"nan": "", "None": "", "NaT": ""})
            features = self.preprocessor.feature_engineer.prepare_features_for_prediction(chunk)

            model_probabilities = {}
            model_decisions = {}
            for name in model_names:
                model = self.models[name]
                raw_probs = np.asarray(model.predict_proba(features), dtype=float)
                # Some saved sklearn classifiers/wrappers return an (n, 2)
                # matrix containing [P(real), P(fake)]. Do not flatten that
                # matrix: flattening doubles the number of values and causes
                # errors such as "returned 1000 probabilities for 500 rows".
                if raw_probs.ndim == 2:
                    if raw_probs.shape[0] != len(chunk):
                        raise ValueError(
                            f"Model {name} returned {raw_probs.shape[0]} rows for {len(chunk)} input rows"
                        )
                    if raw_probs.shape[1] == 2:
                        probs = raw_probs[:, 1]
                    elif raw_probs.shape[1] == 1:
                        probs = raw_probs[:, 0]
                    else:
                        raise ValueError(
                            f"Model {name} returned an unsupported probability shape: {raw_probs.shape}"
                        )
                elif raw_probs.ndim == 1:
                    probs = raw_probs
                else:
                    raise ValueError(
                        f"Model {name} returned an unsupported probability shape: {raw_probs.shape}"
                    )
                if len(probs) != len(chunk):
                    raise ValueError(
                        f"Model {name} returned {len(probs)} probabilities for {len(chunk)} rows"
                    )
                model_probabilities[name] = probs
                model_cutoff = default_threshold if default_threshold is not None else (
                    RANDOM_FOREST_THRESHOLD if name == "random_forest" else 0.50
                )
                model_decisions[name] = (probs >= model_cutoff).astype(np.int64)

            if model_type == "ensemble":
                probabilities = np.mean(np.vstack(list(model_probabilities.values())), axis=0)
                decision_threshold = default_threshold if default_threshold is not None else 0.50
                predictions = (probabilities >= decision_threshold).astype(np.int64)
                decision_matrix = np.vstack(list(model_decisions.values()))
                agreements = np.mean(decision_matrix == predictions.reshape(1, -1), axis=0)
            else:
                probabilities = model_probabilities[model_type]
                decision_threshold = default_threshold if default_threshold is not None else (
                    RANDOM_FOREST_THRESHOLD if model_type == "random_forest" else 0.50
                )
                predictions = (probabilities >= decision_threshold).astype(np.int64)
                agreements = None

            for local_index, (pred, prob) in enumerate(zip(predictions, probabilities)):
                pred_value = int(pred)
                prob_value = float(prob)
                result = {
                    "job_id": chunk_start + local_index,
                    "prediction": pred_value,
                    "probability": prob_value,
                    "is_fake": bool(pred_value),
                    "confidence": prob_value if pred_value == 1 else 1.0 - prob_value,
                }
                if model_type == "ensemble":
                    result["ensemble_prediction"] = pred_value
                    result["ensemble_probability"] = prob_value
                    result["model_agreement"] = float(agreements[local_index])
                    result["individual_probabilities"] = {
                        name: float(values[local_index])
                        for name, values in model_probabilities.items()
                    }
                results.append(result)

        return results

    def ensemble_predict(self, job_data: Dict[str, Any], 
                        model_types: List[str] = None,
                        threshold: Optional[float] = None) -> Dict[str, Any]:
        """
        Make ensemble prediction using multiple models.
        
        Args:
            job_data: Job posting data
            model_types: List of model types to use (default: all loaded models)
            
        Returns:
            Ensemble prediction results
        """
        if model_types is None:
            model_types = list(self.models.keys())
        
        if not model_types:
            raise ValueError("No models loaded for ensemble prediction")
        
        # Feature engineering / TF-IDF / scaling is expensive. Do it ONCE and
        # reuse the exact same feature row for every model in the ensemble.
        available = [name for name in model_types if name in self.models]
        if not available:
            raise ValueError("None of the requested models are loaded")

        features = self.prepare_single_job_posting(job_data)
        predictions = {}
        probabilities = {}
        model_threshold = float(threshold) if threshold is not None else None

        for model_type in available:
            model = self.models[model_type]
            raw_prediction = np.asarray(model.predict(features)).reshape(-1)
            raw_probability = np.asarray(model.predict_proba(features)).reshape(-1)
            if raw_probability.size == 0:
                raise ValueError(f"Model {model_type} returned no probability")
            probability = float(raw_probability[0])
            default_threshold = RANDOM_FOREST_THRESHOLD if model_type == "random_forest" else 0.50
            decision = model_threshold if model_threshold is not None else default_threshold
            predictions[model_type] = int(probability >= decision)
            probabilities[model_type] = probability

        # Average class-1 probabilities, then apply one consistent decision threshold.
        ensemble_probability = float(np.mean(list(probabilities.values())))
        decision_threshold = float(threshold) if threshold is not None else 0.50
        ensemble_prediction = int(ensemble_probability >= decision_threshold)
        pred_values = list(predictions.values())

        # Model agreement is separate from probability-based confidence.
        agreement_ratio = sum(1 for p in pred_values if p == ensemble_prediction) / len(pred_values)
        confidence = ensemble_probability if ensemble_prediction == 1 else 1.0 - ensemble_probability
        
        result = {
            'ensemble_prediction': ensemble_prediction,
            'ensemble_probability': float(ensemble_probability),
            'is_fake': bool(ensemble_prediction),
            'confidence': float(confidence),
            'decision_threshold': decision_threshold,
            'individual_predictions': predictions,
            'individual_probabilities': probabilities,
            'model_agreement': agreement_ratio
        }
        
        return result
    
    def explain_prediction(self, model_type: str, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """Explain a prediction for supported traditional ML models.

        Tree models use SHAP TreeExplainer; linear models use SHAP
        LinearExplainer. If SHAP is unavailable or incompatible with the
        installed model version, native model coefficients/importances are
        returned when available.
        """
        if model_type not in self.models:
            return {"error": f"Model {model_type} not loaded."}

        if model_type not in {"logistic", "svm", "random_forest", "xgboost"}:
            return {"error": f"Explanation is not supported for {model_type}."}

        try:
            features = self.prepare_single_job_posting(job_data)
            wrapper = self.models[model_type]
            estimator = wrapper.model
            feature_names = list(features.columns)
            values = None
            explanation_method = None

            # Prefer SHAP when it supports the installed estimator/version.
            try:
                import shap

                if model_type in {"random_forest", "xgboost"}:
                    explainer = shap.TreeExplainer(estimator)
                    raw_values = explainer.shap_values(features)
                    explanation_method = "SHAP TreeExplainer"
                else:
                    # A zero baseline is used because inference must not fit
                    # or alter the training-time preprocessing artifacts.
                    background = pd.DataFrame(
                        np.zeros((1, features.shape[1]), dtype=np.float32),
                        columns=feature_names,
                    )
                    explainer = shap.LinearExplainer(estimator, background)
                    raw_values = explainer.shap_values(features)
                    explanation_method = "SHAP LinearExplainer"

                # SHAP versions return either a list (one array per class),
                # an ndarray, or an Explanation object.
                if hasattr(raw_values, "values"):
                    raw_values = raw_values.values

                if isinstance(raw_values, list):
                    raw_values = raw_values[1] if len(raw_values) > 1 else raw_values[0]

                raw_values = np.asarray(raw_values)

                if raw_values.ndim == 3:
                    # Common layouts: (samples, features, classes) or
                    # (classes, samples, features).
                    if raw_values.shape[0] == 1 and raw_values.shape[1] == len(feature_names):
                        class_index = 1 if raw_values.shape[2] > 1 else 0
                        values = raw_values[0, :, class_index]
                    elif raw_values.shape[1] == 1 and raw_values.shape[2] == len(feature_names):
                        class_index = 1 if raw_values.shape[0] > 1 else 0
                        values = raw_values[class_index, 0, :]
                    else:
                        values = raw_values.reshape(-1, len(feature_names))[0]
                elif raw_values.ndim == 2:
                    values = raw_values[0] if raw_values.shape[0] == 1 else raw_values[:, 0]
                elif raw_values.ndim == 1:
                    values = raw_values
                else:
                    raise ValueError(f"Unexpected SHAP output shape: {raw_values.shape}")

                values = np.asarray(values, dtype=float).reshape(-1)
                if len(values) != len(feature_names):
                    raise ValueError(
                        f"SHAP returned {len(values)} values for {len(feature_names)} features"
                    )

            except Exception as shap_error:
                logger.warning(
                    "SHAP explanation unavailable for %s: %s. "
                    "Trying native feature importance.",
                    model_type,
                    shap_error,
                )

            # Native feature importance is a reliable fallback for tree
            # models; absolute coefficients are used for linear models.
            if values is None:
                if hasattr(estimator, "feature_importances_"):
                    values = np.asarray(estimator.feature_importances_, dtype=float)
                    explanation_method = "Native feature_importances_"
                elif hasattr(estimator, "coef_"):
                    coefficients = np.asarray(estimator.coef_, dtype=float)
                    if coefficients.ndim > 1:
                        coefficients = coefficients[-1]
                    values = coefficients.reshape(-1)
                    explanation_method = "Native model coefficients"
                else:
                    return {
                        "error": "Neither SHAP nor native feature importance is available for this model."
                    }

                if len(values) != len(feature_names):
                    return {
                        "error": (
                            f"Importance count ({len(values)}) does not match "
                            f"feature count ({len(feature_names)})."
                        )
                    }

            importance = {
                name: float(value)
                for name, value in zip(feature_names, values)
            }
            sorted_features = sorted(
                importance.items(), key=lambda item: abs(item[1]), reverse=True
            )

            return {
                "feature_importance": dict(sorted_features[:10]),
                "prediction": self.predict_single(model_type, job_data),
                "shap_values": values.tolist(),
                "explanation_method": explanation_method,
            }

        except Exception as e:
            logger.exception("Error explaining prediction")
            return {"error": str(e)}

    def save_predictions(self, predictions: List[Dict[str, Any]], 
                        output_path: str = "results/predictions.json"):
        """Save predictions to JSON file."""
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(predictions, f, indent=2, default=str)
        
        logger.info(f"Predictions saved to {output_path}")

def create_sample_job_posting() -> Dict[str, Any]:
    """Create a sample job posting for testing."""
    return {
        'title': 'Software Engineer',
        'location': 'San Francisco, CA',
        'department': 'Engineering',
        'salary_range': '$120k-$180k',
        'company_profile': 'Leading technology company Google',
        'description': 'We are looking for a talented software engineer to join our growing team. You will be responsible for developing high-quality software solutions, collaborating with cross-functional teams, and contributing to the overall success of our products.',
        'requirements': "Bachelor's degree in Computer Science or related field. 3+ years of software development experience. Proficiency in Python, Java, or JavaScript. Experience with cloud platforms (AWS, Azure, GCP) preferred.",
        'benefits': 'Competitive salary, health insurance, 401k matching, flexible work hours, remote work options, professional development budget, unlimited PTO.',
        'telecommuting': 1,
        'has_company_logo': 1,
        'has_questions': 0,
        'employment_type': 'Full-time',
        'required_experience': 'Mid level',
        'required_education': 'Bachelor',
        'industry': 'Technology',
        'function': 'Engineering'
    }

def create_fake_job_posting() -> Dict[str, Any]:
    """Create a sample fake job posting for testing."""
    return {
        'title': 'EARN MONEY FAST - Work from Home',
        'location': 'Remote',
        'department': 'Sales',
        'salary_range': '$5000-$10000/month',
        'company_profile': 'Fast-growing company Global Opportunities Inc',
        'description': 'EARN MONEY FAST! No experience needed. Work from home and make $5000/month. Join thousands of people who are already earning big money with our proven system.',
        'requirements': 'No experience needed! Just need a computer and internet connection. No education required. Start earning immediately.',
        'benefits': 'Earn unlimited money! No limits on your income potential. Work when you want, earn as much as you want.',
        'telecommuting': 1,
        'has_company_logo': 0,
        'has_questions': 1,
        'employment_type': 'Part-time',
        'required_experience': 'No experience',
        'required_education': 'High School',
        'industry': 'Sales',
        'function': 'Sales'
    }

def main():
    """Main function to run predictions."""
    parser = argparse.ArgumentParser(description='Predict fake job postings')
    parser.add_argument('--model', type=str, default='lstm', 
                       choices=['lstm', 'bert', 'logistic', 'svm', 'random_forest', 'xgboost', 'ensemble'],
                       help='Model type to use for prediction')
    parser.add_argument('--input', type=str, help='Job posting text or JSON file path')
    parser.add_argument('--config', type=str, default='config.yaml', help='Configuration file path')
    parser.add_argument('--output', type=str, help='Output file path for predictions')
    parser.add_argument('--explain', action='store_true', help='Provide explanation for prediction')
    parser.add_argument('--sample', action='store_true', help='Use sample job postings for testing')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = JobPostPredictor(args.config)
    
    # Load model(s)
    if args.model == 'ensemble':
        predictor.load_all_models()
    else:
        predictor.load_model(args.model)
    
    # Prepare job posting data
    if args.sample:
        # Use sample job postings
        real_job = create_sample_job_posting()
        fake_job = create_fake_job_posting()
        
        print("\n=== Sample Predictions ===")
        
        # Predict on real job
        print("\n1. Real Job Posting:")
        print(f"Title: {real_job['title']}")
        print(f"Description: {real_job['description'][:100]}...")
        
        if args.model == 'ensemble':
            result = predictor.ensemble_predict(real_job)
            print(f"Ensemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Model Agreement: {result['model_agreement']:.2%}")
        else:
            result = predictor.predict_single(args.model, real_job)
            print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
        
        # Predict on fake job
        print("\n2. Fake Job Posting:")
        print(f"Title: {fake_job['title']}")
        print(f"Description: {fake_job['description'][:100]}...")
        
        if args.model == 'ensemble':
            result = predictor.ensemble_predict(fake_job)
            print(f"Ensemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Model Agreement: {result['model_agreement']:.2%}")
        else:
            result = predictor.predict_single(args.model, fake_job)
            print(f"Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
        
        # Explain predictions if requested
        if args.explain:
            print("\n=== Explanation for Real Job ===")
            explanation = predictor.explain_prediction(args.model, real_job)
            if 'error' not in explanation:
                print("Top 5 Important Features:")
                for feature, importance in list(explanation['feature_importance'].items())[:5]:
                    print(f"  {feature}: {importance:.4f}")
    
    elif args.input:
        # Load job posting from input
        if args.input.endswith('.json'):
            with open(args.input, 'r') as f:
                job_data = json.load(f)
        else:
            # Treat input as job description text
            job_data = {
                'title': 'Job Posting',
                'description': args.input,
                'requirements': '',
                'benefits': '',
                'company_profile': '',
                'location': '',
                'department': '',
                'salary_range': '',
                'telecommuting': 0,
                'has_company_logo': 0,
                'has_questions': 0,
                'employment_type': '',
                'required_experience': '',
                'required_education': '',
                'industry': '',
                'function': ''
            }
        
        # Make prediction
        if args.model == 'ensemble':
            result = predictor.ensemble_predict(job_data)
            print(f"\nEnsemble Prediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
            print(f"Model Agreement: {result['model_agreement']:.2%}")
            
            print("\nIndividual Model Predictions:")
            for model, pred in result['individual_predictions'].items():
                prob = result['individual_probabilities'][model]
                print(f"  {model.upper()}: {'FAKE' if pred else 'REAL'} ({prob:.2%})")
        else:
            result = predictor.predict_single(args.model, job_data)
            print(f"\nPrediction: {'FAKE' if result['is_fake'] else 'REAL'}")
            print(f"Confidence: {result['confidence']:.2%}")
        
        # Save results if output path provided
        if args.output:
            predictor.save_predictions([result], args.output)
    
    else:
        print("Please provide input data using --input or use --sample for testing")
    
    logger.info("Prediction completed!")

if __name__ == "__main__":
    main() 