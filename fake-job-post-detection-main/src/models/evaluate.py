#!/usr/bin/env python3
"""
Model evaluation module for Fake Job Post Detection System.
Provides comprehensive evaluation metrics and visualization tools.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
import sys
sys.path.append('src/utils')
from helpers import calculate_metrics, plot_confusion_matrix, plot_roc_curve, plot_training_history

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the model evaluator."""
        self.config = self._load_config(config_path)
        self.results = {}
        
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        try:
            with open(config_path, 'r') as file:
                return yaml.safe_load(file)
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using default configuration.")
            return {}
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      y_prob: np.ndarray = None, model_name: str = "Unknown") -> Dict[str, float]:
        """
        Evaluate a single model and return comprehensive metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)
            model_name: Name of the model for logging
            
        Returns:
            Dictionary containing evaluation metrics
        """
        logger.info(f"Evaluating {model_name} model...")
        
        # Calculate basic metrics
        metrics = calculate_metrics(y_true, y_pred, y_prob)
        
        # Store results
        self.results[model_name] = {
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_prob': y_prob
        }
        
        # Log results
        logger.info(f"{model_name} Results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_multiple_models(self, model_results: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """
        Evaluate multiple models and create a comparison table.
        
        Args:
            model_results: Dictionary with model names as keys and results as values
            
        Returns:
            DataFrame with comparison of all models
        """
        logger.info("Evaluating multiple models...")
        
        comparison_data = []
        
        for model_name, results in model_results.items():
            if 'y_true' in results and 'y_pred' in results:
                metrics = calculate_metrics(
                    results['y_true'], 
                    results['y_pred'], 
                    results.get('y_prob')
                )
                
                comparison_data.append({
                    'Model': model_name,
                    **metrics
                })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by F1 score (descending)
        if 'f1_score' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('f1_score', ascending=False)
        
        self.results['comparison'] = comparison_df
        
        return comparison_df
    
    def plot_model_comparison(self, save_path: str = None) -> None:
        """Plot comparison of all evaluated models."""
        if 'comparison' not in self.results:
            logger.warning("No comparison data available. Run evaluate_multiple_models first.")
            return
        
        df = self.results['comparison']
        
        # Create subplots for different metrics
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16)
        
        # Accuracy
        axes[0, 0].bar(df['Model'], df['accuracy'])
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # F1 Score
        axes[0, 1].bar(df['Model'], df['f1_score'])
        axes[0, 1].set_title('F1 Score')
        axes[0, 1].set_ylabel('F1 Score')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Precision
        axes[1, 0].bar(df['Model'], df['precision'])
        axes[1, 0].set_title('Precision')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Recall
        axes[1, 1].bar(df['Model'], df['recall'])
        axes[1, 1].set_title('Recall')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to {save_path}")
        
        plt.show()
    
    def plot_confusion_matrices(self, save_dir: str = "results/plots") -> None:
        """Plot confusion matrices for all evaluated models."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        for model_name, results in self.results.items():
            if model_name == 'comparison':
                continue
                
            if 'y_true' in results and 'y_pred' in results:
                save_path = f"{save_dir}/{model_name}_confusion_matrix.png"
                plot_confusion_matrix(
                    results['y_true'], 
                    results['y_pred'],
                    save_path=save_path,
                    title=f"Confusion Matrix - {model_name}"
                )
    
    def plot_roc_curves(self, save_dir: str = "results/plots") -> None:
        """Plot ROC curves for all evaluated models."""
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        # Plot all ROC curves on the same graph
        plt.figure(figsize=(10, 8))
        
        for model_name, results in self.results.items():
            if model_name == 'comparison':
                continue
                
            if 'y_true' in results and 'y_prob' in results:
                from sklearn.metrics import roc_curve, auc
                fpr, tpr, _ = roc_curve(results['y_true'], results['y_prob'])
                roc_auc = auc(fpr, tpr)
                
                plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True)
        
        save_path = f"{save_dir}/roc_curves_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"ROC curves comparison saved to {save_path}")
        
        plt.show()
    
    def generate_evaluation_report(self, save_path: str = "results/evaluation_report.txt") -> None:
        """Generate a comprehensive evaluation report."""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            f.write("FAKE JOB POST DETECTION SYSTEM - EVALUATION REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            # Overall summary
            f.write("OVERALL SUMMARY\n")
            f.write("-" * 20 + "\n")
            if 'comparison' in self.results:
                df = self.results['comparison']
                f.write(f"Total models evaluated: {len(df)}\n")
                f.write(f"Best F1 Score: {df['f1_score'].max():.4f} ({df.loc[df['f1_score'].idxmax(), 'Model']})\n")
                f.write(f"Best Accuracy: {df['accuracy'].max():.4f} ({df.loc[df['accuracy'].idxmax(), 'Model']})\n")
                f.write(f"Best ROC-AUC: {df['roc_auc'].max():.4f} ({df.loc[df['roc_auc'].idxmax(), 'Model']})\n\n")
            
            # Individual model results
            f.write("INDIVIDUAL MODEL RESULTS\n")
            f.write("-" * 30 + "\n")
            
            for model_name, results in self.results.items():
                if model_name == 'comparison':
                    continue
                    
                f.write(f"\n{model_name.upper()}:\n")
                if 'metrics' in results:
                    for metric, value in results['metrics'].items():
                        f.write(f"  {metric}: {value:.4f}\n")
                f.write("\n")
            
            # Detailed comparison table
            if 'comparison' in self.results:
                f.write("DETAILED COMPARISON TABLE\n")
                f.write("-" * 30 + "\n")
                f.write(self.results['comparison'].to_string(index=False))
                f.write("\n\n")
        
        logger.info(f"Evaluation report saved to {save_path}")
    
    def save_evaluation_results(self, save_path: str = "results/evaluation_results.json") -> None:
        """Save evaluation results to JSON file."""
        import json
        
        # Convert numpy arrays to lists for JSON serialization
        serializable_results = {}
        for model_name, results in self.results.items():
            if model_name == 'comparison':
                serializable_results[model_name] = results.to_dict('records')
            else:
                serializable_results[model_name] = {
                    'metrics': results.get('metrics', {}),
                    'y_true': results.get('y_true', []).tolist() if results.get('y_true') is not None else [],
                    'y_pred': results.get('y_pred', []).tolist() if results.get('y_pred') is not None else [],
                    'y_prob': results.get('y_prob', []).tolist() if results.get('y_prob') is not None else []
                }
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Evaluation results saved to {save_path}")
    
    def load_evaluation_results(self, file_path: str) -> None:
        """Load evaluation results from JSON file."""
        import json
        
        with open(file_path, 'r') as f:
            data = json.load(f)
        
        # Convert lists back to numpy arrays
        for model_name, results in data.items():
            if model_name == 'comparison':
                self.results[model_name] = pd.DataFrame(results)
            else:
                self.results[model_name] = {
                    'metrics': results.get('metrics', {}),
                    'y_true': np.array(results.get('y_true', [])),
                    'y_pred': np.array(results.get('y_pred', [])),
                    'y_prob': np.array(results.get('y_prob', []))
                }
        
        logger.info(f"Evaluation results loaded from {file_path}")

def main():
    """Main function for command-line usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate trained models')
    parser.add_argument('--results-file', type=str, help='Path to evaluation results file')
    parser.add_argument('--output-dir', type=str, default='results', help='Output directory for plots and reports')
    parser.add_argument('--plot', action='store_true', help='Generate plots')
    parser.add_argument('--report', action='store_true', help='Generate evaluation report')
    
    args = parser.parse_args()
    
    evaluator = ModelEvaluator()
    
    if args.results_file:
        evaluator.load_evaluation_results(args.results_file)
        
        if args.plot:
            evaluator.plot_confusion_matrices(f"{args.output_dir}/plots")
            evaluator.plot_roc_curves(f"{args.output_dir}/plots")
            evaluator.plot_model_comparison(f"{args.output_dir}/model_comparison.png")
        
        if args.report:
            evaluator.generate_evaluation_report(f"{args.output_dir}/evaluation_report.txt")
            evaluator.save_evaluation_results(f"{args.output_dir}/evaluation_results.json")
    
    else:
        print("Please provide a results file to evaluate.")

if __name__ == "__main__":
    main()
