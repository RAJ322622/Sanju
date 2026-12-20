#!/usr/bin/env python3
"""
BERT model implementation for Fake Job Post Detection System.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
import logging
from transformers import BertTokenizer, BertModel, BertConfig
from .base_model import BaseModel
from pathlib import Path

logger = logging.getLogger(__name__)

class BERTClassifier(nn.Module):
    """BERT-based classifier for fake job post detection."""
    
    def __init__(self, bert_model_name: str = "bert-base-uncased", 
                 num_classes: int = 1, dropout: float = 0.3, 
                 freeze_bert: bool = False):
        super(BERTClassifier, self).__init__()
        
        self.bert_model_name = bert_model_name
        self.num_classes = num_classes
        self.dropout = dropout
        self.freeze_bert = freeze_bert
        
        # Load BERT model and tokenizer
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        
        # Freeze BERT layers if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Get BERT output dimension
        bert_output_dim = self.bert.config.hidden_size
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(bert_output_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
            nn.Sigmoid()
        )
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
    
    def forward(self, input_ids, attention_mask, token_type_ids=None):
        # BERT forward pass
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        
        # Classification head
        x = self.classifier[0](pooled_output)  # Dropout
        x = self.classifier[1](x)  # Linear
        x = self.classifier[2](x)  # ReLU
        x = self.bn1(x)
        x = self.classifier[3](x)  # Dropout
        x = self.classifier[4](x)  # Linear
        x = self.classifier[5](x)  # ReLU
        x = self.bn2(x)
        x = self.classifier[6](x)  # Dropout
        x = self.classifier[7](x)  # Linear
        x = self.classifier[8](x)  # Sigmoid
        
        return x

class BERTWithFeatures(nn.Module):
    """BERT model that combines text features with additional metadata features."""
    
    def __init__(self, bert_model_name: str = "bert-base-uncased", 
                 num_features: int = 0, num_classes: int = 1, 
                 dropout: float = 0.3, freeze_bert: bool = False):
        super(BERTWithFeatures, self).__init__()
        
        self.bert_model_name = bert_model_name
        self.num_features = num_features
        self.num_classes = num_classes
        self.dropout = dropout
        self.freeze_bert = freeze_bert
        
        # Load BERT model and tokenizer
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        
        # Freeze BERT layers if specified
        if freeze_bert:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        # Get BERT output dimension
        bert_output_dim = self.bert.config.hidden_size
        
        # Feature processing layer
        if num_features > 0:
            self.feature_layer = nn.Sequential(
                nn.Linear(num_features, 256),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            combined_dim = bert_output_dim + 128
        else:
            self.feature_layer = None
            combined_dim = bert_output_dim
        
        # Combined classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(combined_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
            nn.Sigmoid()
        )
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
    
    def forward(self, input_ids, attention_mask, token_type_ids=None, features=None):
        # BERT forward pass
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.pooler_output
        
        # Process additional features if provided
        if features is not None and self.feature_layer is not None:
            feature_output = self.feature_layer(features)
            # Combine BERT output with features
            combined = torch.cat((pooled_output, feature_output), dim=1)
        else:
            combined = pooled_output
        
        # Classification head
        x = self.classifier[0](combined)  # Dropout
        x = self.classifier[1](x)  # Linear
        x = self.classifier[2](x)  # ReLU
        x = self.bn1(x)
        x = self.classifier[3](x)  # Dropout
        x = self.classifier[4](x)  # Linear
        x = self.classifier[5](x)  # ReLU
        x = self.bn2(x)
        x = self.classifier[6](x)  # Dropout
        x = self.classifier[7](x)  # Linear
        x = self.classifier[8](x)  # Sigmoid
        
        return x

class BERTModel(BaseModel):
    """BERT-based classifier for fake job post detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        super().__init__(config_path)
        self.model_config = self.config.get('models', {}).get('bert', {})
        self.tokenizer = None
        self.max_length = self.model_config.get('max_length', 512)
        self.use_features = True  # Whether to use additional features
        
    def build_model(self, input_dim: int) -> nn.Module:
        """Build the BERT model."""
        model_name = self.model_config.get('model_name', 'bert-base-uncased')
        dropout = self.model_config.get('dropout', 0.3)
        freeze_bert = self.model_config.get('freeze_bert', False)
        
        # Initialize tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
        # Build model
        if self.use_features and input_dim > 0:
            model = BERTWithFeatures(
                bert_model_name=model_name,
                num_features=input_dim,
                dropout=dropout,
                freeze_bert=freeze_bert
            )
        else:
            model = BERTClassifier(
                bert_model_name=model_name,
                dropout=dropout,
                freeze_bert=freeze_bert
            )
        
        logger.info(f"Built BERT model: {model_name}, dropout={dropout}, "
                   f"freeze_bert={freeze_bert}, use_features={self.use_features}")
        
        return model
    
    def prepare_data(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Prepare data for BERT model.
        
        Args:
            X: Input features (should include text column)
            y: Target values (optional for inference)
            
        Returns:
            Tuple of (bert_inputs, y_tensor)
        """
        if self.tokenizer is None:
            raise ValueError("Tokenizer not initialized. Call build_model first.")
        
        # Extract text column (assuming 'combined_text' or 'description' column exists)
        text_column = None
        for col in ['combined_text', 'description', 'processed_text']:
            if col in X.columns:
                text_column = col
                break
        
        if text_column is None:
            raise ValueError("No text column found in data. Expected 'combined_text', 'description', or 'processed_text'")
        
        texts = X[text_column].fillna('')
        
        # Tokenize texts
        bert_inputs = self.tokenizer(
            texts.tolist(),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Move to device
        for key in bert_inputs:
            bert_inputs[key] = bert_inputs[key].to(self.device)
        
        # Prepare additional features if using BERTWithFeatures
        if self.use_features and isinstance(self.model, BERTWithFeatures):
            # Remove text columns from features
            feature_columns = [col for col in X.columns if col not in 
                             ['combined_text', 'description', 'processed_text', 'title', 
                              'company_profile', 'requirements', 'benefits']]
            
            if feature_columns:
                features = X[feature_columns].values.astype(np.float32)
                features_tensor = torch.FloatTensor(features).to(self.device)
                bert_inputs['features'] = features_tensor
        
        if y is not None:
            y_tensor = torch.LongTensor(y.values).to(self.device)
        else:
            y_tensor = None
        
        return bert_inputs, y_tensor
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """Train the BERT model with custom parameters."""
        logger.info("Starting BERT model training...")
        
        # Override default parameters with model-specific ones
        learning_rate = kwargs.get('learning_rate', self.model_config.get('learning_rate', 2e-5))
        num_epochs = kwargs.get('num_epochs', self.model_config.get('num_epochs', 3))
        batch_size = kwargs.get('batch_size', self.model_config.get('batch_size', 16))
        
        # Build model if not already built
        if self.model is None:
            input_dim = X_train.shape[1]
            self.model = self.build_model(input_dim)
            self.model.to(self.device)
        
        # Prepare data
        train_inputs, train_targets = self.prepare_data(X_train, y_train)
        
        if X_val is not None and y_val is not None:
            val_inputs, val_targets = self.prepare_data(X_val, y_val)
        else:
            val_inputs, val_targets = None, None
        
        # Loss function and optimizer
        criterion = nn.BCELoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=learning_rate, weight_decay=0.01)
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        # Training history
        history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # Training loop
        for epoch in range(num_epochs):
            # Training phase
            self.model.train()
            optimizer.zero_grad()
            
            # Forward pass
            if isinstance(self.model, BERTWithFeatures) and 'features' in train_inputs:
                outputs = self.model(
                    input_ids=train_inputs['input_ids'],
                    attention_mask=train_inputs['attention_mask'],
                    token_type_ids=train_inputs.get('token_type_ids'),
                    features=train_inputs['features']
                )
            else:
                outputs = self.model(
                    input_ids=train_inputs['input_ids'],
                    attention_mask=train_inputs['attention_mask'],
                    token_type_ids=train_inputs.get('token_type_ids')
                )
            
            loss = criterion(outputs, train_targets.float().unsqueeze(1))
            
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Calculate training accuracy
            predictions = (outputs >= 0.5).float()
            train_acc = (predictions.squeeze() == train_targets).float().mean().item()
            
            history['train_loss'].append(loss.item())
            history['train_acc'].append(train_acc)
            
            # Validation phase
            if val_inputs is not None:
                self.model.eval()
                with torch.no_grad():
                    if isinstance(self.model, BERTWithFeatures) and 'features' in val_inputs:
                        val_outputs = self.model(
                            input_ids=val_inputs['input_ids'],
                            attention_mask=val_inputs['attention_mask'],
                            token_type_ids=val_inputs.get('token_type_ids'),
                            features=val_inputs['features']
                        )
                    else:
                        val_outputs = self.model(
                            input_ids=val_inputs['input_ids'],
                            attention_mask=val_inputs['attention_mask'],
                            token_type_ids=val_inputs.get('token_type_ids')
                        )
                    
                    val_loss = criterion(val_outputs, val_targets.float().unsqueeze(1))
                    
                    val_predictions = (val_outputs >= 0.5).float()
                    val_acc = (val_predictions.squeeze() == val_targets).float().mean().item()
                    
                    history['val_loss'].append(val_loss.item())
                    history['val_acc'].append(val_acc)
                
                logger.info(f"Epoch {epoch+1}/{num_epochs} - "
                          f"Train Loss: {loss.item():.4f}, Train Acc: {train_acc:.4f}, "
                          f"Val Loss: {val_loss.item():.4f}, Val Acc: {val_acc:.4f}")
            else:
                logger.info(f"Epoch {epoch+1}/{num_epochs} - "
                          f"Train Loss: {loss.item():.4f}, Train Acc: {train_acc:.4f}")
        
        self.is_trained = True
        logger.info("BERT training completed!")
        return history
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with BERT model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        inputs, _ = self.prepare_data(X)
        
        with torch.no_grad():
            if isinstance(self.model, BERTWithFeatures) and 'features' in inputs:
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    token_type_ids=inputs.get('token_type_ids'),
                    features=inputs['features']
                )
            else:
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    token_type_ids=inputs.get('token_type_ids')
                )
            
            predictions = (outputs >= 0.5).float().squeeze().cpu().numpy()
        
        return predictions
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities with BERT model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        inputs, _ = self.prepare_data(X)
        
        with torch.no_grad():
            if isinstance(self.model, BERTWithFeatures) and 'features' in inputs:
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    token_type_ids=inputs.get('token_type_ids'),
                    features=inputs['features']
                )
            else:
                outputs = self.model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask'],
                    token_type_ids=inputs.get('token_type_ids')
                )
            
            probabilities = outputs.squeeze().cpu().numpy()
        
        return probabilities
    
    def save_model(self, filepath: str):
        """Save the BERT model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        
        model_state = {
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'is_trained': self.is_trained,
            'tokenizer_name': self.model_config.get('model_name', 'bert-base-uncased'),
            'max_length': self.max_length,
            'use_features': self.use_features
        }
        
        torch.save(model_state, filepath)
        logger.info(f"BERT model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained BERT model."""
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_state = torch.load(filepath, map_location=self.device)
        
        # Load configuration
        self.config = model_state.get('config', self.config)
        self.max_length = model_state.get('max_length', 512)
        self.use_features = model_state.get('use_features', True)
        
        # Build model
        if self.model is None:
            # We need input_dim to build the model
            # This should be handled by the specific model implementation
            raise ValueError("Model must be built before loading weights")
        
        # Load weights
        self.model.load_state_dict(model_state['model_state_dict'])
        self.is_trained = model_state.get('is_trained', True)
        
        logger.info(f"BERT model loaded from {filepath}") 