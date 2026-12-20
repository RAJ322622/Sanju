#!/usr/bin/env python3
"""
LSTM model implementation for Fake Job Post Detection System.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Optional, Tuple, Dict, Any
import logging
from .base_model import BaseModel

logger = logging.getLogger(__name__)

class AttentionLayer(nn.Module):
    """Attention mechanism for LSTM."""
    
    def __init__(self, hidden_dim: int):
        super(AttentionLayer, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, lstm_output):
        # lstm_output shape: (batch_size, seq_len, hidden_dim)
        attention_weights = F.softmax(self.attention(lstm_output), dim=1)
        # attention_weights shape: (batch_size, seq_len, 1)
        
        # Apply attention weights
        attended_output = torch.sum(attention_weights * lstm_output, dim=1)
        # attended_output shape: (batch_size, hidden_dim)
        
        return attended_output, attention_weights

class LSTMModel(nn.Module):
    """LSTM model for fake job post detection."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, num_layers: int = 2, 
                 dropout: float = 0.3, bidirectional: bool = True, attention: bool = True):
        super(LSTMModel, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.attention = attention
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention layer
        if attention:
            self.attention_layer = AttentionLayer(hidden_dim * 2 if bidirectional else hidden_dim)
        
        # Calculate output dimension
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_dim, hidden_dim)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
    
    def forward(self, x):
        # x shape: (batch_size, seq_len, input_dim)
        batch_size = x.size(0)
        
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), 
                        batch_size, self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), 
                        batch_size, self.hidden_dim).to(x.device)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x, (h0, c0))
        # lstm_out shape: (batch_size, seq_len, hidden_dim * 2) if bidirectional
        
        if self.attention:
            # Apply attention
            attended_output, attention_weights = self.attention_layer(lstm_out)
        else:
            # Use last hidden state
            if self.bidirectional:
                # Concatenate forward and backward hidden states
                forward_hidden = hidden[-2, :, :]
                backward_hidden = hidden[-1, :, :]
                attended_output = torch.cat((forward_hidden, backward_hidden), dim=1)
            else:
                attended_output = hidden[-1, :, :]
        
        # Fully connected layers
        x = F.relu(self.fc1(attended_output))
        x = self.bn1(x)
        x = self.dropout_layer(x)
        
        x = F.relu(self.fc2(x))
        x = self.bn2(x)
        x = self.dropout_layer(x)
        
        x = torch.sigmoid(self.fc3(x))
        
        return x

class LSTMClassifier(BaseModel):
    """LSTM-based classifier for fake job post detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        super().__init__(config_path)
        self.model_config = self.config.get('models', {}).get('lstm', {})
        
    def build_model(self, input_dim: int) -> nn.Module:
        """Build the LSTM model."""
        hidden_dim = self.model_config.get('hidden_dim', 128)
        num_layers = self.model_config.get('num_layers', 2)
        dropout = self.model_config.get('dropout', 0.3)
        bidirectional = self.model_config.get('bidirectional', True)
        attention = self.model_config.get('attention', True)
        
        model = LSTMModel(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            attention=attention
        )
        
        logger.info(f"Built LSTM model with input_dim={input_dim}, hidden_dim={hidden_dim}, "
                   f"num_layers={num_layers}, bidirectional={bidirectional}, attention={attention}")
        
        return model
    
    def prepare_data(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Prepare data for LSTM model.
        
        Args:
            X: Input features
            y: Target values (optional for inference)
            
        Returns:
            Tuple of (X_tensor, y_tensor)
        """
        # Convert to numpy arrays
        X_array = X.values.astype(np.float32)
        
        # Reshape for LSTM: (batch_size, seq_len, features)
        # For now, we'll treat each sample as a sequence of length 1
        # In a more sophisticated implementation, you might want to create sequences
        # from the TF-IDF features or use word embeddings
        X_tensor = torch.FloatTensor(X_array).unsqueeze(1)  # Add sequence dimension
        X_tensor = X_tensor.to(self.device)
        
        if y is not None:
            y_tensor = torch.LongTensor(y.values).to(self.device)
        else:
            y_tensor = None
        
        return X_tensor, y_tensor
    
    def train(self, X_train: pd.DataFrame, y_train: pd.Series, 
              X_val: Optional[pd.DataFrame] = None, y_val: Optional[pd.Series] = None,
              **kwargs) -> Dict[str, Any]:
        """Train the LSTM model with custom parameters."""
        logger.info("Starting LSTM model training...")
        
        # Override default parameters with model-specific ones
        learning_rate = kwargs.get('learning_rate', self.model_config.get('learning_rate', 0.001))
        num_epochs = kwargs.get('num_epochs', self.model_config.get('num_epochs', 10))
        batch_size = kwargs.get('batch_size', self.config.get('training', {}).get('batch_size', 32))
        
        # Call parent training method
        return super().train(X_train, y_train, X_val, y_val, 
                           learning_rate=learning_rate, num_epochs=num_epochs, batch_size=batch_size)
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions with LSTM model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        X_tensor, _ = self.prepare_data(X)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = (outputs >= 0.5).float().squeeze().cpu().numpy()
        
        return predictions
    
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities with LSTM model."""
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        self.model.eval()
        X_tensor, _ = self.prepare_data(X)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probabilities = outputs.squeeze().cpu().numpy()
        
        return probabilities

class LSTMWithEmbeddings(BaseModel):
    """LSTM model that uses word embeddings for text features."""
    
    def __init__(self, config_path: str = "config.yaml"):
        super().__init__(config_path)
        self.model_config = self.config.get('models', {}).get('lstm', {})
        self.vocab_size = None
        self.word_to_idx = None
        self.idx_to_word = None
        
    def build_vocabulary(self, texts: pd.Series, max_vocab_size: int = 10000):
        """Build vocabulary from text data."""
        from collections import Counter
        import re
        
        # Tokenize and count words
        word_counts = Counter()
        for text in texts:
            if pd.notna(text):
                words = re.findall(r'\b\w+\b', text.lower())
                word_counts.update(words)
        
        # Create vocabulary
        vocab = ['<PAD>', '<UNK>'] + [word for word, count in word_counts.most_common(max_vocab_size - 2)]
        
        self.word_to_idx = {word: idx for idx, word in enumerate(vocab)}
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        self.vocab_size = len(vocab)
        
        logger.info(f"Built vocabulary with {self.vocab_size} words")
    
    def text_to_sequence(self, text: str, max_length: int = 100) -> list:
        """Convert text to sequence of indices."""
        if pd.isna(text):
            return [0] * max_length  # Padding
        
        words = re.findall(r'\b\w+\b', text.lower())
        sequence = [self.word_to_idx.get(word, 1) for word in words[:max_length]]  # 1 is <UNK>
        
        # Pad or truncate
        if len(sequence) < max_length:
            sequence += [0] * (max_length - len(sequence))  # 0 is <PAD>
        else:
            sequence = sequence[:max_length]
        
        return sequence
    
    def build_model(self, input_dim: int) -> nn.Module:
        """Build the LSTM model with embeddings."""
        embedding_dim = self.model_config.get('embedding_dim', 300)
        hidden_dim = self.model_config.get('hidden_dim', 128)
        num_layers = self.model_config.get('num_layers', 2)
        dropout = self.model_config.get('dropout', 0.3)
        bidirectional = self.model_config.get('bidirectional', True)
        attention = self.model_config.get('attention', True)
        
        model = LSTMWithEmbeddingsModel(
            vocab_size=self.vocab_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            bidirectional=bidirectional,
            attention=attention,
            num_features=input_dim  # For non-text features
        )
        
        logger.info(f"Built LSTM model with embeddings: vocab_size={self.vocab_size}, "
                   f"embedding_dim={embedding_dim}, hidden_dim={hidden_dim}")
        
        return model
    
    def prepare_data(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare data for LSTM with embeddings."""
        # This is a simplified version - in practice, you'd need to handle text features separately
        X_array = X.values.astype(np.float32)
        X_tensor = torch.FloatTensor(X_array).unsqueeze(1)
        X_tensor = X_tensor.to(self.device)
        
        if y is not None:
            y_tensor = torch.LongTensor(y.values).to(self.device)
        else:
            y_tensor = None
        
        return X_tensor, y_tensor

class LSTMWithEmbeddingsModel(nn.Module):
    """LSTM model that combines word embeddings with other features."""
    
    def __init__(self, vocab_size: int, embedding_dim: int, hidden_dim: int, 
                 num_layers: int, dropout: float, bidirectional: bool, 
                 attention: bool, num_features: int):
        super(LSTMWithEmbeddingsModel, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.bidirectional = bidirectional
        self.attention = attention
        self.num_features = num_features
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Attention layer
        if attention:
            self.attention_layer = AttentionLayer(hidden_dim * 2 if bidirectional else hidden_dim)
        
        # Calculate dimensions
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # Feature processing
        self.feature_fc = nn.Linear(num_features, hidden_dim // 2)
        
        # Combined fully connected layers
        combined_dim = lstm_output_dim + hidden_dim // 2
        self.fc1 = nn.Linear(combined_dim, hidden_dim)
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, 1)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim // 2)
    
    def forward(self, text_sequences, features):
        # text_sequences shape: (batch_size, seq_len)
        # features shape: (batch_size, num_features)
        
        batch_size = text_sequences.size(0)
        
        # Embedding
        embedded = self.embedding(text_sequences)
        # embedded shape: (batch_size, seq_len, embedding_dim)
        
        # Initialize hidden state
        h0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), 
                        batch_size, self.hidden_dim).to(text_sequences.device)
        c0 = torch.zeros(self.num_layers * (2 if self.bidirectional else 1), 
                        batch_size, self.hidden_dim).to(text_sequences.device)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(embedded, (h0, c0))
        
        if self.attention:
            # Apply attention
            attended_output, attention_weights = self.attention_layer(lstm_out)
        else:
            # Use last hidden state
            if self.bidirectional:
                forward_hidden = hidden[-2, :, :]
                backward_hidden = hidden[-1, :, :]
                attended_output = torch.cat((forward_hidden, backward_hidden), dim=1)
            else:
                attended_output = hidden[-1, :, :]
        
        # Process features
        feature_output = F.relu(self.feature_fc(features))
        
        # Combine LSTM and feature outputs
        combined = torch.cat((attended_output, feature_output), dim=1)
        
        # Fully connected layers
        x = F.relu(self.fc1(combined))
        x = self.bn1(x)
        x = self.dropout_layer(x)
        
        x = F.relu(self.fc2(x))
        x = self.bn2(x)
        x = self.dropout_layer(x)
        
        x = torch.sigmoid(self.fc3(x))
        
        return x 