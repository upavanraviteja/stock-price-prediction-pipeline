"""
Model training module for stock price forecasting pipeline using PyTorch LSTM.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any, Optional
import json
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMModel(nn.Module):
    """
    LSTM model for stock price forecasting.
    """
    
    def __init__(self, input_size: int, hidden_size: int, num_layers: int, 
                 dropout: float = 0.2, bidirectional: bool = False):
        """
        Initialize LSTM model.
        
        Args:
            input_size: Number of input features
            hidden_size: Number of hidden units
            num_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Whether to use bidirectional LSTM
        """
        super(LSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional,
            batch_first=True
        )
        
        # Output layer
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        self.fc = nn.Linear(lstm_output_size, 1)
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # Initialize hidden state
        batch_size = x.size(0)
        device = x.device
        
        num_directions = 2 if self.bidirectional else 1
        h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
        c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
        
        # LSTM forward pass
        lstm_out, _ = self.lstm(x, (h0, c0))
        
        # Take the last output
        lstm_out = lstm_out[:, -1, :]
        
        # Apply dropout
        lstm_out = self.dropout(lstm_out)
        
        # Final prediction
        output = self.fc(lstm_out)
        
        return output


class LSTMTrainer:
    """
    LSTM model trainer for stock price forecasting.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the LSTM trainer with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path:
            with open(config_path, 'r') as file:
                self.config = json.load(file)
        else:
            self.config = {}
        
        # Model configuration
        model_config = self.config.get('model', {})
        self.model_type = model_config.get('type', 'lstm')
        
        # Architecture configuration
        arch_config = model_config.get('architecture', {})
        self.input_size = arch_config.get('input_size', 15)
        self.hidden_size = arch_config.get('hidden_size', 128)
        self.num_layers = arch_config.get('num_layers', 2)
        self.dropout = arch_config.get('dropout', 0.2)
        self.bidirectional = arch_config.get('bidirectional', False)
        
        # Training configuration
        train_config = model_config.get('training', {})
        self.batch_size = train_config.get('batch_size', 32)
        self.epochs = train_config.get('epochs', 100)
        self.learning_rate = train_config.get('learning_rate', 0.001)
        self.weight_decay = train_config.get('weight_decay', 1e-5)
        self.patience = train_config.get('patience', 10)
        self.min_delta = train_config.get('min_delta', 0.001)
        
        # Loss and optimizer
        self.loss_function = model_config.get('loss_function', 'mse')
        self.optimizer_type = model_config.get('optimizer', 'adam')
        
        # Data configuration
        data_config = self.config.get('data', {})
        self.train_test_split_ratio = data_config.get('train_test_split', 0.8)
        self.random_state = data_config.get('random_state', 42)
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model components
        self.model = None
        self.criterion = None
        self.optimizer = None
        self.scheduler = None
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
    
    def create_model(self) -> nn.Module:
        """
        Create LSTM model.
        
        Returns:
            LSTM model
        """
        model = LSTMModel(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
            bidirectional=self.bidirectional
        )
        
        return model.to(self.device)
    
    def create_criterion(self) -> nn.Module:
        """
        Create loss criterion.
        
        Returns:
            Loss criterion
        """
        if self.loss_function == 'mse':
            return nn.MSELoss()
        elif self.loss_function == 'mae':
            return nn.L1Loss()
        elif self.loss_function == 'huber':
            return nn.SmoothL1Loss()
        else:
            logger.warning(f"Unknown loss function {self.loss_function}, using MSE")
            return nn.MSELoss()
    
    def create_optimizer(self, model: nn.Module) -> optim.Optimizer:
        """
        Create optimizer.
        
        Args:
            model: Model to optimize
            
        Returns:
            Optimizer
        """
        if self.optimizer_type == 'adam':
            return optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.optimizer_type == 'sgd':
            return optim.SGD(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        elif self.optimizer_type == 'rmsprop':
            return optim.RMSprop(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        else:
            logger.warning(f"Unknown optimizer {self.optimizer_type}, using Adam")
            return optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray) -> Tuple[DataLoader, DataLoader]:
        """
        Prepare data loaders for training and validation.
        
        Args:
            X: Input sequences
            y: Target values
            
        Returns:
            Tuple of (train_loader, val_loader)
        """
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=1-self.train_test_split_ratio, 
            random_state=self.random_state, shuffle=False
        )
        
        logger.info(f"Training data shape: {X_train.shape}, {y_train.shape}")
        logger.info(f"Validation data shape: {X_val.shape}, {y_val.shape}")
        
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
        
        # Create datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # Create data loaders
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(batch_X)
            loss = self.criterion(outputs, batch_y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate_epoch(self, val_loader: DataLoader) -> float:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                # Forward pass
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train_model(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Train the LSTM model.
        
        Args:
            X: Input sequences
            y: Target values
            
        Returns:
            Training statistics
        """
        logger.info("Starting LSTM model training")
        
        # Update input size based on actual data
        self.input_size = X.shape[2]
        
        # Create model components
        self.model = self.create_model()
        self.criterion = self.create_criterion()
        self.optimizer = self.create_optimizer(self.model)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        
        # Prepare data
        train_loader, val_loader = self.prepare_data(X, y)
        
        # Training loop
        for epoch in range(self.epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Validate
            val_loss = self.validate_epoch(val_loader)
            
            # Update learning rate
            self.scheduler.step(val_loss)
            
            # Store losses
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            
            # Early stopping check
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                # Save best model
                self.best_model_state = self.model.state_dict().copy()
            else:
                self.patience_counter += 1
            
            # Log progress
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch [{epoch+1}/{self.epochs}] - "
                          f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            # Early stopping
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        # Load best model
        if hasattr(self, 'best_model_state'):
            self.model.load_state_dict(self.best_model_state)
        
        # Calculate final statistics
        stats = {
            'epochs_trained': epoch + 1,
            'best_val_loss': self.best_val_loss,
            'final_train_loss': self.train_losses[-1],
            'final_val_loss': self.val_losses[-1],
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
        
        logger.info(f"Training completed. Best validation loss: {self.best_val_loss:.6f}")
        return stats
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the trained model.
        
        Args:
            X: Input sequences
            
        Returns:
            Predictions
        """
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            # Convert to tensor
            X_tensor = torch.FloatTensor(X).to(self.device)
            
            # Make predictions in batches
            for i in range(0, len(X_tensor), self.batch_size):
                batch_X = X_tensor[i:i+self.batch_size]
                batch_pred = self.model(batch_X)
                predictions.extend(batch_pred.cpu().numpy())
        
        return np.array(predictions).flatten()
    
    def save_model(self, model_path: str, stats: Dict[str, Any] = None):
        """
        Save the trained model and statistics.
        
        Args:
            model_path: Path to save the model
            stats: Training statistics
        """
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        
        # Save model state dict
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_config': {
                'input_size': self.input_size,
                'hidden_size': self.hidden_size,
                'num_layers': self.num_layers,
                'dropout': self.dropout,
                'bidirectional': self.bidirectional
            },
            'training_config': {
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate,
                'epochs': self.epochs
            }
        }, model_path)
        
        logger.info(f"Model saved to {model_path}")
        
        # Save training statistics
        if stats:
            stats_path = model_path.replace('.pth', '_stats.json')
            
            # Convert numpy arrays to lists for JSON serialization
            serializable_stats = {}
            for key, value in stats.items():
                if isinstance(value, np.ndarray):
                    serializable_stats[key] = value.tolist()
                elif isinstance(value, (np.int64, np.int32)):
                    serializable_stats[key] = int(value)
                elif isinstance(value, (np.float64, np.float32)):
                    serializable_stats[key] = float(value)
                else:
                    serializable_stats[key] = value
            
            with open(stats_path, 'w') as f:
                json.dump(serializable_stats, f, indent=2)
            
            logger.info(f"Training statistics saved to {stats_path}")
    
    def plot_training_history(self, save_path: str = None):
        """
        Plot training history.
        
        Args:
            save_path: Path to save the plot
        """
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(self.train_losses, label='Training Loss')
        plt.plot(self.val_losses, label='Validation Loss')
        plt.title('Model Loss (Log Scale)')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.yscale('log')
        plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Training history plot saved to {save_path}")
        else:
            plt.show()


def main():
    """
    Main function for standalone execution.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='LSTM Model Training')
    parser.add_argument('--sequences-path', type=str, required=True, help='Input sequences path (.npz file)')
    parser.add_argument('--model-output-path', type=str, required=True, help='Model output path')
    parser.add_argument('--config-path', type=str, help='Configuration file path')
    parser.add_argument('--plot-path', type=str, help='Training history plot path')
    
    args = parser.parse_args()
    
    # Initialize trainer
    trainer = LSTMTrainer(args.config_path)
    
    # Load sequences
    data = np.load(args.sequences_path)
    X = data['X']
    y = data['y']
    
    logger.info(f"Loaded sequences: X shape {X.shape}, y shape {y.shape}")
    
    # Train model
    stats = trainer.train_model(X, y)
    
    # Save model
    trainer.save_model(args.model_output_path, stats)
    
    # Plot training history
    if args.plot_path:
        trainer.plot_training_history(args.plot_path)
    
    logger.info("LSTM model training completed successfully")


if __name__ == "__main__":
    main()
