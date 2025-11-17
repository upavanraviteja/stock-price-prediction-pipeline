"""
Inference module for stock price forecasting pipeline.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Tuple, Optional
import json
import os
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LSTMModel(nn.Module):
    """
    LSTM model for stock price forecasting (same as in trainer).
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


class StockPredictor:
    """
    Stock price predictor using trained LSTM model.
    """
    
    def __init__(self, model_path: str, config_path: str = None, scaler_path: str = None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to trained model
            config_path: Path to configuration file
            scaler_path: Path to fitted scaler (optional)
        """
        self.model_path = model_path
        self.config_path = config_path
        self.scaler_path = scaler_path
        
        # Load configuration
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as file:
                self.config = json.load(file)
        else:
            self.config = {}
        
        # Data configuration
        data_config = self.config.get('data', {})
        self.sequence_length = data_config.get('sequence_length', 60)
        
        # Feature engineering configuration
        fe_config = self.config.get('feature_engineering', {})
        self.normalize_features = fe_config.get('normalize_features', True)
        self.feature_scaling = fe_config.get('feature_scaling', 'minmax')
        
        # Device configuration
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize components
        self.model = None
        self.scaler = None
        self.model_config = None
        
        # Load model and scaler
        self.load_model()
        self.load_scaler()
    
    def load_model(self):
        """
        Load the trained LSTM model.
        """
        try:
            logger.info(f"Loading model from {self.model_path}")
            
            # Load model checkpoint
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Extract model configuration
            self.model_config = checkpoint['model_config']
            
            # Create model
            self.model = LSTMModel(
                input_size=self.model_config['input_size'],
                hidden_size=self.model_config['hidden_size'],
                num_layers=self.model_config['num_layers'],
                dropout=self.model_config['dropout'],
                bidirectional=self.model_config['bidirectional']
            )
            
            # Load model state
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise
    
    def load_scaler(self):
        """
        Load the fitted scaler.
        """
        if not self.normalize_features:
            logger.info("Feature normalization disabled")
            return
        
        try:
            if self.scaler_path and os.path.exists(self.scaler_path):
                logger.info(f"Loading scaler from {self.scaler_path}")
                import joblib
                self.scaler = joblib.load(self.scaler_path)
            else:
                # Create new scaler (will need to be fitted)
                if self.feature_scaling == 'minmax':
                    self.scaler = MinMaxScaler()
                elif self.feature_scaling == 'standard':
                    self.scaler = StandardScaler()
                else:
                    self.scaler = None
                
                logger.warning("Scaler not found. Will need to fit on new data.")
                
        except Exception as e:
            logger.error(f"Error loading scaler: {str(e)}")
            self.scaler = None
    
    def prepare_features(self, df: pd.DataFrame, fit_scaler: bool = False) -> np.ndarray:
        """
        Prepare features for prediction.
        
        Args:
            df: Input DataFrame with features
            fit_scaler: Whether to fit the scaler (for new data)
            
        Returns:
            Prepared feature array
        """
        # Select feature columns (exclude date if present)
        feature_columns = [col for col in df.columns if col != 'date']
        
        # Ensure we have the expected number of features
        expected_features = self.model_config['input_size']
        if len(feature_columns) != expected_features:
            logger.warning(f"Expected {expected_features} features, got {len(feature_columns)}")
        
        # Get feature data
        feature_data = df[feature_columns].copy()
        
        # Normalize features if enabled
        if self.normalize_features and self.scaler is not None:
            if fit_scaler:
                logger.info("Fitting scaler on new data")
                feature_data[feature_columns] = self.scaler.fit_transform(feature_data[feature_columns])
            else:
                logger.info("Transforming features using fitted scaler")
                feature_data[feature_columns] = self.scaler.transform(feature_data[feature_columns])
        
        return feature_data.values
    
    def create_sequences(self, data: np.ndarray) -> np.ndarray:
        """
        Create sequences for prediction.
        
        Args:
            data: Input data array
            
        Returns:
            Sequences array
        """
        if len(data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} data points for prediction")
        
        sequences = []
        
        # Create sequences from the end of the data
        for i in range(self.sequence_length, len(data) + 1):
            seq = data[i-self.sequence_length:i]
            sequences.append(seq)
        
        return np.array(sequences)
    
    def predict_single(self, sequence: np.ndarray) -> float:
        """
        Make a single prediction.
        
        Args:
            sequence: Input sequence of shape (sequence_length, num_features)
            
        Returns:
            Predicted value
        """
        # Convert to tensor and add batch dimension
        sequence_tensor = torch.FloatTensor(sequence).unsqueeze(0).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            prediction = self.model(sequence_tensor)
            return prediction.cpu().numpy().item()
    
    def predict_batch(self, sequences: np.ndarray, batch_size: int = 32) -> np.ndarray:
        """
        Make batch predictions.
        
        Args:
            sequences: Input sequences of shape (num_sequences, sequence_length, num_features)
            batch_size: Batch size for prediction
            
        Returns:
            Predicted values
        """
        predictions = []
        
        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch_sequences = sequences[i:i+batch_size]
                batch_tensor = torch.FloatTensor(batch_sequences).to(self.device)
                
                batch_predictions = self.model(batch_tensor)
                predictions.extend(batch_predictions.cpu().numpy().flatten())
        
        return np.array(predictions)
    
    def predict(self, df: pd.DataFrame, fit_scaler: bool = False) -> Dict[str, Any]:
        """
        Make predictions on input data.
        
        Args:
            df: Input DataFrame with features
            fit_scaler: Whether to fit scaler on this data
            
        Returns:
            Dictionary with predictions and metadata
        """
        logger.info("Making predictions")
        
        # Prepare features
        feature_data = self.prepare_features(df, fit_scaler=fit_scaler)
        
        # Create sequences
        sequences = self.create_sequences(feature_data)
        
        # Make predictions
        predictions = self.predict_batch(sequences)
        
        # Prepare results
        results = {
            'predictions': predictions,
            'num_predictions': len(predictions),
            'sequence_length': self.sequence_length,
            'input_features': feature_data.shape[1],
            'model_config': self.model_config
        }
        
        # Add dates if available
        if 'date' in df.columns:
            # Align dates with predictions (skip first sequence_length-1 dates)
            prediction_dates = df['date'].iloc[self.sequence_length-1:].values
            if len(prediction_dates) == len(predictions):
                results['dates'] = prediction_dates
        
        logger.info(f"Generated {len(predictions)} predictions")
        
        return results
    
    def predict_next(self, df: pd.DataFrame, steps: int = 1) -> Dict[str, Any]:
        """
        Predict next N steps using recursive prediction.
        
        Args:
            df: Input DataFrame with historical data
            steps: Number of future steps to predict
            
        Returns:
            Dictionary with future predictions
        """
        logger.info(f"Predicting next {steps} steps")
        
        # Prepare initial features
        feature_data = self.prepare_features(df, fit_scaler=False)
        
        # Get the last sequence
        if len(feature_data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} data points")
        
        last_sequence = feature_data[-self.sequence_length:].copy()
        
        future_predictions = []
        
        for step in range(steps):
            # Make prediction for current sequence
            prediction = self.predict_single(last_sequence)
            future_predictions.append(prediction)
            
            # Update sequence for next prediction
            # Shift sequence and add prediction as the new close price
            # Note: This assumes the target (close price) is the last feature
            new_row = last_sequence[-1].copy()
            new_row[-1] = prediction  # Update close price
            
            # Shift sequence
            last_sequence = np.roll(last_sequence, -1, axis=0)
            last_sequence[-1] = new_row
        
        results = {
            'future_predictions': np.array(future_predictions),
            'steps_ahead': steps,
            'prediction_method': 'recursive'
        }
        
        logger.info(f"Generated {steps} future predictions")
        
        return results
    
    def inverse_transform_predictions(self, predictions: np.ndarray, 
                                    target_column_name: str = 'close') -> np.ndarray:
        """
        Inverse transform predictions to original scale.
        
        Args:
            predictions: Scaled predictions
            target_column_name: Name of target column
            
        Returns:
            Original scale predictions
        """
        if not self.normalize_features or self.scaler is None:
            return predictions
        
        try:
            # Create dummy array with same shape as scaler expects
            n_features = self.scaler.n_features_in_
            dummy_array = np.zeros((len(predictions), n_features))
            
            # Find target column index
            if hasattr(self.scaler, 'feature_names_in_'):
                target_idx = list(self.scaler.feature_names_in_).index(target_column_name)
            else:
                # Assume target is last column
                target_idx = -1
            
            dummy_array[:, target_idx] = predictions.flatten()
            
            # Inverse transform
            inverse_transformed = self.scaler.inverse_transform(dummy_array)
            
            return inverse_transformed[:, target_idx]
            
        except Exception as e:
            logger.warning(f"Could not inverse transform predictions: {str(e)}")
            return predictions
    
    def save_predictions(self, predictions_dict: Dict[str, Any], 
                        output_path: str, include_metadata: bool = True):
        """
        Save predictions to file.
        
        Args:
            predictions_dict: Dictionary with predictions and metadata
            output_path: Output file path
            include_metadata: Whether to include metadata
        """
        # Create DataFrame
        df_pred = pd.DataFrame()
        
        # Add predictions
        df_pred['predicted'] = predictions_dict['predictions']
        
        # Add dates if available
        if 'dates' in predictions_dict:
            df_pred['date'] = predictions_dict['dates']
        
        # Add future predictions if available
        if 'future_predictions' in predictions_dict:
            future_df = pd.DataFrame()
            future_df['predicted'] = predictions_dict['future_predictions']
            future_df['type'] = 'future'
            df_pred['type'] = 'historical'
            df_pred = pd.concat([df_pred, future_df], ignore_index=True)
        
        # Save to CSV
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df_pred.to_csv(output_path, index=False)
        
        # Save metadata if requested
        if include_metadata:
            metadata_path = output_path.replace('.csv', '_metadata.json')
            metadata = {k: v for k, v in predictions_dict.items() 
                       if k not in ['predictions', 'dates', 'future_predictions']}
            
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2, default=str)
        
        logger.info(f"Predictions saved to {output_path}")


def main():
    """
    Main function for standalone execution.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Stock Price Prediction')
    parser.add_argument('--model-path', type=str, required=True, help='Trained model path')
    parser.add_argument('--input-path', type=str, required=True, help='Input data path')
    parser.add_argument('--output-path', type=str, required=True, help='Output predictions path')
    parser.add_argument('--config-path', type=str, help='Configuration file path')
    parser.add_argument('--scaler-path', type=str, help='Fitted scaler path')
    parser.add_argument('--future-steps', type=int, default=0, help='Number of future steps to predict')
    parser.add_argument('--inverse-transform', action='store_true', help='Inverse transform predictions')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = StockPredictor(
        model_path=args.model_path,
        config_path=args.config_path,
        scaler_path=args.scaler_path
    )
    
    # Load input data
    df = pd.read_csv(args.input_path)
    logger.info(f"Loaded input data: {df.shape}")
    
    # Make predictions
    results = predictor.predict(df)
    
    # Make future predictions if requested
    if args.future_steps > 0:
        future_results = predictor.predict_next(df, steps=args.future_steps)
        results.update(future_results)
    
    # Inverse transform if requested
    if args.inverse_transform:
        results['predictions'] = predictor.inverse_transform_predictions(results['predictions'])
        if 'future_predictions' in results:
            results['future_predictions'] = predictor.inverse_transform_predictions(results['future_predictions'])
    
    # Save predictions
    predictor.save_predictions(results, args.output_path)
    
    logger.info("Prediction completed successfully")


if __name__ == "__main__":
    main()
