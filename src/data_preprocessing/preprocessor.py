"""
Data preprocessing module for stock price forecasting pipeline.
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, List, Dict, Any
import json
import os
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TimeSeriesPreprocessor:
    """
    Data preprocessing class for stock price forecasting.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the preprocessor with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path:
            with open(config_path, 'r') as file:
                self.config = json.load(file)
        else:
            self.config = {}
        
        # Data configuration
        self.symbol = self.config.get('data', {}).get('symbol', 'AAPL')
        self.period = self.config.get('data', {}).get('period', '5y')
        self.interval = self.config.get('data', {}).get('interval', '1d')
        self.sequence_length = self.config.get('data', {}).get('sequence_length', 60)
        
        # Feature engineering configuration
        self.price_features = self.config.get('feature_engineering', {}).get(
            'price_features', ['open', 'high', 'low', 'close', 'volume']
        )
        self.normalize_features = self.config.get('feature_engineering', {}).get(
            'normalize_features', True
        )
        self.feature_scaling = self.config.get('feature_engineering', {}).get(
            'feature_scaling', 'minmax'
        )
        
        # Initialize scaler
        if self.feature_scaling == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.feature_scaling == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = None
    
    def fetch_stock_data(self, symbol: str = None, period: str = None) -> pd.DataFrame:
        """
        Fetch stock data from Yahoo Finance.
        
        Args:
            symbol: Stock symbol (e.g., 'AAPL')
            period: Time period ('1d', '5d', '1mo', '3mo', '6mo', '1y', '2y', '5y', '10y', 'ytd', 'max')
            
        Returns:
            DataFrame with stock data
        """
        symbol = symbol or self.symbol
        period = period or self.period
        
        try:
            logger.info(f"Fetching stock data for {symbol} with period {period}")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=self.interval)
            
            if df.empty:
                raise ValueError(f"No data found for symbol {symbol}")
            
            # Convert column names to lowercase
            df.columns = df.columns.str.lower()
            
            # Reset index to make Date a column
            df.reset_index(inplace=True)
            df['date'] = pd.to_datetime(df['date'])
            
            logger.info(f"Successfully fetched {len(df)} records for {symbol}")
            logger.info(f"Date range: {df['date'].min()} to {df['date'].max()}")
            
            return df
            
        except Exception as e:
            logger.error(f"Error fetching stock data: {str(e)}")
            raise
    
    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            DataFrame with loaded data
        """
        try:
            logger.info(f"Loading data from {file_path}")
            df = pd.read_csv(file_path)
            
            # Ensure date column exists and is properly formatted
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            elif 'Date' in df.columns:
                df['Date'] = pd.to_datetime(df['Date'])
                df.rename(columns={'Date': 'date'}, inplace=True)
            
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise
    
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the data by handling missing values and outliers.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        df_clean = df.copy()
        
        # Sort by date
        if 'date' in df_clean.columns:
            df_clean = df_clean.sort_values('date').reset_index(drop=True)
        
        # Handle missing values
        initial_shape = df_clean.shape
        
        # Forward fill missing values (common for time series)
        numeric_columns = df_clean.select_dtypes(include=[np.number]).columns
        df_clean[numeric_columns] = df_clean[numeric_columns].fillna(method='ffill')
        
        # Drop any remaining NaN values
        df_clean = df_clean.dropna()
        
        final_shape = df_clean.shape
        
        if initial_shape != final_shape:
            logger.info(f"Cleaned data: {initial_shape[0] - final_shape[0]} rows removed")
        
        return df_clean
    
    def create_sequences(self, data: np.ndarray, target_col_idx: int = -1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for LSTM training.
        
        Args:
            data: Input data array
            target_col_idx: Index of target column (default: -1 for last column)
            
        Returns:
            Tuple of (sequences, targets)
        """
        sequences = []
        targets = []
        
        for i in range(self.sequence_length, len(data)):
            # Get sequence of features
            seq = data[i-self.sequence_length:i]
            sequences.append(seq)
            
            # Get target (next value of target column)
            target = data[i, target_col_idx]
            targets.append(target)
        
        return np.array(sequences), np.array(targets)
    
    def normalize_data(self, df: pd.DataFrame, fit_scaler: bool = True) -> pd.DataFrame:
        """
        Normalize the data using the configured scaler.
        
        Args:
            df: Input DataFrame
            fit_scaler: Whether to fit the scaler (True for training data)
            
        Returns:
            Normalized DataFrame
        """
        if not self.normalize_features or self.scaler is None:
            return df
        
        df_normalized = df.copy()
        
        # Get numeric columns to normalize
        numeric_columns = df_normalized.select_dtypes(include=[np.number]).columns
        numeric_columns = [col for col in numeric_columns if col in self.price_features or 'sma' in col or 'ema' in col or 'rsi' in col or 'macd' in col or 'bb' in col]
        
        if fit_scaler:
            logger.info("Fitting scaler on training data")
            df_normalized[numeric_columns] = self.scaler.fit_transform(df_normalized[numeric_columns])
        else:
            logger.info("Transforming data using fitted scaler")
            df_normalized[numeric_columns] = self.scaler.transform(df_normalized[numeric_columns])
        
        return df_normalized
    
    def prepare_sequences(self, df: pd.DataFrame, target_column: str = 'close', fit_scaler: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for LSTM training.
        
        Args:
            df: Input DataFrame with features
            target_column: Name of target column
            fit_scaler: Whether to fit the scaler
            
        Returns:
            Tuple of (X_sequences, y_targets)
        """
        # Normalize data
        df_normalized = self.normalize_data(df, fit_scaler=fit_scaler)
        
        # Select feature columns
        feature_columns = [col for col in df_normalized.columns if col != 'date']
        
        # Ensure target column is last
        if target_column in feature_columns:
            feature_columns.remove(target_column)
            feature_columns.append(target_column)
        
        # Convert to numpy array
        data_array = df_normalized[feature_columns].values
        
        # Find target column index
        target_col_idx = feature_columns.index(target_column)
        
        # Create sequences
        X, y = self.create_sequences(data_array, target_col_idx)
        
        logger.info(f"Created {len(X)} sequences with shape {X.shape}")
        logger.info(f"Target shape: {y.shape}")
        
        return X, y
    
    def preprocess(self, df: pd.DataFrame = None, symbol: str = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Main preprocessing pipeline.
        
        Args:
            df: Input DataFrame (if None, will fetch from Yahoo Finance)
            symbol: Stock symbol to fetch (if df is None)
            
        Returns:
            Tuple of (X_sequences, y_targets)
        """
        logger.info("Starting time series preprocessing pipeline")
        
        # Get data
        if df is None:
            df = self.fetch_stock_data(symbol)
        
        # Clean data
        df_processed = self.clean_data(df)
        
        # Prepare sequences
        X, y = self.prepare_sequences(df_processed)
        
        logger.info("Time series preprocessing completed")
        return X, y
    
    def save_scaler(self, file_path: str):
        """
        Save the fitted scaler to a file.
        
        Args:
            file_path: Path to save the scaler
        """
        if self.scaler is None:
            logger.warning("No scaler to save")
            return
        
        import pickle
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        logger.info(f"Scaler saved to {file_path}")
    
    def load_scaler(self, file_path: str):
        """
        Load a fitted scaler from a file.
        
        Args:
            file_path: Path to load the scaler from
        """
        import pickle
        
        with open(file_path, 'rb') as f:
            self.scaler = pickle.load(f)
        
        logger.info(f"Scaler loaded from {file_path}")

def main():
    """
    Main function for standalone execution.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Time Series Data Preprocessing')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Stock symbol')
    parser.add_argument('--output-path', type=str, required=True, help='Output data path')
    parser.add_argument('--config-path', type=str, help='Configuration file path')
    parser.add_argument('--input-path', type=str, help='Input CSV file path (optional)')
    
    args = parser.parse_args()
    
    # Initialize preprocessor
    preprocessor = TimeSeriesPreprocessor(args.config_path)
    
    # Load or fetch data
    if args.input_path:
        df = preprocessor.load_data(args.input_path)
        X, y = preprocessor.preprocess(df)
    else:
        X, y = preprocessor.preprocess(symbol=args.symbol)
    
    # Save processed data
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    # Save as numpy arrays
    np.savez(args.output_path, X=X, y=y)
    logger.info(f"Processed sequences saved to {args.output_path}")


if __name__ == "__main__":
    main()
