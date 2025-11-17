"""
Feature engineering module for stock price forecasting pipeline.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any
import json
import ta
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TechnicalIndicatorEngineer:
    """
    Feature engineering class for creating technical indicators.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the feature engineer with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path:
            with open(config_path, 'r') as file:
                self.config = json.load(file)
        else:
            self.config = {}
        
        # Technical indicators configuration
        self.tech_config = self.config.get('feature_engineering', {}).get('technical_indicators', {})
        
        # Moving averages
        self.sma_periods = self.tech_config.get('sma_periods', [5, 10, 20, 50])
        self.ema_periods = self.tech_config.get('ema_periods', [12, 26])
        
        # RSI
        self.rsi_period = self.tech_config.get('rsi_period', 14)
        
        # MACD
        self.macd_fast = self.tech_config.get('macd_fast', 12)
        self.macd_slow = self.tech_config.get('macd_slow', 26)
        self.macd_signal = self.tech_config.get('macd_signal', 9)
        
        # Bollinger Bands
        self.bollinger_period = self.tech_config.get('bollinger_period', 20)
        self.bollinger_std = self.tech_config.get('bollinger_std', 2)
    
    def add_moving_averages(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Simple Moving Average (SMA) and Exponential Moving Average (EMA) indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with moving average features
        """
        df_features = df.copy()
        
        # Simple Moving Averages
        for period in self.sma_periods:
            df_features[f'sma_{period}'] = df_features['close'].rolling(window=period).mean()
            logger.info(f"Added SMA_{period}")
        
        # Exponential Moving Averages
        for period in self.ema_periods:
            df_features[f'ema_{period}'] = df_features['close'].ewm(span=period).mean()
            logger.info(f"Added EMA_{period}")
        
        return df_features
    
    def add_rsi(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Relative Strength Index (RSI) indicator.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with RSI feature
        """
        df_features = df.copy()
        
        # Calculate RSI using ta library
        df_features['rsi'] = ta.momentum.RSIIndicator(
            close=df_features['close'], 
            window=self.rsi_period
        ).rsi()
        
        logger.info(f"Added RSI_{self.rsi_period}")
        return df_features
    
    def add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add MACD (Moving Average Convergence Divergence) indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with MACD features
        """
        df_features = df.copy()
        
        # Calculate MACD using ta library
        macd_indicator = ta.trend.MACD(
            close=df_features['close'],
            window_fast=self.macd_fast,
            window_slow=self.macd_slow,
            window_sign=self.macd_signal
        )
        
        df_features['macd'] = macd_indicator.macd()
        df_features['macd_signal'] = macd_indicator.macd_signal()
        df_features['macd_histogram'] = macd_indicator.macd_diff()
        
        logger.info(f"Added MACD ({self.macd_fast}, {self.macd_slow}, {self.macd_signal})")
        return df_features
    
    def add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add Bollinger Bands indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with Bollinger Bands features
        """
        df_features = df.copy()
        
        # Calculate Bollinger Bands using ta library
        bb_indicator = ta.volatility.BollingerBands(
            close=df_features['close'],
            window=self.bollinger_period,
            window_dev=self.bollinger_std
        )
        
        df_features['bb_upper'] = bb_indicator.bollinger_hband()
        df_features['bb_middle'] = bb_indicator.bollinger_mavg()
        df_features['bb_lower'] = bb_indicator.bollinger_lband()
        df_features['bb_width'] = bb_indicator.bollinger_wband()
        df_features['bb_percent'] = bb_indicator.bollinger_pband()
        
        logger.info(f"Added Bollinger Bands ({self.bollinger_period}, {self.bollinger_std})")
        return df_features
    
    def add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add volume-based indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with volume features
        """
        df_features = df.copy()
        
        # Volume Moving Average
        df_features['volume_sma_20'] = df_features['volume'].rolling(window=20).mean()
        
        # Volume Rate of Change
        df_features['volume_roc'] = df_features['volume'].pct_change(periods=1)
        
        # On-Balance Volume (OBV)
        df_features['obv'] = ta.volume.OnBalanceVolumeIndicator(
            close=df_features['close'],
            volume=df_features['volume']
        ).on_balance_volume()
        
        logger.info("Added volume indicators")
        return df_features
    
    def add_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add price-based features.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with price features
        """
        df_features = df.copy()
        
        # Price changes
        df_features['price_change'] = df_features['close'].pct_change()
        df_features['high_low_pct'] = (df_features['high'] - df_features['low']) / df_features['close']
        df_features['open_close_pct'] = (df_features['close'] - df_features['open']) / df_features['open']
        
        # Price position within the day's range
        df_features['close_position'] = (df_features['close'] - df_features['low']) / (df_features['high'] - df_features['low'])
        
        # Average True Range (ATR)
        df_features['atr'] = ta.volatility.AverageTrueRange(
            high=df_features['high'],
            low=df_features['low'],
            close=df_features['close'],
            window=14
        ).average_true_range()
        
        logger.info("Added price-based features")
        return df_features
    
    def add_momentum_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add momentum indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with momentum features
        """
        df_features = df.copy()
        
        # Stochastic Oscillator
        stoch_indicator = ta.momentum.StochasticOscillator(
            high=df_features['high'],
            low=df_features['low'],
            close=df_features['close'],
            window=14,
            smooth_window=3
        )
        df_features['stoch_k'] = stoch_indicator.stoch()
        df_features['stoch_d'] = stoch_indicator.stoch_signal()
        
        # Williams %R
        df_features['williams_r'] = ta.momentum.WilliamsRIndicator(
            high=df_features['high'],
            low=df_features['low'],
            close=df_features['close'],
            lbp=14
        ).williams_r()
        
        # Rate of Change (ROC)
        df_features['roc'] = ta.momentum.ROCIndicator(
            close=df_features['close'],
            window=12
        ).roc()
        
        logger.info("Added momentum indicators")
        return df_features
    
    def add_trend_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add trend indicators.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with trend features
        """
        df_features = df.copy()
        
        # Average Directional Index (ADX)
        adx_indicator = ta.trend.ADXIndicator(
            high=df_features['high'],
            low=df_features['low'],
            close=df_features['close'],
            window=14
        )
        df_features['adx'] = adx_indicator.adx()
        df_features['adx_pos'] = adx_indicator.adx_pos()
        df_features['adx_neg'] = adx_indicator.adx_neg()
        
        # Commodity Channel Index (CCI)
        df_features['cci'] = ta.trend.CCIIndicator(
            high=df_features['high'],
            low=df_features['low'],
            close=df_features['close'],
            window=20
        ).cci()
        
        logger.info("Added trend indicators")
        return df_features
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Main feature engineering pipeline.
        
        Args:
            df: Input DataFrame with OHLCV data
            
        Returns:
            DataFrame with engineered features
        """
        logger.info("Starting feature engineering pipeline")
        
        # Ensure required columns exist
        required_columns = ['open', 'high', 'low', 'close', 'volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        df_features = df.copy()
        
        # Add all technical indicators
        df_features = self.add_moving_averages(df_features)
        df_features = self.add_rsi(df_features)
        df_features = self.add_macd(df_features)
        df_features = self.add_bollinger_bands(df_features)
        df_features = self.add_volume_indicators(df_features)
        df_features = self.add_price_features(df_features)
        df_features = self.add_momentum_indicators(df_features)
        df_features = self.add_trend_indicators(df_features)
        
        # Drop rows with NaN values (from indicator calculations)
        initial_rows = len(df_features)
        df_features = df_features.dropna()
        final_rows = len(df_features)
        
        logger.info(f"Feature engineering completed. Rows: {initial_rows} -> {final_rows}")
        logger.info(f"Total features: {len(df_features.columns)}")
        
        return df_features
    
    def get_feature_importance_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze feature importance and correlations.
        
        Args:
            df: DataFrame with engineered features
            
        Returns:
            Dictionary with feature analysis
        """
        # Calculate correlations with target (close price)
        correlations = df.corr()['close'].abs().sort_values(ascending=False)
        
        # Get feature statistics
        feature_stats = df.describe()
        
        # Identify highly correlated features (potential multicollinearity)
        corr_matrix = df.corr().abs()
        high_corr_pairs = []
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.9:  # High correlation threshold
                    high_corr_pairs.append({
                        'feature1': corr_matrix.columns[i],
                        'feature2': corr_matrix.columns[j],
                        'correlation': corr_matrix.iloc[i, j]
                    })
        
        analysis = {
            'target_correlations': correlations.to_dict(),
            'feature_statistics': feature_stats.to_dict(),
            'high_correlation_pairs': high_corr_pairs,
            'total_features': len(df.columns),
            'feature_names': list(df.columns)
        }
        
        return analysis


def main():
    """
    Main function for standalone execution.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Feature Engineering')
    parser.add_argument('--input-path', type=str, required=True, help='Input data path')
    parser.add_argument('--output-path', type=str, required=True, help='Output data path')
    parser.add_argument('--config-path', type=str, help='Configuration file path')
    parser.add_argument('--analysis-output', type=str, help='Feature analysis output path')
    
    args = parser.parse_args()
    
    # Initialize feature engineer
    engineer = TechnicalIndicatorEngineer(args.config_path)
    
    # Load data
    df = pd.read_csv(args.input_path)
    
    # Engineer features
    df_features = engineer.engineer_features(df)
    
    # Save engineered features
    import os
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    df_features.to_csv(args.output_path, index=False)
    logger.info(f"Engineered features saved to {args.output_path}")
    
    # Save feature analysis if requested
    if args.analysis_output:
        analysis = engineer.get_feature_importance_analysis(df_features)
        
        import json
        os.makedirs(os.path.dirname(args.analysis_output), exist_ok=True)
        with open(args.analysis_output, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        logger.info(f"Feature analysis saved to {args.analysis_output}")


if __name__ == "__main__":
    main()
