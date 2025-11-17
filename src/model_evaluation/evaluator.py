"""
Model evaluation module for stock price forecasting pipeline.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Tuple
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TimeSeriesEvaluator:
    """
    Model evaluation class for time series forecasting.
    """
    
    def __init__(self, config_path: str = None):
        """
        Initialize the evaluator with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        if config_path:
            with open(config_path, 'r') as file:
                self.config = json.load(file)
        else:
            self.config = {}
        
        # Evaluation configuration
        eval_config = self.config.get('evaluation', {})
        self.metrics = eval_config.get('metrics', ['mae', 'rmse', 'mape', 'directional_accuracy'])
        
    def calculate_mae(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAE value
        """
        return mean_absolute_error(y_true, y_pred)
    
    def calculate_rmse(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Root Mean Squared Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            RMSE value
        """
        return np.sqrt(mean_squared_error(y_true, y_pred))
    
    def calculate_mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            MAPE value (as percentage)
        """
        # Avoid division by zero
        mask = y_true != 0
        if not np.any(mask):
            return np.inf
        
        return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    
    def calculate_smape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Symmetric Mean Absolute Percentage Error.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            SMAPE value (as percentage)
        """
        denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
        mask = denominator != 0
        if not np.any(mask):
            return np.inf
        
        return np.mean(np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100
    
    def calculate_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate directional accuracy (percentage of correct direction predictions).
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Directional accuracy (as percentage)
        """
        if len(y_true) < 2:
            return 0.0
        
        # Calculate direction changes
        true_direction = np.diff(y_true) > 0
        pred_direction = np.diff(y_pred) > 0
        
        # Calculate accuracy
        correct_directions = np.sum(true_direction == pred_direction)
        total_directions = len(true_direction)
        
        return (correct_directions / total_directions) * 100
    
    def calculate_r2(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate R-squared (coefficient of determination).
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            R-squared value
        """
        return r2_score(y_true, y_pred)
    
    def calculate_theil_u(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Calculate Theil's U statistic.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            
        Returns:
            Theil's U statistic
        """
        if len(y_true) < 2:
            return np.inf
        
        # Calculate relative changes
        true_changes = np.diff(y_true) / y_true[:-1]
        pred_changes = np.diff(y_pred) / y_true[:-1]  # Use true values as base
        
        # Calculate Theil's U
        numerator = np.sqrt(np.mean((true_changes - pred_changes) ** 2))
        denominator = np.sqrt(np.mean(true_changes ** 2)) + np.sqrt(np.mean(pred_changes ** 2))
        
        if denominator == 0:
            return np.inf
        
        return numerator / denominator
    
    def calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """
        Calculate maximum drawdown from returns.
        
        Args:
            returns: Array of returns
            
        Returns:
            Maximum drawdown (as percentage)
        """
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        
        return np.min(drawdown) * 100
    
    def calculate_sharpe_ratio(self, returns: np.ndarray, risk_free_rate: float = 0.02) -> float:
        """
        Calculate Sharpe ratio.
        
        Args:
            returns: Array of returns
            risk_free_rate: Risk-free rate (annual)
            
        Returns:
            Sharpe ratio
        """
        if len(returns) == 0:
            return 0.0
        
        # Convert annual risk-free rate to daily
        daily_rf = (1 + risk_free_rate) ** (1/252) - 1
        
        excess_returns = returns - daily_rf
        
        if np.std(excess_returns) == 0:
            return 0.0
        
        return np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      prices_true: np.ndarray = None) -> Dict[str, float]:
        """
        Evaluate model performance using multiple metrics.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            prices_true: True prices for financial metrics (optional)
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info("Evaluating model performance")
        
        metrics = {}
        
        # Basic regression metrics
        if 'mae' in self.metrics:
            metrics['mae'] = self.calculate_mae(y_true, y_pred)
        
        if 'rmse' in self.metrics:
            metrics['rmse'] = self.calculate_rmse(y_true, y_pred)
        
        if 'mape' in self.metrics:
            metrics['mape'] = self.calculate_mape(y_true, y_pred)
        
        if 'smape' in self.metrics:
            metrics['smape'] = self.calculate_smape(y_true, y_pred)
        
        if 'r2' in self.metrics:
            metrics['r2'] = self.calculate_r2(y_true, y_pred)
        
        # Time series specific metrics
        if 'directional_accuracy' in self.metrics:
            metrics['directional_accuracy'] = self.calculate_directional_accuracy(y_true, y_pred)
        
        if 'theil_u' in self.metrics:
            metrics['theil_u'] = self.calculate_theil_u(y_true, y_pred)
        
        # Financial metrics (if prices are provided)
        if prices_true is not None:
            returns_true = np.diff(prices_true) / prices_true[:-1]
            returns_pred = np.diff(y_pred) / prices_true[:-1]  # Use true prices as base
            
            if 'max_drawdown' in self.metrics:
                metrics['max_drawdown'] = self.calculate_max_drawdown(returns_pred)
            
            if 'sharpe_ratio' in self.metrics:
                metrics['sharpe_ratio'] = self.calculate_sharpe_ratio(returns_pred)
        
        # Additional statistics
        metrics['mean_error'] = np.mean(y_pred - y_true)
        metrics['std_error'] = np.std(y_pred - y_true)
        metrics['min_error'] = np.min(y_pred - y_true)
        metrics['max_error'] = np.max(y_pred - y_true)
        
        # Log key metrics
        mae_val = metrics.get('mae', 'N/A')
        rmse_val = metrics.get('rmse', 'N/A')
        mape_val = metrics.get('mape', 'N/A')
        dir_acc_val = metrics.get('directional_accuracy', 'N/A')
        r2_val = metrics.get('r2', 'N/A')
        
        logger.info(f"MAE: {mae_val:.4f}" if mae_val != 'N/A' else "MAE: N/A")
        logger.info(f"RMSE: {rmse_val:.4f}" if rmse_val != 'N/A' else "RMSE: N/A")
        logger.info(f"MAPE: {mape_val:.2f}%" if mape_val != 'N/A' else "MAPE: N/A")
        logger.info(f"Directional Accuracy: {dir_acc_val:.2f}%" if dir_acc_val != 'N/A' else "Directional Accuracy: N/A")
        logger.info(f"R²: {r2_val:.4f}" if r2_val != 'N/A' else "R²: N/A")
        
        return metrics
    
    def plot_predictions(self, y_true: np.ndarray, y_pred: np.ndarray, 
                        dates: np.ndarray = None, save_path: str = None, 
                        title: str = "Model Predictions vs Actual"):
        """
        Plot predictions vs actual values.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dates: Date array (optional)
            save_path: Path to save the plot
            title: Plot title
        """
        plt.figure(figsize=(15, 8))
        
        # Create x-axis
        if dates is not None:
            x = dates
            plt.xlabel('Date')
        else:
            x = np.arange(len(y_true))
            plt.xlabel('Time Step')
        
        # Plot predictions vs actual
        plt.subplot(2, 1, 1)
        plt.plot(x, y_true, label='Actual', alpha=0.8, linewidth=1)
        plt.plot(x, y_pred, label='Predicted', alpha=0.8, linewidth=1)
        plt.title(title)
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot residuals
        plt.subplot(2, 1, 2)
        residuals = y_pred - y_true
        plt.plot(x, residuals, alpha=0.7, color='red', linewidth=1)
        plt.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        plt.title('Prediction Residuals')
        plt.ylabel('Residual')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Predictions plot saved to {save_path}")
        else:
            plt.show()
    
    def plot_error_distribution(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               save_path: str = None):
        """
        Plot error distribution analysis.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            save_path: Path to save the plot
        """
        errors = y_pred - y_true
        percentage_errors = (errors / y_true) * 100
        
        plt.figure(figsize=(15, 10))
        
        # Error histogram
        plt.subplot(2, 3, 1)
        plt.hist(errors, bins=50, alpha=0.7, edgecolor='black')
        plt.title('Error Distribution')
        plt.xlabel('Error')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Percentage error histogram
        plt.subplot(2, 3, 2)
        plt.hist(percentage_errors, bins=50, alpha=0.7, edgecolor='black', color='orange')
        plt.title('Percentage Error Distribution')
        plt.xlabel('Percentage Error (%)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # Q-Q plot
        plt.subplot(2, 3, 3)
        from scipy import stats
        stats.probplot(errors, dist="norm", plot=plt)
        plt.title('Q-Q Plot (Normality Check)')
        plt.grid(True, alpha=0.3)
        
        # Scatter plot: Predicted vs Actual
        plt.subplot(2, 3, 4)
        plt.scatter(y_true, y_pred, alpha=0.5)
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title('Predicted vs Actual')
        plt.grid(True, alpha=0.3)
        
        # Error vs Predicted
        plt.subplot(2, 3, 5)
        plt.scatter(y_pred, errors, alpha=0.5, color='green')
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.8)
        plt.xlabel('Predicted')
        plt.ylabel('Error')
        plt.title('Error vs Predicted')
        plt.grid(True, alpha=0.3)
        
        # Box plot of errors
        plt.subplot(2, 3, 6)
        plt.boxplot([errors, percentage_errors], labels=['Absolute Error', 'Percentage Error'])
        plt.title('Error Box Plots')
        plt.ylabel('Error')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Error distribution plot saved to {save_path}")
        else:
            plt.show()
    
    def plot_directional_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                 window_size: int = 30, save_path: str = None):
        """
        Plot rolling directional accuracy.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            window_size: Rolling window size
            save_path: Path to save the plot
        """
        if len(y_true) < window_size + 1:
            logger.warning("Not enough data points for directional accuracy analysis")
            return
        
        # Calculate rolling directional accuracy
        rolling_accuracy = []
        
        for i in range(window_size, len(y_true)):
            window_true = y_true[i-window_size:i+1]
            window_pred = y_pred[i-window_size:i+1]
            accuracy = self.calculate_directional_accuracy(window_true, window_pred)
            rolling_accuracy.append(accuracy)
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(2, 1, 1)
        plt.plot(y_true, label='Actual', alpha=0.8)
        plt.plot(y_pred, label='Predicted', alpha=0.8)
        plt.title('Price Predictions')
        plt.ylabel('Price')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(2, 1, 2)
        x_axis = np.arange(window_size, len(y_true))
        plt.plot(x_axis, rolling_accuracy, color='green', linewidth=2)
        plt.axhline(y=50, color='red', linestyle='--', alpha=0.8, label='Random (50%)')
        plt.title(f'Rolling Directional Accuracy (Window: {window_size})')
        plt.xlabel('Time Step')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Directional accuracy plot saved to {save_path}")
        else:
            plt.show()
    
    def generate_evaluation_report(self, y_true: np.ndarray, y_pred: np.ndarray, 
                                  dates: np.ndarray = None, 
                                  prices_true: np.ndarray = None,
                                  output_dir: str = "evaluation_results") -> Dict[str, Any]:
        """
        Generate comprehensive evaluation report.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            dates: Date array (optional)
            prices_true: True prices for financial metrics (optional)
            output_dir: Output directory for plots and reports
            
        Returns:
            Evaluation results dictionary
        """
        logger.info("Generating comprehensive evaluation report")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Calculate metrics
        metrics = self.evaluate_model(y_true, y_pred, prices_true)
        
        # Generate plots
        self.plot_predictions(
            y_true, y_pred, dates, 
            save_path=os.path.join(output_dir, "predictions.png")
        )
        
        self.plot_error_distribution(
            y_true, y_pred, 
            save_path=os.path.join(output_dir, "error_distribution.png")
        )
        
        self.plot_directional_accuracy(
            y_true, y_pred, 
            save_path=os.path.join(output_dir, "directional_accuracy.png")
        )
        
        # Save metrics to JSON
        metrics_path = os.path.join(output_dir, "evaluation_metrics.json")
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
        
        logger.info(f"Evaluation report saved to {output_dir}")
        
        return {
            'metrics': metrics,
            'output_directory': output_dir
        }


def main():
    """
    Main function for standalone execution.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Model Evaluation')
    parser.add_argument('--predictions-path', type=str, required=True, help='Predictions CSV path')
    parser.add_argument('--output-dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--config-path', type=str, help='Configuration file path')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = TimeSeriesEvaluator(args.config_path)
    
    # Load predictions
    df = pd.read_csv(args.predictions_path)
    
    # Assume columns: 'actual', 'predicted', and optionally 'date'
    y_true = df['actual'].values
    y_pred = df['predicted'].values
    dates = df['date'].values if 'date' in df.columns else None
    
    # Generate evaluation report
    results = evaluator.generate_evaluation_report(
        y_true, y_pred, dates, output_dir=args.output_dir
    )
    
    logger.info("Model evaluation completed successfully")


if __name__ == "__main__":
    main()
