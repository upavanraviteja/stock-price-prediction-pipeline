#!/usr/bin/env python3
"""
Local MLOps Pipeline for Stock Price Forecasting with SageMaker-like structure.
This pipeline mimics SageMaker's processing steps and can be easily converted to SageMaker.
"""

import os
import json
import logging
import shutil
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class LocalPipelineStep:
    """Base class for pipeline steps."""
    
    def __init__(self, name: str, config: Dict[str, Any]):
        self.name = name
        self.config = config
        self.step_config = config.get('pipeline', {}).get('steps', {}).get(name, {})
        
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """Execute the pipeline step."""
        raise NotImplementedError
        
    def _create_output_dirs(self, outputs: Dict[str, str]):
        """Create output directories."""
        for output_path in outputs.values():
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

class DataPreprocessingStep(LocalPipelineStep):
    """Data preprocessing step - mimics SageMaker ProcessingStep."""
    
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Execute data preprocessing.
        
        Args:
            inputs: {'raw_data': 'path/to/raw_data.csv'}
            outputs: {'processed_data': 'path/to/processed_data.csv'}
        """
        logger.info(f"Starting {self.name}")
        self._create_output_dirs(outputs)
        
        # Import here to avoid circular imports
        from src.data_preprocessing.preprocessor import TimeSeriesPreprocessor
        
        # Initialize preprocessor
        preprocessor = TimeSeriesPreprocessor(config_path='config.json')
        
        # Load raw data
        raw_data_path = inputs['raw_data']
        logger.info(f"Loading raw data from {raw_data_path}")
        
        if not os.path.exists(raw_data_path):
            raise FileNotFoundError(f"Raw data file not found: {raw_data_path}")
        
        # Read the data
        df = pd.read_csv(raw_data_path)
        logger.info(f"Loaded {len(df)} records from raw data")
        
        # Basic preprocessing (cleaning, validation)
        df = df.dropna()  # Remove any NaN values
        df = df.sort_values('Date')  # Ensure chronological order
        
        # Validate required columns
        required_cols = ['Date', 'Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")
        
        # Drop non-numeric columns that shouldn't be used for modeling
        columns_to_drop = ['Symbol', 'symbol']  # Drop symbol column if it exists
        for col in columns_to_drop:
            if col in df.columns:
                df = df.drop(columns=[col])
                logger.info(f"Dropped non-numeric column: {col}")
        
        # Normalize column names to lowercase for feature engineering
        df.columns = df.columns.str.lower()
        
        # Save processed data
        processed_data_path = outputs['processed_data']
        df.to_csv(processed_data_path, index=False)
        logger.info(f"Saved processed data to {processed_data_path}")
        
        # Return metadata
        return {
            'input_records': len(pd.read_csv(raw_data_path)),
            'output_records': len(df),
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'price_range': f"${df['close'].min():.2f} - ${df['close'].max():.2f}"
        }

class FeatureEngineeringStep(LocalPipelineStep):
    """Feature engineering step - mimics SageMaker ProcessingStep."""
    
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Execute feature engineering.
        
        Args:
            inputs: {'processed_data': 'path/to/processed_data.csv'}
            outputs: {'features': 'path/to/features.csv', 'artifacts': 'path/to/artifacts/'}
        """
        logger.info(f"Starting {self.name}")
        self._create_output_dirs(outputs)
        
        # Import here to avoid circular imports
        from src.feature_engineering.feature_engineer import TechnicalIndicatorEngineer
        
        # Initialize feature engineer
        feature_engineer = TechnicalIndicatorEngineer(config_path='config.json')
        
        # Load processed data
        processed_data_path = inputs['processed_data']
        logger.info(f"Loading processed data from {processed_data_path}")
        df = pd.read_csv(processed_data_path)
        
        # Generate features
        features_df = feature_engineer.engineer_features(df)
        logger.info(f"Generated {features_df.shape[1]} features from {features_df.shape[0]} records")
        
        # Save features
        features_path = outputs['features']
        features_df.to_csv(features_path, index=False)
        logger.info(f"Saved features to {features_path}")
        
        # Save feature artifacts (metadata, column names, etc.)
        artifacts_dir = outputs['artifacts']
        os.makedirs(artifacts_dir, exist_ok=True)
        
        # Save feature metadata
        feature_metadata = {
            'feature_columns': list(features_df.columns),
            'n_features': len(features_df.columns),
            'n_records': len(features_df),
            'creation_timestamp': datetime.now().isoformat()
        }
        
        with open(os.path.join(artifacts_dir, 'feature_metadata.json'), 'w') as f:
            json.dump(feature_metadata, f, indent=2)
        
        return {
            'input_records': len(df),
            'output_records': len(features_df),
            'n_features': len(features_df.columns),
            'artifacts_saved': artifacts_dir
        }

class DataSplittingStep(LocalPipelineStep):
    """Data splitting step - mimics SageMaker ProcessingStep."""
    
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Execute data splitting into train/validation/test sets.
        
        Args:
            inputs: {'features': 'path/to/features.csv'}
            outputs: {'train_data': 'path/to/train/', 'val_data': 'path/to/val/', 'test_data': 'path/to/test/'}
        """
        logger.info(f"Starting {self.name}")
        self._create_output_dirs(outputs)
        
        # Import here to avoid circular imports
        from src.data_preprocessing.preprocessor import TimeSeriesPreprocessor
        
        # Initialize preprocessor
        preprocessor = TimeSeriesPreprocessor(config_path='config.json')
        
        # Load features
        features_path = inputs['features']
        logger.info(f"Loading features from {features_path}")
        df = pd.read_csv(features_path)
        
        # Create sequences for LSTM
        X, y = preprocessor.prepare_sequences(df, target_column='close', fit_scaler=True)
        logger.info(f"Created sequences: X shape {X.shape}, y shape {y.shape}")
        
        # Split data (time series split - no shuffling)
        train_size = int(0.7 * len(X))
        val_size = int(0.15 * len(X))
        
        X_train = X[:train_size]
        y_train = y[:train_size]
        X_val = X[train_size:train_size + val_size]
        y_val = y[train_size:train_size + val_size]
        X_test = X[train_size + val_size:]
        y_test = y[train_size + val_size:]
        
        logger.info(f"Data splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        # Save splits
        train_dir = outputs['train_data']
        val_dir = outputs['val_data']
        test_dir = outputs['test_data']
        
        for dir_path in [train_dir, val_dir, test_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Save as numpy arrays (more efficient for PyTorch)
        np.savez(os.path.join(train_dir, 'train_data.npz'), X=X_train, y=y_train)
        np.savez(os.path.join(val_dir, 'val_data.npz'), X=X_val, y=y_val)
        np.savez(os.path.join(test_dir, 'test_data.npz'), X=X_test, y=y_test)
        
        # Also save scaler for later use
        scaler_path = os.path.join(train_dir, 'scaler.pkl')
        preprocessor.save_scaler(scaler_path)
        
        logger.info(f"Saved train data to {train_dir}")
        logger.info(f"Saved validation data to {val_dir}")
        logger.info(f"Saved test data to {test_dir}")
        
        return {
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'sequence_length': X.shape[1],
            'n_features': X.shape[2]
        }

class ModelTrainingStep(LocalPipelineStep):
    """Model training step - mimics SageMaker TrainingStep."""
    
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Execute model training.
        
        Args:
            inputs: {'train_data': 'path/to/train/', 'val_data': 'path/to/val/'}
            outputs: {'model': 'path/to/model/', 'metrics': 'path/to/metrics/'}
        """
        logger.info(f"Starting {self.name}")
        self._create_output_dirs(outputs)
        
        # Import here to avoid circular imports
        from src.model_training.trainer import LSTMTrainer
        
        # Initialize trainer
        trainer = LSTMTrainer(config_path='config.json')
        
        # Load training data
        train_dir = inputs['train_data']
        val_dir = inputs['val_data']
        
        train_data = np.load(os.path.join(train_dir, 'train_data.npz'), allow_pickle=True)
        val_data = np.load(os.path.join(val_dir, 'val_data.npz'), allow_pickle=True)
        
        X_train, y_train = train_data['X'], train_data['y']
        X_val, y_val = val_data['X'], val_data['y']
        
        # Ensure data is in correct dtype
        X_train = X_train.astype(np.float32)
        y_train = y_train.astype(np.float32)
        X_val = X_val.astype(np.float32)
        y_val = y_val.astype(np.float32)
        
        logger.info(f"Loaded training data: X_train {X_train.shape}, y_train {y_train.shape}")
        logger.info(f"Loaded validation data: X_val {X_val.shape}, y_val {y_val.shape}")
        
        # Combine training and validation data for the trainer's internal splitting
        X_combined = np.concatenate([X_train, X_val], axis=0)
        y_combined = np.concatenate([y_train, y_val], axis=0)
        
        # Train model (trainer will handle internal train/val split)
        training_stats = trainer.train_model(X_combined, y_combined)
        
        # Save model
        model_dir = outputs['model']
        os.makedirs(model_dir, exist_ok=True)
        
        model_path = os.path.join(model_dir, 'lstm_model.pth')
        trainer.save_model(model_path, training_stats)
        
        # Save training metrics
        metrics_dir = outputs['metrics']
        os.makedirs(metrics_dir, exist_ok=True)
        
        training_metrics = {
            'best_val_loss': float(training_stats['best_val_loss']),
            'final_train_loss': float(training_stats['final_train_loss']),
            'final_val_loss': float(training_stats['final_val_loss']),
            'epochs_trained': int(training_stats['epochs_trained']),
            'training_history': {
                'train_loss': training_stats['train_losses'],
                'val_loss': training_stats['val_losses']
            }
        }
        
        with open(os.path.join(metrics_dir, 'training_metrics.json'), 'w') as f:
            json.dump(training_metrics, f, indent=2)
        
        logger.info(f"Model saved to {model_path}")
        logger.info(f"Training metrics saved to {metrics_dir}")
        logger.info(f"Best validation loss: {training_metrics['best_val_loss']:.6f}")
        
        return training_metrics

class ModelEvaluationStep(LocalPipelineStep):
    """Model evaluation step - mimics SageMaker ProcessingStep."""
    
    def execute(self, inputs: Dict[str, str], outputs: Dict[str, str]) -> Dict[str, Any]:
        """
        Execute model evaluation.
        
        Args:
            inputs: {'model': 'path/to/model/', 'test_data': 'path/to/test/'}
            outputs: {'evaluation': 'path/to/evaluation/'}
        """
        logger.info(f"Starting {self.name}")
        self._create_output_dirs(outputs)
        
        # Import here to avoid circular imports
        from src.model_evaluation.evaluator import TimeSeriesEvaluator
        from src.model_training.trainer import LSTMTrainer
        import torch
        
        # Initialize evaluator
        evaluator = TimeSeriesEvaluator(config_path='config.json')
        
        # Load model
        model_dir = inputs['model']
        model_path = os.path.join(model_dir, 'lstm_model.pth')
        
        # Load the saved model checkpoint
        checkpoint = torch.load(model_path, map_location='cpu')
        
        # Create model with saved configuration
        from src.model_training.trainer import LSTMModel
        model_config = checkpoint['model_config']
        model = LSTMModel(
            input_size=model_config['input_size'],
            hidden_size=model_config['hidden_size'],
            num_layers=model_config['num_layers'],
            dropout=model_config['dropout'],
            bidirectional=model_config['bidirectional']
        )
        
        # Load the model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load test data
        test_dir = inputs['test_data']
        test_data = np.load(os.path.join(test_dir, 'test_data.npz'), allow_pickle=True)
        X_test, y_test = test_data['X'], test_data['y']
        
        # Ensure data is in correct dtype
        X_test = X_test.astype(np.float32)
        y_test = y_test.astype(np.float32)
        
        logger.info(f"Loaded test data: X_test {X_test.shape}, y_test {y_test.shape}")
        
        # Make predictions
        model.eval()
        with torch.no_grad():
            X_test_tensor = torch.FloatTensor(X_test)
            y_pred = model(X_test_tensor).numpy().flatten()
        
        # Evaluate model
        evaluation_metrics = evaluator.evaluate_model(y_test, y_pred)
        
        # Generate evaluation report
        evaluation_dir = outputs['evaluation']
        os.makedirs(evaluation_dir, exist_ok=True)
        
        # Save evaluation metrics
        with open(os.path.join(evaluation_dir, 'evaluation_metrics.json'), 'w') as f:
            json.dump(evaluation_metrics, f, indent=2, default=str)
        
        # Generate plots
        evaluator.plot_predictions(
            y_test, y_pred, 
            save_path=os.path.join(evaluation_dir, 'predictions_plot.png')
        )
        
        evaluator.plot_error_distribution(
            y_test, y_pred,
            save_path=os.path.join(evaluation_dir, 'error_distribution.png')
        )
        
        logger.info(f"Evaluation completed. Results saved to {evaluation_dir}")
        logger.info(f"Test MAE: {evaluation_metrics.get('mae', 'N/A'):.4f}")
        logger.info(f"Test RMSE: {evaluation_metrics.get('rmse', 'N/A'):.4f}")
        
        return evaluation_metrics

class LocalMLOpsPipeline:
    """
    Local MLOps Pipeline that mimics SageMaker Pipeline structure.
    """
    
    def __init__(self, config_path: str = 'config.json', base_dir: str = 'pipeline_runs'):
        """
        Initialize the local pipeline.
        
        Args:
            config_path: Path to configuration file
            base_dir: Base directory for pipeline runs
        """
        self.config_path = config_path
        self.base_dir = base_dir
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        # Create run directory with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.run_id = f"pipeline_run_{timestamp}"
        self.run_dir = os.path.join(base_dir, self.run_id)
        os.makedirs(self.run_dir, exist_ok=True)
        
        logger.info(f"Initialized pipeline run: {self.run_id}")
        logger.info(f"Run directory: {self.run_dir}")
        
        # Initialize steps
        self.steps = {
            'preprocessing': DataPreprocessingStep('preprocessing', self.config),
            'feature_engineering': FeatureEngineeringStep('feature_engineering', self.config),
            'data_splitting': DataSplittingStep('data_splitting', self.config),
            'training': ModelTrainingStep('training', self.config),
            'evaluation': ModelEvaluationStep('evaluation', self.config)
        }
    
    def _get_step_paths(self, step_name: str) -> Dict[str, str]:
        """Get input and output paths for a step."""
        step_dir = os.path.join(self.run_dir, step_name)
        
        if step_name == 'preprocessing':
            return {
                'inputs': {'raw_data': 'data/raw/stock_data.csv'},
                'outputs': {'processed_data': os.path.join(step_dir, 'processed_data.csv')}
            }
        elif step_name == 'feature_engineering':
            return {
                'inputs': {'processed_data': os.path.join(self.run_dir, 'preprocessing', 'processed_data.csv')},
                'outputs': {
                    'features': os.path.join(step_dir, 'features.csv'),
                    'artifacts': os.path.join(step_dir, 'artifacts')
                }
            }
        elif step_name == 'data_splitting':
            return {
                'inputs': {'features': os.path.join(self.run_dir, 'feature_engineering', 'features.csv')},
                'outputs': {
                    'train_data': os.path.join(step_dir, 'train'),
                    'val_data': os.path.join(step_dir, 'val'),
                    'test_data': os.path.join(step_dir, 'test')
                }
            }
        elif step_name == 'training':
            return {
                'inputs': {
                    'train_data': os.path.join(self.run_dir, 'data_splitting', 'train'),
                    'val_data': os.path.join(self.run_dir, 'data_splitting', 'val')
                },
                'outputs': {
                    'model': os.path.join(step_dir, 'model'),
                    'metrics': os.path.join(step_dir, 'metrics')
                }
            }
        elif step_name == 'evaluation':
            return {
                'inputs': {
                    'model': os.path.join(self.run_dir, 'training', 'model'),
                    'test_data': os.path.join(self.run_dir, 'data_splitting', 'test')
                },
                'outputs': {
                    'evaluation': os.path.join(step_dir, 'evaluation')
                }
            }
        else:
            raise ValueError(f"Unknown step: {step_name}")
    
    def execute_step(self, step_name: str) -> Dict[str, Any]:
        """Execute a single pipeline step."""
        logger.info(f"Executing step: {step_name}")
        
        step = self.steps[step_name]
        paths = self._get_step_paths(step_name)
        
        # Execute step
        result = step.execute(paths['inputs'], paths['outputs'])
        
        # Save step metadata
        step_metadata = {
            'step_name': step_name,
            'execution_time': datetime.now().isoformat(),
            'inputs': paths['inputs'],
            'outputs': paths['outputs'],
            'result': result
        }
        
        metadata_path = os.path.join(self.run_dir, step_name, 'step_metadata.json')
        os.makedirs(os.path.dirname(metadata_path), exist_ok=True)
        
        with open(metadata_path, 'w') as f:
            json.dump(step_metadata, f, indent=2, default=str)
        
        logger.info(f"Step {step_name} completed successfully")
        return result
    
    def execute_pipeline(self, steps: Optional[list] = None) -> Dict[str, Any]:
        """
        Execute the complete pipeline or specified steps.
        
        Args:
            steps: List of step names to execute. If None, executes all steps.
        """
        if steps is None:
            steps = ['preprocessing', 'feature_engineering', 'data_splitting', 'training', 'evaluation']
        
        logger.info(f"Starting pipeline execution with steps: {steps}")
        
        pipeline_results = {}
        pipeline_start_time = datetime.now()
        
        try:
            for step_name in steps:
                step_start_time = datetime.now()
                result = self.execute_step(step_name)
                step_end_time = datetime.now()
                
                pipeline_results[step_name] = {
                    'result': result,
                    'execution_time': (step_end_time - step_start_time).total_seconds(),
                    'status': 'success'
                }
            
            pipeline_end_time = datetime.now()
            
            # Save pipeline summary
            pipeline_summary = {
                'run_id': self.run_id,
                'start_time': pipeline_start_time.isoformat(),
                'end_time': pipeline_end_time.isoformat(),
                'total_execution_time': (pipeline_end_time - pipeline_start_time).total_seconds(),
                'steps_executed': steps,
                'status': 'success',
                'results': pipeline_results
            }
            
            summary_path = os.path.join(self.run_dir, 'pipeline_summary.json')
            with open(summary_path, 'w') as f:
                json.dump(pipeline_summary, f, indent=2, default=str)
            
            logger.info(f"Pipeline execution completed successfully")
            logger.info(f"Total execution time: {pipeline_summary['total_execution_time']:.2f} seconds")
            logger.info(f"Results saved to: {self.run_dir}")
            
            return pipeline_summary
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            
            # Save error information
            error_summary = {
                'run_id': self.run_id,
                'start_time': pipeline_start_time.isoformat(),
                'error_time': datetime.now().isoformat(),
                'status': 'failed',
                'error': str(e),
                'completed_steps': list(pipeline_results.keys())
            }
            
            error_path = os.path.join(self.run_dir, 'pipeline_error.json')
            with open(error_path, 'w') as f:
                json.dump(error_summary, f, indent=2, default=str)
            
            raise

def main():
    """Main function to run the local pipeline."""
    parser = argparse.ArgumentParser(description='Local MLOps Pipeline for Stock Price Forecasting')
    parser.add_argument('--config', type=str, default='config.json', help='Configuration file path')
    parser.add_argument('--base-dir', type=str, default='pipeline_runs', help='Base directory for pipeline runs')
    parser.add_argument('--steps', nargs='+', help='Specific steps to run', 
                       choices=['preprocessing', 'feature_engineering', 'data_splitting', 'training', 'evaluation'])
    parser.add_argument('--create-sample-data', action='store_true', help='Create sample data before running pipeline')
    
    args = parser.parse_args()
    
    # Create sample data if requested
    if args.create_sample_data:
        logger.info("Creating sample data...")
        from create_sample_data import create_sample_stock_data
        create_sample_stock_data(output_path='data/raw/stock_data.csv')
    
    # Initialize and run pipeline
    pipeline = LocalMLOpsPipeline(config_path=args.config, base_dir=args.base_dir)
    
    try:
        results = pipeline.execute_pipeline(steps=args.steps)
        print(f"Pipeline completed successfully!")
        print(f"Run ID: {pipeline.run_id}")
        print(f"Results directory: {pipeline.run_dir}")
        
        # Print key metrics if evaluation was run
        if 'evaluation' in results and 'result' in results['evaluation']:
            eval_metrics = results['evaluation']['result']
            print(f"Model Performance:")
            print(f"  MAE: {eval_metrics.get('mae', 'N/A'):.4f}")
            print(f"  RMSE: {eval_metrics.get('rmse', 'N/A'):.4f}")
            print(f"  MAPE: {eval_metrics.get('mape', 'N/A'):.2f}%")
            print(f"  Directional Accuracy: {eval_metrics.get('directional_accuracy', 'N/A'):.2f}%")
        
    except Exception as e:
        print(f"Pipeline failed: {str(e)}")
        print(f"Check error details in: {pipeline.run_dir}/pipeline_error.json")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
