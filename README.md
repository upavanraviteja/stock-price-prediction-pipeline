# Stock Price Forecasting MLOps Pipeline

A comprehensive MLOps pipeline for forecasting stock prices using LSTM neural networks and Amazon SageMaker. This project implements a production-ready, modular machine learning pipeline with automated training, evaluation, and deployment capabilities for time series forecasting.

## Project Overview

This pipeline forecasts stock prices using historical price data and technical indicators. The model uses Long Short-Term Memory (LSTM) neural networks implemented in PyTorch to capture temporal dependencies in financial time series data.

### Key Features

- **LSTM Neural Networks**: Deep learning model using PyTorch for time series forecasting
- **Technical Indicators**: Advanced feature engineering with technical analysis indicators
- **Modular Architecture**: Separate modules for data preprocessing, feature engineering, model training, evaluation, and inference
- **SageMaker Integration**: Full MLOps pipeline using Amazon SageMaker Pipelines
- **Time Series Validation**: Proper time series cross-validation and walk-forward analysis
- **Model Evaluation**: Comprehensive evaluation with forecasting-specific metrics (MAE, RMSE, MAPE, Directional Accuracy)
- **Automated Deployment**: Conditional model registration based on performance thresholds
- **Scalable Inference**: Batch and real-time prediction capabilities

### Model Architecture

- **Input**: Historical stock prices and technical indicators (sequence length: 60 days)
- **LSTM Layers**: 2-layer LSTM with dropout for regularization
- **Output**: Next day's closing price prediction
- **Loss Function**: Mean Squared Error (MSE)
- **Optimizer**: Adam with learning rate scheduling

### Dataset

The pipeline uses stock market data fetched from Yahoo Finance, including:
- Open, High, Low, Close prices
- Volume
- Technical indicators (RSI, MACD, Bollinger Bands, Moving Averages)

### Prerequisites

- Python 3.8+
- PyTorch 2.0+
- AWS Account with SageMaker access
- AWS CLI configured
- Required permissions for SageMaker, S3, and IAM

### Quick Start

#### Install Dependencies
```bash
pip install -r requirements.txt
```

#### Run Local Training
```bash
python src/model_training/trainer.py \
    --symbol AAPL \
    --sequence-length 60 \
    --model-output-path models/lstm_model.pth
```

### SageMaker Pipeline Deployment

#### Create and Deploy Pipeline
```bash
python sagemaker_pipeline.py \
    --config-path config.json \
    --deploy \
    --execute
```

### Configuration

Edit `config.json` to customize:
- Stock symbols to forecast
- LSTM architecture parameters
- Training hyperparameters
- Feature engineering settings
- Evaluation metrics thresholds

### Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request
