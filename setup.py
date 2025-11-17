"""
Setup script for Stock Price Prediction Pipeline.
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="stock-price-prediction-pipeline",
    version="1.0.0",
    author="Stock Prediction Team",
    author_email="tezauppu@gmail.com",
    description="MLOps pipeline for predicting stock prices using SageMaker",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/upavanraviteja/stock-price-prediction-pipeline",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.5.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "stock-predict=inference.predictor:main",
            "stock-train=model_training.trainer:main",
            "stock-preprocess=data_preprocessing.preprocessor:main",
            "stock-features=feature_engineering.feature_engineer:main",
            "stock-evaluate=model_evaluation.evaluator:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.yaml", "*.yml", "*.json"],
    },
)
