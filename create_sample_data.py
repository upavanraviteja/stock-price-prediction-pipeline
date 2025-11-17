#!/usr/bin/env python3
"""
Create sample stock data for local pipeline testing.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_sample_stock_data(
    symbol: str = "AAPL",
    start_date: str = "2020-01-01",
    end_date: str = "2024-01-01",
    n_days: int = None,
    output_path: str = "data/raw/stock_data.csv"
) -> pd.DataFrame:
    """
    Create realistic sample stock data with proper OHLCV relationships.
    
    Args:
        symbol: Stock symbol
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        n_days: Number of days (overrides date range if provided)
        output_path: Output file path
        
    Returns:
        DataFrame with stock data
    """
    logger.info(f"Creating sample stock data for {symbol}")
    
    # Generate date range
    if n_days:
        dates = pd.date_range(start=start_date, periods=n_days, freq='D')
    else:
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Filter to business days only
    dates = dates[dates.weekday < 5]  # Monday=0, Sunday=6
    n_days = len(dates)
    
    logger.info(f"Generating {n_days} trading days from {dates[0]} to {dates[-1]}")
    
    # Initialize parameters for realistic stock price simulation
    initial_price = 150.0
    annual_drift = 0.08  # 8% annual growth
    annual_volatility = 0.25  # 25% annual volatility
    
    # Convert to daily parameters
    daily_drift = annual_drift / 252  # 252 trading days per year
    daily_volatility = annual_volatility / np.sqrt(252)
    
    # Generate price series using geometric Brownian motion
    np.random.seed(42)  # For reproducible results
    
    # Generate random returns
    random_returns = np.random.normal(daily_drift, daily_volatility, n_days)
    
    # Add some trend and seasonality
    trend = np.linspace(0, 0.5, n_days)  # Gradual upward trend
    seasonality = 0.02 * np.sin(2 * np.pi * np.arange(n_days) / 252)  # Annual seasonality
    
    # Combine effects
    returns = random_returns + trend * daily_drift + seasonality
    
    # Calculate cumulative prices
    price_multipliers = np.exp(np.cumsum(returns))
    close_prices = initial_price * price_multipliers
    
    # Generate OHLV data based on close prices
    data = []
    
    for i, (date, close) in enumerate(zip(dates, close_prices)):
        # Generate intraday volatility (smaller than daily)
        intraday_vol = daily_volatility * 0.3
        
        # Generate high and low around close price
        high_factor = 1 + abs(np.random.normal(0, intraday_vol))
        low_factor = 1 - abs(np.random.normal(0, intraday_vol))
        
        # Calculate open price (related to previous close with some gap)
        if i == 0:
            open_price = close * np.random.uniform(0.98, 1.02)
        else:
            # Gap from previous close
            gap_factor = np.random.normal(1.0, 0.01)  # Small overnight gap
            open_price = data[i-1]['Close'] * gap_factor
        
        # Ensure high >= max(open, close) and low <= min(open, close)
        high = max(open_price, close) * high_factor
        low = min(open_price, close) * low_factor
        
        # Generate volume (higher volume on larger price moves)
        price_change = abs(close - open_price) / open_price
        base_volume = 50000000  # 50M shares base
        volume_multiplier = 1 + price_change * 5  # Higher volume on big moves
        volume = int(base_volume * volume_multiplier * np.random.uniform(0.5, 2.0))
        
        data.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Symbol': symbol,
            'Open': round(open_price, 2),
            'High': round(high, 2),
            'Low': round(low, 2),
            'Close': round(close, 2),
            'Volume': volume,
            'Adj Close': round(close, 2)  # Assuming no splits/dividends
        })
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Add some market events (simulate earnings, news, etc.)
    # Randomly select some days for higher volatility
    event_days = np.random.choice(len(df), size=int(len(df) * 0.05), replace=False)
    
    for event_day in event_days:
        # Increase volume and price movement on event days
        df.loc[event_day, 'Volume'] = int(df.loc[event_day, 'Volume'] * np.random.uniform(2, 5))
        
        # Larger price movement
        price_shock = np.random.normal(0, 0.05)  # ±5% shock
        for col in ['Open', 'High', 'Low', 'Close', 'Adj Close']:
            df.loc[event_day, col] = df.loc[event_day, col] * (1 + price_shock)
        
        # Ensure OHLC relationships are maintained
        df.loc[event_day, 'High'] = max(df.loc[event_day, ['Open', 'High', 'Low', 'Close']])
        df.loc[event_day, 'Low'] = min(df.loc[event_day, ['Open', 'High', 'Low', 'Close']])
    
    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    logger.info(f"Sample stock data saved to {output_path}")
    logger.info(f"Data shape: {df.shape}")
    logger.info(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    logger.info(f"Price range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
    logger.info(f"Average volume: {df['Volume'].mean():,.0f}")
    
    return df

def create_multiple_stocks(
    symbols: list = ["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"],
    start_date: str = "2020-01-01",
    end_date: str = "2024-01-01",
    output_dir: str = "data/raw"
) -> dict:
    """
    Create sample data for multiple stocks.
    
    Args:
        symbols: List of stock symbols
        start_date: Start date
        end_date: End date
        output_dir: Output directory
        
    Returns:
        Dictionary of DataFrames by symbol
    """
    logger.info(f"Creating sample data for {len(symbols)} stocks")
    
    stocks_data = {}
    
    for symbol in symbols:
        # Vary initial prices and characteristics by stock
        initial_prices = {
            "AAPL": 150.0,
            "GOOGL": 2500.0,
            "MSFT": 300.0,
            "TSLA": 800.0,
            "AMZN": 3200.0
        }
        
        # Create individual stock file
        output_path = os.path.join(output_dir, f"{symbol}_stock_data.csv")
        df = create_sample_stock_data(
            symbol=symbol,
            start_date=start_date,
            end_date=end_date,
            output_path=output_path
        )
        
        stocks_data[symbol] = df
    
    # Create combined file
    combined_df = pd.concat(stocks_data.values(), ignore_index=True)
    combined_path = os.path.join(output_dir, "combined_stock_data.csv")
    combined_df.to_csv(combined_path, index=False)
    
    logger.info(f"Combined stock data saved to {combined_path}")
    logger.info(f"Combined data shape: {combined_df.shape}")
    
    return stocks_data

def main():
    """
    Main function to create sample data.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Create sample stock data')
    parser.add_argument('--symbol', type=str, default='AAPL', help='Stock symbol')
    parser.add_argument('--start-date', type=str, default='2020-01-01', help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, default='2024-01-01', help='End date (YYYY-MM-DD)')
    parser.add_argument('--output-path', type=str, default='data/raw/stock_data.csv', help='Output file path')
    parser.add_argument('--multiple', action='store_true', help='Create data for multiple stocks')
    
    args = parser.parse_args()
    
    if args.multiple:
        create_multiple_stocks(
            start_date=args.start_date,
            end_date=args.end_date
        )
    else:
        create_sample_stock_data(
            symbol=args.symbol,
            start_date=args.start_date,
            end_date=args.end_date,
