import pandas as pd
import numpy as np
from datetime import timedelta
import random
import os

def generate_synthetic_financial_data(num_samples: int = 1000, output_path: str = "data/raw/synthetic_financial_news.csv"):
    """
    Generates a synthetic dataset for testing the financial NLP pipeline.
    The dates are chosen to ensure coverage across all four regimes defined in config.yaml.
    """
    np.random.seed(42)
    random.seed(42)
    
    # Define date ranges covering the four regimes from config.yaml
    regimes = [
        ("2019-11-01", "2019-12-31"), # Pre-COVID
        ("2020-01-01", "2020-03-23"), # COVID
        ("2020-05-01", "2020-07-01"), # Post-COVID
        ("2022-02-15", "2022-06-15")  # Rate-Hike
    ]
    
    # Expand date ranges
    all_dates = []
    for start, end in regimes:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        days = (end_date - start_date).days
        all_dates.extend([(start_date + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(days + 1)])
        
    tickers_sectors = {
        'AAPL': 'Technology', 'MSFT': 'Technology', 'GOOGL': 'Technology',
        'JPM': 'Financials', 'BAC': 'Financials', 'C': 'Financials',
        'JNJ': 'Healthcare', 'PFE': 'Healthcare', 'UNH': 'Healthcare'
    }
    tickers = list(tickers_sectors.keys())
    
    positive_words = ["growth", "surge", "increase", "rise", "gain", "profit", "beat", "strong", "positive", "expansion"]
    negative_words = ["decline", "fall", "decrease", "drop", "loss", "miss", "weak", "negative", "contraction", "plunge"]
    
    data = []
    for _ in range(num_samples):
        # Pick random properties
        date = random.choice(all_dates)
        ticker = random.choice(tickers)
        sector = tickers_sectors[ticker]
        
        # Determine sentiment to align features
        is_positive = random.choice([True, False])
        word = random.choice(positive_words) if is_positive else random.choice(negative_words)
        
        headline = f"{ticker} reports {word} in Q3"
        article_body = f"The {sector} sector giant {ticker} has seen a significant {word} in recent times. Our analysts project further developments based on these factors."
        
        # Target return is numeric, simulating stock movement aligned with sentiment
        baseline_return = np.random.normal(0, 0.02)
        target_return = baseline_return + (0.05 if is_positive else -0.05)
        
        data.append({
            "date": date,
            "ticker": ticker,
            "sector": sector,
            "headline": headline,
            "article_body": article_body,
            "target_return": target_return
        })
        
    df = pd.DataFrame(data)
    
    # Ensure raw directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Synthetic dataset with {num_samples} samples generated at {output_path}")

if __name__ == "__main__":
    generate_synthetic_financial_data(2000)
