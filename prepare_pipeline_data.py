import pandas as pd
import numpy as np
import os
from pathlib import Path

def prepare_pipeline_data(input_path: str = "data/raw/synthetic_financial_news.csv", 
                          output_path: str = "data/processed/financial_data.pkl"):
    """
    Transforms raw synthetic news CSV into the format required by the 
    'Quantifying Semantic Shift' pipeline.
    """
    print(f"Loading raw synthetic data from {input_path}...")
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Source file {input_path} not found.")
    
    df = pd.read_csv(input_path)
    
    # --- Step 1: Handle Duplicates and Aggregation ---
    print("Formatting text and target returns...")
    # Convert date to datetime for sorting
    df['date'] = pd.to_datetime(df['date'])
    
    # Fill missing values
    df['headline'] = df['headline'].fillna('')
    df['article_body'] = df['article_body'].fillna('')
    df['target_return'] = pd.to_numeric(df['target_return'], errors='coerce').fillna(0.0)
    
    # Aggregate by [date, ticker, sector] to ensure unique MultiIndex
    print("Aggregating duplicates by date, ticker, and sector...")
    df = df.groupby(['date', 'ticker', 'sector']).agg({
        'headline': ' '.join,
        'article_body': ' '.join,
        'target_return': 'mean'
    }).reset_index()

    # Create aggregated_text
    df['aggregated_text'] = df['headline'] + ". " + df['article_body']
    
    # --- Step 2: Add dummy financial columns (required by schema validation) ---
    print("Generating consistent OHLCV data to satisfy schema validation...")
    
    # We need Adj Close to match target_return for every ticker
    # Recalculated return = (Adj Close[t+1] - Adj Close[t]) / Adj Close[t] * 100
    # From ingest.py line 674: target_return[t] = (Adj_Close[t+1] - Adj_Close[t]) / Adj_Close[t] * 100
    
    def construct_price_path(group):
        # We start at 100.0
        prices = [100.0]
        # target_return[i] is the return from day i to day i+1
        rets = group['target_return'].values
        for r in rets[:-1]:
            next_p = prices[-1] * (1 + r / 100.0)
            prices.append(next_p)
        
        group['Adj Close'] = prices
        # The last target_return MUST be NaN per ingest.py line 652
        # Use .iloc to set the value safe from index issues
        group.iloc[-1, group.columns.get_loc('target_return')] = np.nan
        return group

    # Important: df is flat for groupby
    df = df.reset_index()
    df = df.sort_values(['ticker', 'date'])
    df = df.groupby('ticker', group_keys=False).apply(construct_price_path)
    
    df['Open'] = df['Adj Close']
    df['High'] = df['Adj Close'] * 1.01
    df['Low'] = df['Adj Close'] * 0.99
    df['Close'] = df['Adj Close']
    df['Volume'] = 1000000
    df['Volume'] = df['Volume'].astype(np.int64)
    
    # --- Step 3: Set and Sort MultiIndex ---
    print("Setting MultiIndex (date, ticker, sector)...")
    df = df.set_index(['date', 'ticker', 'sector']).sort_index()
    
    # --- Step 4: Final Column Cleanup ---
    cols_to_keep = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'aggregated_text', 'target_return']
    df = df[cols_to_keep]
    
    # --- Step 5: Save to Processed Directory ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_pickle(output_path)
    print(f"Successfully prepared data. Saved {len(df)} unique samples to {output_path}")

if __name__ == "__main__":
    prepare_pipeline_data()
