import pandas as pd
import numpy as np
from datetime import timedelta
import random
import os
import json
from openai import OpenAI

def load_env_file(dotenv_path: str = ".env"):
    """
    Manually loads key-value pairs from a .env file into os.environ.
    This avoids external dependencies like python-dotenv.
    """
    if not os.path.exists(dotenv_path):
        return
    
    with open(dotenv_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            # Remove whitespace and common quote characters
            v = v.strip().strip("'").strip('"')
            os.environ[k.strip()] = v

def generate_llm_synthetic_data(num_samples: int = 100, output_path: str = "data/raw/synthetic_financial_news.csv"):
    """
    Generates a synthetic financial dataset using OpenAI LLM.
    Loads credentials from .env if present.
    """
    load_env_file()
    
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is missing. Please check your .env file.")

    # Clean the key one more time just in case it was set manually in the shell with quotes
    api_key = api_key.strip().strip("'").strip('"')

    client = OpenAI(
        api_key=api_key,
        organization=os.environ.get("OPENAI_ORG_ID", "").strip().strip("'").strip('"') or None,
        project=os.environ.get("OPENAI_PROJECT_ID", "").strip().strip("'").strip('"') or None,
    )

    # Date ranges aligned with config.yaml regime partitions
    regimes = [
        ("2019-11-01", "2019-12-31"), # Pre-COVID
        ("2020-01-01", "2020-03-23"), # COVID
        ("2020-05-01", "2020-07-01"), # Post-COVID
        ("2022-02-15", "2022-06-15")  # Rate-Hike
    ]
    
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
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Process requests in batches
    batch_size = 5
    
    # Empty CSV if it already exists to overwrite
    if os.path.exists(output_path):
        pd.DataFrame(columns=["date", "ticker", "sector", "headline", "article_body", "target_return"]).to_csv(output_path, index=False)

    system_prompt = """You are an expert financial journalist and historical stock market analyst.
You need to generate synthetic financial news data matching the requested date, ticker, and sector.
For each requested item, generate a highly realistic headline and a brief 2-3 sentence article_body.
Ensure the text aligns with the historical macroeconomic sentiment for that date (e.g. early 2020: COVID crash, late 2020: recovery, 2022: rate hikes/inflation).

Return your response strictly as a JSON object containing a single key "data", which is an array of objects.
E.g.:
{
  "data": [
    {
      "headline": "...",
      "article_body": "...",
      "target_return": <float strictly between -0.15 and 0.15>
    }
  ]
}"""

    print(f"Starting LLM generation of {num_samples} samples in batches of {batch_size} using gpt-4o-mini...")
    success_count = 0

    for i in range(0, num_samples, batch_size):
        current_batch_size = min(batch_size, num_samples - i)
        
        requests_list = []
        for _ in range(current_batch_size):
            req = {
                "date": random.choice(all_dates),
                "ticker": random.choice(tickers),
            }
            req["sector"] = tickers_sectors[req["ticker"]]
            requests_list.append(req)

        user_prompt = f"Please generate {current_batch_size} samples. Here are the required inputs in order:\n"
        for idx, req in enumerate(requests_list):
            user_prompt += f"{idx+1}. Date: {req['date']}, Ticker: {req['ticker']}, Sector: {req['sector']}\n"
        
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini", # Using gpt-4o-mini for cost-efficient bulk generation
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={ "type": "json_object" }
            )
            
            content = response.choices[0].message.content
            parsed_json = json.loads(content)
            
            if "data" in parsed_json and len(parsed_json["data"]) == current_batch_size:
                batch_data = []
                for idx, result in enumerate(parsed_json["data"]):
                    combined = {
                        "date": requests_list[idx]["date"],
                        "ticker": requests_list[idx]["ticker"],
                        "sector": requests_list[idx]["sector"],
                        "headline": result.get("headline", ""),
                        "article_body": result.get("article_body", ""),
                        "target_return": result.get("target_return", 0.0)
                    }
                    batch_data.append(combined)
                
                # Append batch to csv
                df_batch = pd.DataFrame(batch_data)
                df_batch.to_csv(output_path, mode='a', header=not os.path.exists(output_path) or os.path.getsize(output_path) == 0, index=False)
                success_count += current_batch_size
                print(f"Generated {success_count}/{num_samples}...")
            else:
                print(f"Warning: JSON output did not contain expected number of items. Skipping batch...")

        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            break

    print(f"Finished generating. Saved {success_count} samples to '{output_path}'.")

if __name__ == "__main__":
    import sys
    samples = 100
    if len(sys.argv) > 1:
        samples = int(sys.argv[1])
    generate_llm_synthetic_data(samples)
