from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Callable, Union, Optional
import re
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
import asyncio
import json
import hashlib
from pathlib import Path
from openai import AsyncOpenAI, RateLimitError
from tqdm.asyncio import tqdm as async_tqdm
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix
import torch
from torch.utils.data import DataLoader
from src.training.models import LSTMRegressionModel, TextTransformerRegressionModel, FeatureEnhancedMLP
from src.training.train import FinancialDataset, TextTransformerDataset, _handle_batch_input

DataSplits = Dict[str, Dict[str, pd.DataFrame]]
TfidfFeatures = Dict[str, Dict[str, csr_matrix]]
EmbeddingFeatures = Dict[str, Dict[str, np.ndarray]]
CombinedFeatures = Dict[str, Dict[str, np.ndarray]]


def _extract_causal_polarity(
    text: str,
    positive_keywords: List[str],
    negative_keywords: List[str]
) -> int:
    """
    Internal helper to extract causal polarity from text via keyword counting.

    This function performs a simple keyword match to determine the overall
    sentiment polarity of a given text. It is case-insensitive and matches
    whole words only.

    Args:
        text: The input string to analyze.
        positive_keywords: A list of keywords indicating positive sentiment.
        negative_keywords: A list of keywords indicating negative sentiment.

    Returns:
        An integer representing the polarity: 1 for positive, -1 for negative,
        and 0 for neutral or ambiguous.
    """
    # Ensure the input is a string.
    if not isinstance(text, str):
        return 0

    # Count occurrences of positive keywords using a case-insensitive, whole-word regex search.
    pos_count = sum(len(re.findall(r'\b' + kw + r'\b', text, re.IGNORECASE)) for kw in positive_keywords)

    # Count occurrences of negative keywords.
    neg_count = sum(len(re.findall(r'\b' + kw + r'\b', text, re.IGNORECASE)) for kw in negative_keywords)

    # Determine the final polarity based on the counts.
    if pos_count > neg_count:
        return 1
    elif neg_count > pos_count:
        return -1
    else:
        return 0


def compute_fcas(predictions_df: pd.DataFrame, **kwargs) -> pd.Series:
    """
    Computes the Financial Causal Attribution Score (FCAS).

    FCAS measures the alignment between a model's prediction direction (positive
    or negative return) and the causal sentiment polarity implied by the input
    text. A higher score indicates that the model's predictions are more
    consistent with the simple causal cues in the news.

    The calculation follows the equation from the paper:
    FCAS = E[I(sign(prediction) == sign(causal_cue))]
    where the expectation is taken over all samples with non-zero causal cues.

    Args:
        predictions_df: The enriched DataFrame containing predictions, ground
                        truth, and the 'aggregated_text' for each sample.
        **kwargs: Catches unused arguments from the orchestrator.

    Returns:
        A pandas Series containing the FCAS for each (regime, model_type) pair,
        indexed by a MultiIndex.
    """
    # Log the start of the computation.
    logging.info("Computing Financial Causal Attribution Score (FCAS)...")

    # Work on a copy to avoid modifying the original DataFrame.
    df = predictions_df.copy()

    # Define comprehensive, financially relevant keywords for sentiment polarity.
    positive_keywords = ["growth", "surge", "increase", "rise", "gain", "profit", "beat", "strong", "positive", "expansion", "boost", "outperform", "record", "upbeat"]
    negative_keywords = ["decline", "fall", "decrease", "drop", "loss", "miss", "weak", "negative", "contraction", "plunge", "crash", "underperform", "risk", "concern"]

    # Apply the helper function to each row to determine the causal polarity of the text.
    df['causal_polarity'] = df['aggregated_text'].apply(
        _extract_causal_polarity, args=(positive_keywords, negative_keywords)
    )

    # Filter out samples where the text was neutral or ambiguous (polarity = 0).
    df_filtered = df[df['causal_polarity'] != 0].copy()

    # Handle the case where no samples have a clear causal direction.
    if df_filtered.empty:
        logging.warning("No samples with clear causal polarity found for FCAS calculation.")
        return pd.Series(name='FCAS', dtype=float)

    # Determine the alignment: True if the sign of the prediction matches the sign of the polarity.
    df_filtered['alignment'] = (np.sign(df_filtered['prediction']) == np.sign(df_filtered['causal_polarity']))

    # Calculate the final FCAS by taking the mean of the boolean 'alignment' series for each group.
    fcas_series = df_filtered.groupby(['regime', 'model_type'])['alignment'].mean()
    fcas_series.index.names = ['regime', 'model_type']
    fcas_series.name = 'FCAS'
    
    # Return the resulting Series.
    return fcas_series


def compute_tsv(embedding_features: Dict[str, Dict[str, np.ndarray]], data_splits: Dict[str, Dict[str, pd.DataFrame]], **kwargs) -> pd.Series:
    """
    Computes the Temporal Semantic Volatility (TSV).

    TSV quantifies the average semantic drift between consecutive news articles
    within the test set of each regime. It is calculated as the mean Euclidean
    distance between the sentence embeddings of chronologically adjacent texts.
    A higher TSV indicates greater narrative change over time.

    The calculation follows the equation from the paper:
    TSV = (1/(N-1)) * sum(||embedding_{i+1} - embedding_i||_2)

    Args:
        embedding_features: A nested dictionary containing the sentence embedding
                            NumPy arrays for all data splits.
        data_splits: The nested dictionary of data splits, used to access the
                     date index for chronological sorting.
        **kwargs: Catches unused arguments from the orchestrator.

    Returns:
        A pandas Series containing the TSV for each regime, indexed by regime name.
    """
    # Log the start of the computation.
    logging.info("Computing Temporal Semantic Volatility (TSV)...")

    # Dictionary to store the final TSV score for each regime.
    tsv_scores = {}

    # Iterate through each regime defined in the data splits.
    for regime_name in data_splits.keys():
        # Get the test set DataFrame for the current regime.
        test_df = data_splits[regime_name]['testing']

        # A minimum of two data points are required to compute a difference.
        if len(test_df) < 2:
            tsv_scores[regime_name] = np.nan
            continue

        # Retrieve the corresponding sentence embeddings for the test set.
        test_embeddings = embedding_features[regime_name]['testing']

        # Create a temporary DataFrame to align embeddings with their dates.
        temp_df = pd.DataFrame(test_embeddings, index=test_df.index)

        # Sort this DataFrame chronologically by the 'date' level of the index.
        temp_df = temp_df.sort_index(level='date')

        # Extract the sorted embeddings as a NumPy array.
        sorted_embeddings = temp_df.values

        # Calculate the vector difference between each consecutive embedding.
        # `np.diff` computes the difference between adjacent elements.
        differences = np.diff(sorted_embeddings, axis=0)

        # Calculate the Euclidean (L2) norm of each difference vector.
        distances = np.linalg.norm(differences, axis=1)

        # The TSV is the mean of these distances.
        tsv_scores[regime_name] = distances.mean()

    # Convert the dictionary of scores to a pandas Series, ensure index name matches.
    tsv_s = pd.Series(tsv_scores, name='TSV')
    tsv_s.index.name = 'regime'
    return tsv_s


def _perturb_text(text: str, perturbation_map: Dict[str, str]) -> Union[str, None]:
    """
    Internal helper to apply a single, first-occurrence keyword perturbation.

    This function searches for the first keyword from the perturbation map in
    the text and replaces it with its counterpart.

    Args:
        text: The input string to perturb.
        perturbation_map: A dictionary mapping keywords to their replacements.

    Returns:
        The perturbed string, or None if no keywords were found to replace.
    """
    # Ensure the input is a string.
    if not isinstance(text, str):
        return None

    # Iterate through the keyword-replacement pairs.
    for word, replacement in perturbation_map.items():
        # Use a case-insensitive, whole-word regex pattern.
        pattern = r'\b' + re.escape(word) + r'\b'
        # Check if the keyword exists in the text.
        if re.search(pattern, text, re.IGNORECASE):
            # If found, perform a single replacement and return immediately.
            return re.sub(pattern, replacement, text, count=1, flags=re.IGNORECASE)

    # If the loop completes without finding any keywords, return None.
    return None


def compute_pcs(
    predictions_df: pd.DataFrame,
    training_results: Dict[str, Any],
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    study_config: Dict[str, Any],
    vectorizer: TfidfVectorizer,
    st_model: SentenceTransformer,
    tokenizer: PreTrainedTokenizerBase,
    **kwargs
) -> pd.Series:
    """
    Computes the Patent Cliff Sensitivity (PCS).

    PCS measures a model's output sensitivity to small, controlled semantic
    changes in the input text. It is calculated as the average absolute
    difference between a model's original prediction and its prediction on a
    semantically perturbed version of the input text.

    The calculation follows the equation from the paper:
    PCS = E[|f_theta(x) - f_theta(x_perturbed)|]

    This is a computationally intensive process as it requires re-running
    feature engineering and inference for many samples.

    Args:
        predictions_df: DataFrame with original predictions.
        training_results: Dictionary with paths to trained model checkpoints.
        data_splits: The original data splits to get the raw text.
        study_config: The main study configuration dictionary.
        vectorizer: The globally fitted TfidfVectorizer.
        st_model: The initialized SentenceTransformer model.
        tokenizer: The initialized HuggingFace tokenizer.
        **kwargs: Catches unused arguments.

    Returns:
        A pandas Series of PCS scores for each (regime, model_type) pair.
    """
    # Log the start of this intensive computation.
    logging.info("Computing Patent Cliff Sensitivity (PCS)...")

    # Determine the compute device.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Define the bidirectional map for semantic perturbations.
    perturbation_map = {
        "growth": "decline", "increase": "decrease", "rise": "fall", "gain": "loss",
        "profit": "loss", "beat": "miss", "strong": "weak", "positive": "negative",
        "expansion": "contraction", "boost": "drop", "outperform": "underperform",
        "decline": "growth", "decrease": "increase", "fall": "rise",
        "miss": "beat", "weak": "strong", "negative": "positive",
        "contraction": "expansion", "drop": "boost", "underperform": "outperform"
    }

    # List to store the results (absolute differences) from all runs.
    all_diffs = []

    # --- Main Loop: Iterate through each of the 12 experimental cells ---
    for regime_name, model_runs in tqdm(training_results.items(), desc="PCS Regimes"):
        for model_type, run_result in model_runs.items():

            # --- 1. Load the specific model for this cell ---
            checkpoint_path = run_result['best_model_path']
            model_config = study_config['model_training']['architectures'][model_type]
            model_classes = {'lstm': LSTMRegressionModel, 'text_transformer': TextTransformerRegressionModel, 'feature_transformer': FeatureEnhancedMLP}
            model = model_classes[model_type](model_config)
            model.load_state_dict(torch.load(checkpoint_path, map_location=device))
            model.to(device).eval()

            # --- 2. Prepare data for this cell ---
            test_df = data_splits[regime_name]['testing']
            if test_df.empty: continue

            # Get the original predictions for this cell's test set.
            original_preds = predictions_df[
                (predictions_df['regime'] == regime_name) & (predictions_df['model_type'] == model_type)
            ]

            # --- 3. Perturb texts and identify valid samples ---
            perturbed_texts = test_df['aggregated_text'].apply(lambda x: _perturb_text(x, perturbation_map))
            valid_indices = perturbed_texts.notna()

            if not valid_indices.any(): continue

            perturbed_texts_list = perturbed_texts[valid_indices].tolist()

            # --- 4. Re-run feature engineering and inference on perturbed data ---
            with torch.no_grad():
                # This block dynamically creates the correct feature set for the perturbed text.
                if model_type == 'text_transformer':
                    encodings = tokenizer(perturbed_texts_list, max_length=512, padding='max_length', truncation=True, return_tensors='pt')
                    # Use a dummy target array for the Dataset.
                    dataloader = DataLoader(TextTransformerDataset(encodings, np.zeros(len(perturbed_texts_list))), batch_size=128)
                else:
                    perturbed_tfidf = vectorizer.transform(perturbed_texts_list).toarray()
                    perturbed_emb = st_model.encode(perturbed_texts_list, batch_size=128, show_progress_bar=False)
                    if model_type == 'lstm':
                        features = perturbed_tfidf
                    else: # feature_transformer
                        features = np.hstack([perturbed_tfidf, perturbed_emb])
                    dataloader = DataLoader(FinancialDataset(features, np.zeros(len(features))), batch_size=128)

                # --- 5. Generate predictions in batches ---
                perturbed_predictions = []
                for batch in dataloader:
                    features_batch, _ = _handle_batch_input(batch, device)
                    preds = model(**features_batch) if isinstance(features_batch, dict) else model(features_batch)
                    perturbed_predictions.append(preds.cpu().numpy())

            perturbed_predictions = np.vstack(perturbed_predictions).flatten()

            # --- 6. Calculate and store absolute differences ---
            diffs_df = original_preds.loc[valid_indices].copy()
            diffs_df['perturbed_prediction'] = perturbed_predictions
            diffs_df['abs_diff'] = (diffs_df['prediction'] - diffs_df['perturbed_prediction']).abs()
            all_diffs.append(diffs_df[['regime', 'model_type', 'abs_diff']])

    # --- 7. Aggregate final PCS scores ---
    if not all_diffs:
        return pd.Series(name='PCS', dtype=float)

    final_diffs_df = pd.concat(all_diffs)
    pcs_series = final_diffs_df.groupby(['regime', 'model_type'])['abs_diff'].mean()
    pcs_series.index.names = ['regime', 'model_type']
    pcs_series.name = 'PCS'
    return pcs_series


async def _get_nlics_score_for_row_cached(
    session: AsyncOpenAI,
    row: pd.Series,
    config: Dict[str, Any],
    cache: Dict[str, float],
    cache_path: Path
) -> float:
    """
    Async helper to get NLICS score for a single row with retry and caching.

    This function generates a unique key for the input, checks a cache,
    and only makes an API call if the result is not already cached. It includes
    robust error handling with exponential backoff for API calls.

    Args:
        session: The active AsyncOpenAI client session.
        row: A row from the predictions DataFrame.
        config: The NLICS configuration dictionary.
        cache: The in-memory cache dictionary.
        cache_path: The path to the persistent cache file.

    Returns:
        The calculated NLICS score (1.0, 0.5, or 0.0), or np.nan on failure.
    """
    # Generate the prediction hypothesis string.
    hypothesis = "The stock price will increase" if row['prediction'] > 0 else "The stock price will decrease"
    # Truncate text to a reasonable length to manage token costs and context windows.
    text_excerpt = row['aggregated_text'][:2000]

    # Create a unique, deterministic hash key for this text-hypothesis pair.
    cache_key = hashlib.sha256((text_excerpt + hypothesis).encode('utf-8')).hexdigest()

    # First, check the in-memory cache for the result.
    if cache_key in cache:
        return cache[cache_key]

    # If not in cache, format the prompt for the API call.
    user_prompt = config['prompt_template']['user'].format(news_excerpt=text_excerpt, prediction_hypothesis=hypothesis)

    # Implement a retry loop with exponential backoff for API call robustness.
    for attempt in range(3):
        try:
            # Make the asynchronous API call.
            response = await session.chat.completions.create(
                model=config['llm_model_identifier'],
                messages=[
                    {"role": "system", "content": config['prompt_template']['system']},
                    {"role": "user", "content": user_prompt}
                ],
                **config['llm_settings']
            )

            # Rigorously parse the response to get the top token and its probability.
            top_logprob = response.choices[0].logprobs.content[0]
            token = top_logprob.token.strip()
            confidence = np.exp(top_logprob.logprob)

            # Apply the precise scoring rule from the paper.
            score = 0.5  # Default to 'Uncertain'
            if token == "Yes" and confidence > config['scoring_rules']['confidence_threshold']:
                score = 1.0
            elif token == "No":
                score = 0.0

            # Update the in-memory cache.
            cache[cache_key] = score
            # Append the new result to the persistent cache file for future runs.
            with open(cache_path, 'a') as f:
                f.write(json.dumps({'key': cache_key, 'score': score}) + '\n')
            return score
        except RateLimitError as e:
            # Handle rate limit errors by waiting for the suggested duration.
            logging.warning(f"Rate limit hit. Waiting for {e.retry_after or 2 ** attempt}s...")
            await asyncio.sleep(e.retry_after or 2 ** attempt)
        except Exception as e:
            # Handle other transient errors.
            logging.warning(f"API call failed on attempt {attempt + 1}: {e}")
            if attempt < 2: await asyncio.sleep(2 ** attempt)

    # If all retries fail, return NaN.
    return np.nan


async def _compute_nlics_async_cached(
    df: pd.DataFrame,
    config: Dict[str, Any],
    cache_path: Path
) -> pd.Series:
    """
    Asynchronous orchestrator for NLICS computation with persistent caching.

    This function manages the high-throughput, asynchronous execution of NLI
    evaluations using an external API (e.g., OpenAI). It is designed for
    efficiency and robustness by:
    1.  Loading a persistent, file-based cache to avoid re-processing and
        re-incurring costs for previously seen text-hypothesis pairs.
    2.  Creating an asynchronous API client.
    3.  Generating a list of concurrent tasks, one for each row in the input
        DataFrame.
    4.  Executing these tasks in parallel using `asyncio.gather`, with a
        progress bar for user feedback.

    Args:
        df (pd.DataFrame): The DataFrame containing the samples to be evaluated.
                           Must include 'aggregated_text' and 'prediction' columns.
        config (Dict[str, Any]): The NLICS configuration dictionary, containing
                                 API keys, model identifiers, and prompt templates.
        cache_path (Path): The file path to the JSONL cache file for reading
                           and writing results.

    Returns:
        pd.Series: A pandas Series containing the calculated NLICS score for each
                   sample, indexed identically to the input DataFrame. Failed
                   evaluations will be represented by `np.nan`.
    """
    # --- 1. Load Existing Cache from Disk ---
    # Initialize an in-memory dictionary to hold the cache for fast lookups.
    cache: Dict[str, float] = {}

    # Check if the cache file already exists.
    if cache_path.exists():
        # Open the cache file for reading.
        with open(cache_path, 'r') as f:
            # Iterate through each line in the JSONL file.
            for line in f:
                try:
                    # Attempt to load the JSON object from the line.
                    entry = json.loads(line)
                    # Populate the in-memory cache with the key and score.
                    cache[entry['key']] = entry['score']
                except (json.JSONDecodeError, KeyError):
                    # If a line is corrupted or malformed, log a warning and skip it.
                    logging.warning(f"Skipping corrupted or malformed line in cache file: {line.strip()}")
                    continue

    # Log the number of entries successfully loaded from the cache.
    logging.info(f"Loaded {len(cache)} entries from NLICS cache at '{cache_path}'.")

    # --- 2. Initialize Asynchronous API Client ---
    # Create an instance of the AsyncOpenAI client using the API key from the config.
    client = AsyncOpenAI(api_key=config['api_key'])

    # --- 3. Create Concurrent Tasks ---
    # Create a list of coroutine tasks. Each task is a call to the helper
    # function that will process one row of the DataFrame.
    tasks = [
        _get_nlics_score_for_row_cached(client, row, config, cache, cache_path)
        for _, row in df.iterrows()
    ]

    # --- 4. Execute Tasks Concurrently ---
    # `async_tqdm.gather` is a wrapper around `asyncio.gather` that provides a
    # real-time progress bar, which is essential for monitoring long-running
    # asynchronous operations. It runs all tasks in the `tasks` list concurrently.
    scores = await async_tqdm.gather(*tasks, desc="Computing NLICS Scores")

    # --- 5. Return Results ---
    # Convert the list of returned scores into a pandas Series.
    # The index of the Series is explicitly set to the index of the input
    # DataFrame to ensure perfect alignment.
    return pd.Series(scores, index=df.index)

def compute_nlics(predictions_df: pd.DataFrame, study_config: Dict[str, Any], **kwargs) -> pd.Series:
    """
    Computes the NLI-based Logical Consistency Score (NLICS).

    NLICS uses a Large Language Model (GPT-4) to assess if a model's prediction
    is logically supported by the input news text. This implementation is highly
    performant due to asynchronous API calls and robust due to a persistent,
    file-based caching mechanism that prevents re-computation and re-incurring
    API costs on subsequent runs.

    Args:
        predictions_df: The enriched DataFrame of predictions.
        study_config: The main study configuration dictionary.
        **kwargs: Catches unused arguments.

    Returns:
        A pandas Series of NLICS scores for each (regime, model_type) pair.
    """
    # Log the start of the computation.
    logging.info("Computing NLICS (with async and caching)...")

    # Get the specific configuration for the NLICS metric.
    nlics_config = study_config['diagnostics']['nlics_metric']

    # Define the path for the persistent cache and ensure its directory exists.
    cache_path = Path("results/nlics_cache.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    # Run the main asynchronous logic.
    scores = asyncio.run(_compute_nlics_async_cached(predictions_df, nlics_config, cache_path))

    # Add the calculated scores to a copy of the DataFrame.
    df = predictions_df.copy()
    df['nlics_score'] = scores

    # Calculate the final NLICS by taking the mean score for each group.
    nlics_series = df.groupby(['regime', 'model_type'])['nlics_score'].mean()
    nlics_series.index.names = ['regime', 'model_type']
    nlics_series.name = 'NLICS'
    return nlics_series


def run_diagnostic_metrics_orchestrator(
    predictions_df: pd.DataFrame,
    study_config: Dict[str, Any],
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    embedding_features: EmbeddingFeatures,
    training_results: Dict[str, Any],
    vectorizer: TfidfVectorizer,
    st_model: SentenceTransformer,
    tokenizer: PreTrainedTokenizerBase,
    max_workers: int = 4
) -> pd.DataFrame:
    """
    Orchestrates the computation of all diagnostic metrics.

    This master function manages the execution of the entire diagnostic suite,
    including the computationally intensive PCS and the I/O-bound NLICS. It is
    designed for robustness and performance, handling failures in individual
    metric calculations gracefully and structuring the workflow logically.

    The workflow is as follows:
    1.  MSE is calculated directly and synchronously as it is fast.
    2.  Simpler, CPU-bound metrics (FCAS, TSV) are run in parallel using a
        ProcessPoolExecutor.
    3.  The complex, computationally intensive PCS metric is run sequentially
        as it is a major pipeline in itself.
    4.  The I/O-bound, asynchronous NLICS metric is run sequentially to manage
        its async event loop and caching mechanism.
    5.  All results are aggregated into a final, comprehensive "Robustness Profile"
        DataFrame.

    Args:
        predictions_df: The enriched DataFrame containing predictions, ground
                        truth, and all necessary metadata.
        study_config: The complete study configuration dictionary.
        data_splits: The original nested dictionary of data splits.
        embedding_features: The nested dictionary of sentence embedding features.
        training_results: The dictionary containing paths to trained model checkpoints.
        vectorizer: The globally fitted TfidfVectorizer.
        st_model: The initialized SentenceTransformer model.
        tokenizer: The initialized HuggingFace tokenizer.
        max_workers: The maximum number of parallel processes to use for
                     the simpler metric computations.

    Returns:
        A single DataFrame containing the complete Robustness Profile for all
        model-regime pairs, with metrics as columns.
    """
    # Log the start of the master orchestration.
    logging.info("====== Starting Definitive Diagnostic Metrics Orchestrator ======")

    # --- 1. Synchronous MSE Calculation ---
    # MSE is fast to compute directly from the 'squared_error' column.
    logging.info("Computing MSE...")
    # The calculation is a simple groupby-mean operation.
    mse_series = predictions_df.groupby(['regime', 'model_type'])['squared_error'].mean()
    # Name the resulting series for later joining.
    mse_series.name = 'MSE'

    # --- 2. Parallel Computation of Simpler Metrics (FCAS, TSV) ---
    # These metrics are CPU-bound and independent, making them ideal for parallelization.
    simple_metrics_to_run: Dict[str, Callable] = {
        'FCAS': compute_fcas,
        'TSV': compute_tsv
    }
    # This dictionary bundles all necessary artifacts to pass to each function.
    shared_args = {
        'predictions_df': predictions_df,
        'data_splits': data_splits,
        'embedding_features': embedding_features
    }

    # List to hold the resulting pandas Series from the parallel jobs.
    parallel_metric_results = []
    # Use a ProcessPoolExecutor for true parallelism on CPU-bound tasks.
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit each function call to the executor pool.
        future_to_metric = {
            executor.submit(func, **shared_args): name
            for name, func in simple_metrics_to_run.items()
        }

        # Process results as they complete, with a progress bar.
        for future in tqdm(as_completed(future_to_metric), total=len(future_to_metric), desc="Computing FCAS & TSV"):
            metric_name = future_to_metric[future]
            try:
                # Retrieve the result from the completed job.
                result_series = future.result()
                # Assign the correct name to the series.
                result_series.name = metric_name
                parallel_metric_results.append(result_series)
                logging.info(f"Successfully computed metric: {metric_name}")
            except Exception as e:
                # Log any exceptions gracefully without crashing the orchestrator.
                logging.error(f"Metric calculation for '{metric_name}' FAILED: {e}", exc_info=True)

    # --- 3. Sequential Computation of Complex Metrics (PCS, NLICS) ---
    # These are run sequentially because they are either extremely complex pipelines
    # (PCS) or manage their own concurrency (NLICS).

    # Compute PCS.
    try:
        pcs_series = compute_pcs(
            predictions_df=predictions_df,
            training_results=training_results,
            data_splits=data_splits,
            study_config=study_config,
            vectorizer=vectorizer,
            st_model=st_model,
            tokenizer=tokenizer
        )
        pcs_series.name = 'PCS'
    except Exception as e:
        logging.error(f"Metric 'PCS' failed entirely: {e}", exc_info=True)
        pcs_series = None

    # Compute NLICS.
    try:
        nlics_series = compute_nlics(
            predictions_df=predictions_df,
            study_config=study_config
        )
        nlics_series.name = 'NLICS'
    except Exception as e:
        logging.error(f"Metric 'NLICS' failed entirely: {e}", exc_info=True)
        nlics_series = None

    # --- 4. Aggregate All Results into a Single DataFrame ---
    logging.info("Aggregating all metric results into a final Robustness Profile table...")

    # Collect all metric series into a dictionary keyed by metric name.
    all_model_metrics = {}  # metrics indexed by (regime, model_type)
    tsv_series_final = None  # TSV is regime-only, handled separately

    # Add MSE.
    all_model_metrics['MSE'] = mse_series

    # Sort parallel results.
    for result_series in parallel_metric_results:
        if result_series.name == 'TSV':
            tsv_series_final = result_series
        else:
            all_model_metrics[result_series.name] = result_series

    # Add sequential metrics.
    if pcs_series is not None:
        all_model_metrics['PCS'] = pcs_series
    if nlics_series is not None:
        all_model_metrics['NLICS'] = nlics_series

    # Build the robustness profile DataFrame.
    # Filter out any empty series to avoid concat issues with mismatched indexes.
    non_empty = {k: v for k, v in all_model_metrics.items() if len(v) > 0}

    if non_empty:
        robustness_profile = pd.DataFrame(non_empty)
        # Ensure the index has the correct names after construction.
        if robustness_profile.index.nlevels == 2:
            robustness_profile.index.names = ['regime', 'model_type']
    else:
        # All metrics are empty; create an empty DataFrame with expected columns.
        robustness_profile = pd.DataFrame(
            columns=list(all_model_metrics.keys()),
            index=pd.MultiIndex.from_tuples([], names=['regime', 'model_type'])
        )

    # Add the regime-specific TSV metric if it exists.
    if tsv_series_final is not None and len(tsv_series_final) > 0:
        # Map TSV values to the 'regime' level of the MultiIndex.
        if robustness_profile.index.nlevels == 2:
            regime_level = robustness_profile.index.get_level_values('regime')
            robustness_profile['TSV'] = regime_level.map(tsv_series_final).values
        else:
            # Fallback: just add as a column if index is flat.
            robustness_profile = robustness_profile.join(
                tsv_series_final.to_frame(), how='left'
            )

    # Sort the index for a clean, canonical ordering.
    robustness_profile = robustness_profile.sort_index()

    # Log the final, completed table.
    logging.info("\n====== Diagnostic Metrics Orchestration Finished. ======")
    logging.info("Final Robustness Profile:\n" + robustness_profile.to_string(float_format='{:.4f}'.format))

    # Return the final DataFrame.
    return robustness_profile


