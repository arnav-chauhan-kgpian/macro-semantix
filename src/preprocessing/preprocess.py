# --- Standard Library Imports ---
import asyncio
import hashlib
import json
import logging
import math
import os
import pickle
import random
import re
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import combinations, permutations
from pathlib import Path
from typing import (Any, Callable, Dict, List, Optional, Set, Tuple, Union)

# --- Third-Party Library Imports ---

# Core Scientific Computing
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from scipy.stats import entropy, spearmanr

# Machine Learning (Scikit-learn)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split

# Deep Learning (PyTorch and associated)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

# Natural Language Processing (HuggingFace and SentenceTransformers)
from sentence_transformers import SentenceTransformer
from transformers import (AutoTokenizer, DistilBertModel, PreTrainedModel,
                          PreTrainedTokenizerBase, pipeline, Pipeline)

# LLM API Interaction
from openai import AsyncOpenAI, RateLimitError

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, HTML

# Progress Bars
from tqdm import tqdm
from tqdm.auto import tqdm as auto_tqdm
from tqdm.asyncio import tqdm as async_tqdm

# Define type aliases for clarity and maintainability.
DataSplits = Dict[str, Dict[str, pd.DataFrame]]
TfidfFeatures = Dict[str, Dict[str, csr_matrix]]
EmbeddingFeatures = Dict[str, Dict[str, np.ndarray]]
CombinedFeatures = Dict[str, Dict[str, np.ndarray]]

# Configure a logger for clear, standardized output.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


# Task 4: Temporal Regime Assignment

def _create_regime_classifier(
    regime_definitions: List[Dict[str, str]]
) -> callable:
    """
    Internal helper to create a fast, memoized regime classification function.

    This helper pre-processes the regime definitions from the config into a
    more efficient structure for lookup and returns a closure that can be
    applied to a DatetimeIndex.

    Args:
        regime_definitions: The list of regime definition dictionaries from the
                            study configuration.

    Returns:
        A callable function that takes a pandas Timestamp and returns the
        corresponding regime name as a string, or None if it's outside all regimes.
    """
    # --- Pre-processing for Efficiency ---
    # Convert the list of dicts to a DataFrame and parse dates to timezone-aware UTC.
    # This is done once, making the returned classifier function highly efficient.
    processed_regimes = pd.DataFrame(regime_definitions)
    processed_regimes['start_date'] = pd.to_datetime(
        processed_regimes['start_date']
    )
    processed_regimes['end_date'] = pd.to_datetime(
        processed_regimes['end_date']
    )

    # Convert to a list of tuples for fast iteration.
    regime_tuples = list(processed_regimes.itertuples(index=False, name=None))

    def classify_date(ts: pd.Timestamp) -> Optional[str]:
        """Classifies a single timestamp into a regime."""
        # --- Linear Scan for Classification ---
        # For a small number of regimes (like 4), a linear scan is optimal.
        # The boundary condition is inclusive: start_date <= ts <= end_date.
        for name, start, end in regime_tuples:
            if start <= ts <= end:
                # Return the name of the first matching regime.
                return name

        # If no regime matches, return None.
        return None

    # Return the configured classification function.
    return classify_date


def assign_regime_labels(
    df: pd.DataFrame,
    regime_definitions: List[Dict[str, str]]
) -> pd.DataFrame:
    """
    Assigns a 'regime' label to each row and filters out non-regime data.

    This function applies a classification function to the DataFrame's date
    index to label each row with its corresponding macroeconomic regime. It then
    removes any rows that do not fall within one of the defined regimes.

    Args:
        df: The input DataFrame with a DatetimeIndex at level 0.
        regime_definitions: The list of regime definition dictionaries.

    Returns:
        A new DataFrame with an added 'regime' column, containing only the
        data within the specified regimes. The 'regime' column is set to a
        memory-efficient categorical dtype.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if not isinstance(df.index, pd.MultiIndex) or not isinstance(df.index.levels[0], pd.DatetimeIndex):
        raise ValueError("DataFrame must have a MultiIndex with a DatetimeIndex at level 0.")

    # --- Operate on a copy to avoid side effects ---
    df_processed = df.copy()

    # --- Step 1: Create the Classification Function ---
    # This helper pre-processes the definitions for efficient application.
    regime_classifier = _create_regime_classifier(regime_definitions)

    # --- Step 2: Apply Regime Labels via Optimized Mapping ---
    # Use the highly optimized `.map()` method on the date index level.
    # This is significantly faster than row-wise `.apply()`.
    date_index = df_processed.index.get_level_values('date')
    regime_labels = date_index.map(regime_classifier)

    # Assign the generated labels to a new 'regime' column.
    df_processed['regime'] = regime_labels

    # --- Step 3: Filter Out Data Outside Regimes ---
    # Keep only the rows where a regime label was successfully assigned.
    rows_before = len(df_processed)
    df_processed = df_processed[df_processed['regime'].notna()]
    rows_after = len(df_processed)
    logging.info(
        f"Filtered out {rows_before - rows_after} rows that are outside "
        "any defined regime."
    )

    # --- Step 4: Optimize Memory Usage ---
    # Convert the 'regime' column to a categorical dtype.
    # This is highly memory-efficient and can speed up subsequent group-by operations.
    df_processed['regime'] = df_processed['regime'].astype('category')

    # Return the processed DataFrame.
    return df_processed


def validate_regime_assignment(
    df_regimes: pd.DataFrame,
    regime_definitions: List[Dict[str, str]]
) -> Tuple[bool, List[str]]:
    """
    Validates the outcome of the regime assignment process.

    This function performs a post-assignment audit to ensure that the data
    has been correctly partitioned. It verifies:
    1.  All defined regimes are present in the resulting DataFrame.
    2.  The observed date ranges for each regime in the data are consistent
        with the configuration.
    3.  Each regime contains a sufficient number of samples for analysis.

    Args:
        df_regimes: The DataFrame after regime labels have been assigned.
        regime_definitions: The original list of regime definition dictionaries.

    Returns:
        A tuple containing:
        - A boolean, True if the assignment is valid, False otherwise.
        - A list of strings, containing detailed descriptions of any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Pre-process config for easy lookup ---
    config_df = pd.DataFrame(regime_definitions)
    config_df['start_date'] = pd.to_datetime(config_df['start_date'])
    config_df['end_date'] = pd.to_datetime(config_df['end_date'])
    config_df = config_df.set_index('regime_name')

    # --- Step 1: Validate Presence of All Regimes ---
    # Get the set of regime names from the config and the data.
    expected_regimes = set(config_df.index)
    found_regimes = set(df_regimes['regime'].unique())

    # Check if any expected regimes are missing from the data.
    if expected_regimes != found_regimes:
        missing = expected_regimes - found_regimes
        errors.append(f"Regimes defined in config but not found in data: {missing}")
        # Return early if regimes are missing, as further checks are invalid.
        return False, errors

    # --- Step 2: Validate Temporal Boundaries and Sample Counts per Regime ---
    # The 'date' is in the MultiIndex, so we expose it as a column first.
    regime_stats = df_regimes.reset_index(level='date').groupby('regime').agg(
        observed_start=('date', 'min'),
        observed_end=('date', 'max'),
        sample_count=('date', 'size')
    )

    # Iterate through the calculated stats for each regime.
    for regime_name, stats in regime_stats.iterrows():
        # Retrieve the configured boundaries for the current regime.
        config_start = config_df.loc[regime_name, 'start_date']
        config_end = config_df.loc[regime_name, 'end_date']

        # Check if the observed date range is within the configured boundaries.
        if not (stats['observed_start'] >= config_start and stats['observed_end'] <= config_end):
            errors.append(
                f"Regime '{regime_name}' has data outside its defined boundaries. "
                f"Expected: [{config_start.date()}-{config_end.date()}], "
                f"Found: [{stats['observed_start'].date()}-{stats['observed_end'].date()}]."
            )

        # Check for sufficient sample size (e.g., minimum of 100 observations).
        min_samples = 100
        if stats['sample_count'] < min_samples:
            # This is a warning rather than a fatal error, but important to note.
            logging.warning(
                f"Regime '{regime_name}' has a low sample count "
                f"({stats['sample_count']}), which may affect model robustness."
            )

    # --- Final Validation Result ---
    is_valid = not errors
    return is_valid, errors


def run_regime_assignment_suite(
    df: pd.DataFrame,
    study_config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Orchestrates the full temporal regime assignment and validation pipeline.

    This function executes the complete workflow for Task 4. It takes the raw
    DataFrame and the study configuration, assigns regime labels, filters the
    data, validates the result, and returns the final, regime-partitioned DataFrame.

    Args:
        df: The raw input pandas DataFrame.
        study_config: The complete study configuration dictionary.

    Returns:
        A new DataFrame containing only data from the defined regimes, with a
        validated 'regime' column.

    Raises:
        ValueError: If the post-assignment validation fails.
    """
    logging.info("--- Running Task 4: Temporal Regime Assignment Suite ---")

    # Retrieve regime definitions from the configuration.
    regime_definitions = study_config['experimental_design']['regime_definitions']

    # --- Step 1 & 2: Assign Regime Labels and Filter Data ---
    logging.info("\nStep 1 & 2: Assigning regime labels and filtering data...")
    df_with_regimes = assign_regime_labels(df, regime_definitions)
    logging.info("Regime assignment and filtering complete.")
    logging.info(f"DataFrame shape after regime assignment: {df_with_regimes.shape}")
    logging.info("Sample counts per regime:\n" + str(df_with_regimes['regime'].value_counts()))

    # --- Step 3: Validate the Assignment ---
    logging.info("\nStep 3: Validating regime assignment...")
    is_valid, errors = validate_regime_assignment(df_with_regimes, regime_definitions)

    # Check the validation outcome.
    if not is_valid:
        # If validation fails, construct a detailed error report and raise an exception.
        error_report = "\n".join([f"- {error}" for error in errors])
        raise ValueError(f"Post-assignment validation failed:\n{error_report}")
    else:
        logging.info("Regime assignment validation PASSED.")

    # --- Final Output ---
    logging.info("\n>>> Temporal regime assignment suite completed successfully. <<<")
    # Return the final, validated, and regime-partitioned DataFrame.
    return df_with_regimes


# Task 5: Chronological Data Splitting Within Regimes

# Define a type alias for clarity and maintainability.
DataSplits = Dict[str, Dict[str, pd.DataFrame]]


def perform_chronological_split(
    regime_df: pd.DataFrame,
    split_ratios: Dict[str, float]
) -> Dict[str, pd.DataFrame]:
    """
    Splits a single regime's DataFrame into chronological train/val/test sets.

    This function is the core of the temporal splitting logic. It ensures that
    the data is partitioned without lookahead bias by first sorting the data
    by date and then slicing it based on the provided ratios.

    Args:
        regime_df: A DataFrame containing data for a single, isolated regime.
        split_ratios: A dictionary specifying the ratios for 'training',
                      'validation', and 'testing'.

    Returns:
        A dictionary containing the 'training', 'validation', and 'testing'
        DataFrames.

    Raises:
        ValueError: If the input DataFrame is too small to be split meaningfully.
    """
    # --- Input Validation ---
    min_samples_for_split = 10
    if len(regime_df) < min_samples_for_split:
        raise ValueError(
            f"Cannot split regime data with fewer than {min_samples_for_split} "
            f"samples. Found: {len(regime_df)}."
        )

    # --- Step 1: Ensure Chronological Order ---
    # Sort the DataFrame by the 'date' level of the index. This is non-negotiable
    # for preventing lookahead bias. We operate on a sorted view.
    sorted_df = regime_df.sort_index(level='date')
    n_samples = len(sorted_df)

    # --- Step 2: Calculate Split Indices on Date Boundaries ---
    # To satisfy strict temporal separation (last_train_date < first_val_date),
    # we must ensure that all rows for a given date are in the same split.
    unique_dates = sorted_df.index.get_level_values('date').unique()
    n_dates = len(unique_dates)
    
    train_ratio = split_ratios['training']
    val_ratio = split_ratios['validation']
    
    # Calculate how many full dates to include in each split.
    train_dates_count = math.floor(train_ratio * n_dates)
    val_dates_count = math.floor(val_ratio * n_dates)
    
    # Identify the boundary dates with safety checks.
    train_end_date = unique_dates[train_dates_count - 1]
    
    val_df = pd.DataFrame()
    test_df = pd.DataFrame()
    
    if train_dates_count < n_dates:
        val_start_date = unique_dates[train_dates_count]
        actual_val_count = min(val_dates_count, n_dates - train_dates_count)
        if actual_val_count > 0:
            val_end_date = unique_dates[train_dates_count + actual_val_count - 1]
            val_df = sorted_df.loc[val_start_date:val_end_date].copy(deep=True)
            
            if train_dates_count + actual_val_count < n_dates:
                test_start_date = unique_dates[train_dates_count + actual_val_count]
                test_df = sorted_df.loc[test_start_date:].copy(deep=True)
    
    train_df = sorted_df.loc[:train_end_date].copy(deep=True)

    # Log the size of each created split for auditability.
    logging.info(
        f"Split {n_samples} samples -> "
        f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
    )

    # Return the dictionary of data splits.
    return {'training': train_df, 'validation': val_df, 'testing': test_df}


def create_regime_data_subsets(
    df_regimes: pd.DataFrame,
    split_ratios: Dict[str, float]
) -> DataSplits:
    """
    Orchestrates the splitting of the main DataFrame into 12 subsets.

    This function iterates through each unique regime found in the data,
    isolates the data for that regime, and then applies the chronological
    splitting logic to generate train, validation, and test sets.

    Args:
        df_regimes: The DataFrame after regime labels have been assigned.
        split_ratios: A dictionary specifying the split ratios.

    Returns:
        A nested dictionary of the structure:
        {regime_name: {'training': df, 'validation': df, 'testing': df}}
    """
    # --- Input Validation ---
    if 'regime' not in df_regimes.columns:
        raise ValueError("Input DataFrame must contain a 'regime' column.")

    # Get the list of unique regimes to process.
    regimes = df_regimes['regime'].unique()

    # Initialize the nested dictionary to hold all 12 data subsets.
    all_splits: DataSplits = {}

    # --- Iterate and Split Each Regime ---
    for regime_name in regimes:
        logging.info(f"--- Processing and splitting regime: {regime_name} ---")
        # Isolate the DataFrame for the current regime.
        regime_specific_df = df_regimes[df_regimes['regime'] == regime_name]

        # Delegate the actual splitting to the specialized function.
        regime_splits = perform_chronological_split(regime_specific_df, split_ratios)

        # Store the resulting splits in the main dictionary.
        all_splits[regime_name] = regime_splits

    return all_splits


def validate_split_quality(
    data_splits: DataSplits
) -> Tuple[bool, List[str]]:
    """
    Performs a comprehensive quality audit on the generated data splits.

    This is a critical validation step to ensure the integrity of the
    experimental setup. It verifies:
    1.  Absolute temporal separation between train/val/test sets within each regime.
    2.  No new tickers appear in validation or test sets that were not in the
        training set of the same regime.
    3.  Each split is non-empty.

    Args:
        data_splits: The nested dictionary of data splits.

    Returns:
        A tuple containing:
        - A boolean, True if all quality checks pass, False otherwise.
        - A list of strings, containing detailed descriptions of any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # Iterate through each regime and its corresponding splits.
    for regime_name, splits in data_splits.items():
        train_df = splits['training']
        val_df = splits['validation']
        test_df = splits['testing']

        # --- Step 1: Check for Empty Splits ---
        if train_df.empty:
            errors.append(f"Regime '{regime_name}': Training set is empty.")
        if val_df.empty:
            # A warning is more appropriate for val/test as they can be small.
            logging.warning(f"Regime '{regime_name}': Validation set is empty.")
        if test_df.empty:
            logging.warning(f"Regime '{regime_name}': Test set is empty.")
        # If training set is empty, further checks are meaningless.
        if train_df.empty: continue

        # --- Step 2: Validate Temporal Separation (No Lookahead Bias) ---
        # Get the last date in training and first date in validation.
        last_train_date = train_df.index.get_level_values('date').max()

        if not val_df.empty:
            first_val_date = val_df.index.get_level_values('date').min()
            # The last training day must be strictly before the first validation day.
            if not last_train_date < first_val_date:
                errors.append(
                    f"Regime '{regime_name}': Temporal overlap detected between "
                    f"training (ends {last_train_date.date()}) and validation "
                    f"(starts {first_val_date.date()})."
                )

        if not val_df.empty and not test_df.empty:
            last_val_date = val_df.index.get_level_values('date').max()
            first_test_date = test_df.index.get_level_values('date').min()
            # The last validation day must be strictly before the first test day.
            if not last_val_date < first_test_date:
                errors.append(
                    f"Regime '{regime_name}': Temporal overlap detected between "
                    f"validation (ends {last_val_date.date()}) and test "
                    f"(starts {first_test_date.date()})."
                )

        # --- Step 3: Validate Ticker Representation ---
        # A model should not be evaluated on tickers it has never seen.
        train_tickers = set(train_df.index.get_level_values('ticker').unique())

        if not val_df.empty:
            val_tickers = set(val_df.index.get_level_values('ticker').unique())
            # Check for tickers in validation that are not in training.
            unseen_in_val = val_tickers - train_tickers
            if unseen_in_val:
                errors.append(
                    f"Regime '{regime_name}': Unseen tickers found in validation set: "
                    f"{unseen_in_val}."
                )

        if not test_df.empty:
            test_tickers = set(test_df.index.get_level_values('ticker').unique())
            # Check for tickers in test that are not in training.
            unseen_in_test = test_tickers - train_tickers
            if unseen_in_test:
                errors.append(
                    f"Regime '{regime_name}': Unseen tickers found in test set: "
                    f"{unseen_in_test}."
                )

    # --- Final Validation Result ---
    is_valid = not errors
    return is_valid, errors


def run_chronological_splitting_suite(
    df_regimes: pd.DataFrame,
    study_config: Dict[str, Any]
) -> DataSplits:
    """
    Orchestrates the full chronological data splitting and validation pipeline.

    This function executes the complete workflow for Task 5. It takes the
    regime-partitioned DataFrame, splits it into 12 train/val/test subsets,
    performs a rigorous quality audit on the splits, and returns the final
    structured data.

    Args:
        df_regimes: The DataFrame after regime labels have been assigned.
        study_config: The complete study configuration dictionary.

    Returns:
        A nested dictionary containing the 12 validated data subsets.

    Raises:
        ValueError: If the post-splitting validation fails.
    """
    logging.info("--- Running Task 5: Chronological Data Splitting Suite ---")

    # Retrieve split ratios from the configuration.
    split_ratios = study_config['experimental_design']['data_split_ratios']

    # --- Step 1 & 2: Create Regime-Specific Data Subsets ---
    logging.info("\nStep 1 & 2: Creating 12 chronological data subsets (4 regimes x 3 splits)...")
    data_splits = create_regime_data_subsets(df_regimes, split_ratios)
    logging.info("Data splitting complete.")

    # --- Step 3: Validate Split Quality ---
    logging.info("\nStep 3: Validating split quality (temporal separation, ticker consistency)...")
    is_valid, errors = validate_split_quality(data_splits)

    # Check the validation outcome.
    if not is_valid:
        # If validation fails, construct a detailed error report and raise an exception.
        error_report = "\n".join([f"- {error}" for error in errors])
        raise ValueError(f"Data split quality validation failed:\n{error_report}")
    else:
        logging.info("Data split quality validation PASSED.")

    # --- Final Output ---
    logging.info("\n>>> Chronological data splitting suite completed successfully. <<<")
    # Return the final, validated data splits.
    return data_splits


