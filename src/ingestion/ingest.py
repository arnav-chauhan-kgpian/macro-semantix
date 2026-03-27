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


# Task 1: Configuration Parameter Validation

def validate_regime_definitions(
    regime_definitions: List[Dict[str, str]]
) -> Tuple[bool, List[str]]:
    """
    Validates the temporal consistency of regime definitions.

    This function performs a series of rigorous checks on the provided regime
    definitions to ensure they are temporally coherent and correctly specified.
    It verifies:
    1.  Each regime dictionary contains the required 'start_date' and 'end_date' keys.
    2.  All date strings are in the valid ISO 8601 format ('YYYY-MM-DD').
    3.  Regimes are chronologically ordered and do not overlap. The end date of
        one regime must be strictly before the start date of the next.

    Args:
        regime_definitions: A list of dictionaries, where each dictionary
                            defines a regime with 'regime_name', 'start_date',
                            and 'end_date'.

    Returns:
        A tuple containing:
        - A boolean indicating if all validation checks passed (True) or not (False).
        - A list of strings describing any validation errors that were found.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Input Structure and Type Validation ---
    # Ensure the input is a non-empty list.
    if not isinstance(regime_definitions, list) or not regime_definitions:
        # If the structure is invalid, return immediately.
        return False, ["'regime_definitions' must be a non-empty list."]

    # --- DataFrame Transformation for Vectorized Validation ---
    try:
        # Convert the list of dictionaries into a pandas DataFrame for efficient processing.
        regimes_df = pd.DataFrame(regime_definitions)

        # Check for the presence of required columns.
        required_cols = {'regime_name', 'start_date', 'end_date'}
        if not required_cols.issubset(regimes_df.columns):
            # Identify and report missing columns.
            missing = required_cols - set(regimes_df.columns)
            errors.append(f"Missing required keys in regime definitions: {missing}")
            # Return immediately as further checks are not possible.
            return False, errors

        # --- Step 1: Validate Date Format and Convert to Timestamp ---
        # Attempt to convert date strings to timezone-aware (UTC) timestamps.
        # Using a strict format and raising errors ensures format compliance.
        regimes_df['start_date'] = pd.to_datetime(
            regimes_df['start_date'], format='%Y-%m-%d', errors='raise', utc=True
        )
        regimes_df['end_date'] = pd.to_datetime(
            regimes_df['end_date'], format='%Y-%m-%d', errors='raise', utc=True
        )

    # Catch errors from DataFrame creation or date conversion.
    except (ValueError, TypeError, KeyError) as e:
        # Report specific parsing or structural errors.
        errors.append(f"Invalid date format or structure in regime definitions: {e}")
        return False, errors

    # --- Step 2: Validate Chronological Order within each Regime ---
    # Ensure that for every regime, the start_date is before the end_date.
    invalid_intervals = regimes_df[regimes_df['start_date'] >= regimes_df['end_date']]
    # Check if any such invalid intervals exist.
    if not invalid_intervals.empty:
        # Report each regime where the start date is not before the end date.
        for _, row in invalid_intervals.iterrows():
            errors.append(
                f"In regime '{row['regime_name']}', start_date "
                f"({row['start_date'].date()}) must be before end_date "
                f"({row['end_date'].date()})."
            )

    # --- Step 3: Validate Chronological Order and Non-Overlap between Regimes ---
    # Sort the DataFrame by start_date to ensure regimes are in chronological order.
    regimes_df = regimes_df.sort_values(by='start_date').reset_index(drop=True)

    # Check for temporal overlaps between consecutive regimes.
    # The end date of regime `i` must be strictly less than the start date of regime `i+1`.
    # We use `shift(-1)` to get the start date of the next regime for comparison.
    next_start_dates = regimes_df['start_date'].shift(-1)

    # Identify overlaps where the current end date is on or after the next start date.
    # The last regime will have a NaT for `next_start_dates`, so we exclude it.
    overlaps = regimes_df[regimes_df['end_date'] >= next_start_dates]

    # Check if any overlaps were found.
    if not overlaps.empty:
        # Report each detected overlap for clear debugging.
        for index, row in overlaps.iterrows():
            # Get the name of the next regime that is causing the overlap.
            next_regime_name = regimes_df.loc[index + 1, 'regime_name']
            errors.append(
                f"Overlap detected: Regime '{row['regime_name']}' "
                f"(ends {row['end_date'].date()}) overlaps with or touches "
                f"regime '{next_regime_name}' "
                f"(starts {next_start_dates.loc[index].date()})."
            )

    # --- Final Validation Result ---
    # The validation is successful if and only if the errors list is empty.
    is_valid = not errors
    # Return the overall validity status and the list of detailed errors.
    return is_valid, errors


def validate_data_split_ratios(
    data_split_ratios: Dict[str, float]
) -> Tuple[bool, List[str]]:
    """
    Validates the mathematical consistency of data split ratios.

    This function ensures that the data split ratios for training, validation,
    and testing are mathematically sound. It verifies:
    1.  The dictionary contains exactly 'training', 'validation', and 'testing' keys.
    2.  All ratio values are numeric (float or int).
    3.  Each ratio is strictly greater than 0 and less than 1.
    4.  The sum of the ratios is equal to 1.0, within a small tolerance
        to account for floating-point arithmetic inaccuracies.

    Args:
        data_split_ratios: A dictionary containing the split ratios, e.g.,
                           {'training': 0.6, 'validation': 0.2, 'testing': 0.2}.

    Returns:
        A tuple containing:
        - A boolean indicating if all validation checks passed (True) or not (False).
        - A list of strings describing any validation errors that were found.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Input Structure and Type Validation ---
    # Define the expected keys for the dictionary.
    expected_keys = {'training', 'validation', 'testing'}
    # Check if the provided keys match the expected keys.
    if set(data_split_ratios.keys()) != expected_keys:
        # Report any discrepancy in keys.
        errors.append(f"data_split_ratios must contain exactly these keys: {expected_keys}")
        # Return immediately as further checks are invalid.
        return False, errors

    # --- Step 1: Validate Individual Ratio Properties ---
    # Iterate through each split type and its corresponding ratio.
    for split_name, ratio in data_split_ratios.items():
        # Check if the ratio is a valid number (int or float).
        if not isinstance(ratio, (int, float)):
            # Report a type error if the ratio is not numeric.
            errors.append(f"Ratio for '{split_name}' must be a number, but got {type(ratio)}.")
            # Continue to the next item to check all ratios.
            continue

        # Check if the ratio is within the valid range (0, 1).
        if not (0 < ratio < 1):
            # Report an error if the ratio is outside the valid bounds.
            errors.append(
                f"Ratio for '{split_name}' must be between 0 and 1 (exclusive), but got {ratio}."
            )

    # If there were errors with individual ratios, return now.
    if errors:
        return False, errors

    # --- Step 2: Validate the Sum of Ratios ---
    # Calculate the sum of all ratio values.
    total_ratio = sum(data_split_ratios.values())

    # Use numpy.isclose for robust floating-point comparison.
    # This checks if `total_ratio` is approximately equal to 1.0.
    # Equation: |total_ratio - 1.0| <= atol + rtol * |1.0|
    if not np.isclose(total_ratio, 1.0, atol=1e-9):
        # Report an error if the sum is not 1.0.
        errors.append(
            f"The sum of data split ratios must be 1.0, but it is {total_ratio}."
        )

    # --- Final Validation Result ---
    # The validation is successful if and only if the errors list is empty.
    is_valid = not errors
    # Return the overall validity status and the list of detailed errors.
    return is_valid, errors


def validate_feature_engineering_config(
    feature_config: Dict[str, Any],
    model_arch_config: Dict[str, Any]
) -> Tuple[bool, List[str]]:
    """
    Validates the feature engineering and related model parameters.

    This function checks the integrity of the feature engineering configuration.
    It verifies:
    1.  TF-IDF `max_features` is a positive integer.
    2.  The sentence-transformer model identifier is valid and the model can be
        loaded from HuggingFace Hub.
    3.  The configured `embedding_dimension` matches the actual output dimension
        of the loaded sentence-transformer model.
    4.  The `input_size` for the `feature_transformer` architecture correctly
        matches the sum of TF-IDF features and embedding dimensions.

    Args:
        feature_config: The 'feature_engineering' section of the study config.
        model_arch_config: The 'architectures' section of the model training config.

    Returns:
        A tuple containing:
        - A boolean indicating if all validation checks passed (True) or not (False).
        - A list of strings describing any validation errors that were found.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Step 1: Validate TF-IDF Configuration ---
    try:
        # Retrieve the max_features parameter for TF-IDF.
        max_features = feature_config['tfidf']['max_features']
        # Check if it's an integer and is positive.
        if not isinstance(max_features, int) or max_features <= 0:
            # Report an error if the validation fails.
            errors.append(f"'tfidf.max_features' must be a positive integer, but got {max_features}.")
    # Catch errors if the keys are missing in the config dictionary.
    except KeyError:
        errors.append("Missing 'tfidf' or 'max_features' configuration.")
    except TypeError:
        errors.append("'tfidf' configuration is not correctly structured.")

    # --- Step 2: Validate Sentence Embedding Configuration ---
    try:
        # Retrieve sentence embedding parameters.
        model_id = feature_config['sentence_embeddings']['model_identifier']
        config_dim = feature_config['sentence_embeddings']['embedding_dimension']

        # --- Sub-step 2a: Validate Model Accessibility ---
        try:
            # Attempt to load the sentence transformer model. This is the definitive
            # test of whether the model identifier is valid and accessible.
            logging.info(f"Attempting to load sentence transformer model: '{model_id}'...")
            model = SentenceTransformer(model_id)
            logging.info("Model loaded successfully.")

            # --- Sub-step 2b: Validate Embedding Dimension ---
            # Get the actual embedding dimension from the loaded model.
            actual_dim = model.get_sentence_embedding_dimension()
            # Check if the configured dimension matches the actual dimension.
            if actual_dim != config_dim:
                errors.append(
                    f"Configured 'embedding_dimension' ({config_dim}) does not match "
                    f"the actual dimension of model '{model_id}' ({actual_dim})."
                )
        # Catch exceptions related to model loading (e.g., not found, network error).
        except Exception as e:
            errors.append(
                f"Failed to load sentence transformer model '{model_id}'. "
                f"Check model identifier and network connection. Error: {e}"
            )
            # Set actual_dim to None as it couldn't be determined.
            actual_dim = None

    # Catch errors if the keys are missing in the config dictionary.
    except KeyError:
        errors.append("Missing 'sentence_embeddings' configuration.")
    except TypeError:
        errors.append("'sentence_embeddings' configuration is not correctly structured.")

    # --- Step 3: Cross-Validate Feature Transformer Input Size ---
    try:
        # Retrieve the configured input size for the feature-enhanced transformer.
        feature_transformer_input_size = model_arch_config['feature_transformer']['input_size']

        # This check can only be performed if previous steps were successful.
        if 'max_features' in locals() and 'actual_dim' in locals() and actual_dim is not None:
            # Calculate the expected input size from the sum of feature dimensions.
            expected_input_size = max_features + actual_dim
            # Compare the expected size with the configured size.
            if feature_transformer_input_size != expected_input_size:
                errors.append(
                    f"'feature_transformer.input_size' is configured as "
                    f"{feature_transformer_input_size}, but the expected sum of "
                    f"TF-IDF features ({max_features}) and embedding dimension "
                    f"({actual_dim}) is {expected_input_size}."
                )
    # Catch errors if the keys are missing in the config dictionary.
    except KeyError:
        errors.append("Missing 'feature_transformer' or 'input_size' configuration.")
    except TypeError:
        errors.append("'feature_transformer' configuration is not correctly structured.")

    # --- Final Validation Result ---
    # The validation is successful if and only if the errors list is empty.
    is_valid = not errors
    # Return the overall validity status and the list of detailed errors.
    return is_valid, errors


def run_config_validation_suite(
    study_config: Dict[str, Any]
) -> None:
    """
    Executes the full suite of configuration validation checks.

    This orchestrator function runs all validation steps for Task 1 and
    provides a consolidated report of the outcome. It is the main entry
    point for validating the entire study configuration dictionary.

    Args:
        study_config: The complete study configuration dictionary.

    Raises:
        ValueError: If any of the validation checks fail, this exception is
                    raised with a detailed report of all errors.
    """
    # Initialize a list to aggregate all errors from the validation suite.
    all_errors = []

    # --- Execute Task 1, Step 1 ---
    logging.info("--- Running Task 1, Step 1: Regime Definition Validation ---")
    # Validate the temporal consistency of regime definitions.
    regime_valid, regime_errors = validate_regime_definitions(
        study_config['experimental_design']['regime_definitions']
    )
    # Check if the validation passed.
    if not regime_valid:
        # If not, add the errors to the master list.
        all_errors.extend(regime_errors)
        logging.error("Regime definition validation FAILED.")
    else:
        # Log success if validation passed.
        logging.info("Regime definition validation PASSED.")

    # --- Execute Task 1, Step 2 ---
    logging.info("\n--- Running Task 1, Step 2: Data Split Ratio Validation ---")
    # Validate the mathematical consistency of data split ratios.
    split_valid, split_errors = validate_data_split_ratios(
        study_config['experimental_design']['data_split_ratios']
    )
    # Check if the validation passed.
    if not split_valid:
        # If not, add the errors to the master list.
        all_errors.extend(split_errors)
        logging.error("Data split ratio validation FAILED.")
    else:
        # Log success if validation passed.
        logging.info("Data split ratio validation PASSED.")

    # --- Execute Task 1, Step 3 ---
    logging.info("\n--- Running Task 1, Step 3: Feature Engineering Config Validation ---")
    # Validate the feature engineering parameters and their cross-dependencies.
    feature_valid, feature_errors = validate_feature_engineering_config(
        study_config['feature_engineering'],
        study_config['model_training']['architectures']
    )
    # Check if the validation passed.
    if not feature_valid:
        # If not, add the errors to the master list.
        all_errors.extend(feature_errors)
        logging.error("Feature engineering config validation FAILED.")
    else:
        # Log success if validation passed.
        logging.info("Feature engineering config validation PASSED.")

    # --- Final Report ---
    # Check if any errors were collected during the entire suite.
    if all_errors:
        # If there are errors, format them into a single report.
        error_report = "\n".join([f"- {error}" for error in all_errors])
        # Raise a ValueError with the consolidated report.
        raise ValueError(f"Configuration validation failed with the following errors:\n{error_report}")
    else:
        # If no errors were found, log the overall success.
        logging.info("\n>>> All configuration parameters validated successfully. <<<")


# Task 2: DataFrame Structure and Index Validation

def validate_multi_index_integrity(
    df: pd.DataFrame
) -> Tuple[bool, List[str]]:
    """
    Validates the structural integrity of the DataFrame's MultiIndex.

    This function performs a rigorous, production-grade validation of the
    DataFrame's index to ensure it conforms to the expected panel data
    structure: a 3-level MultiIndex of ('date', 'ticker', 'sector').
    It verifies:
    1.  The index is a MultiIndex with exactly three levels.
    2.  The names of the levels are exactly ['date', 'ticker', 'sector'].
    3.  The data types of the levels are correct: DatetimeIndex for 'date',
        and string/object for 'ticker' and 'sector'.
    4.  The index is unique, ensuring no duplicate (date, ticker, sector) entries.
    5.  The index is monotonically increasing, which is critical for correct
        time-series operations and preventing lookahead bias.

    Args:
        df: The pandas DataFrame to be validated.

    Returns:
        A tuple containing:
        - A boolean, True if the index is valid, False otherwise.
        - A list of strings, containing detailed descriptions of any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Step 1: Validate MultiIndex Presence and Level Count ---
    # Check if the index is an instance of pandas MultiIndex.
    if not isinstance(df.index, pd.MultiIndex):
        # If not, this is a fundamental structural failure.
        errors.append("DataFrame index is not a MultiIndex.")
        # Return immediately as subsequent checks are invalid.
        return False, errors

    # Check if the number of levels in the MultiIndex is exactly 3.
    if df.index.nlevels != 3:
        # Report the actual number of levels found.
        errors.append(
            f"Expected 3 index levels, but found {df.index.nlevels}."
        )
        # Return immediately.
        return False, errors

    # --- Step 2: Validate Index Level Names ---
    # Define the exact, ordered list of expected index level names.
    expected_names = ['date', 'ticker', 'sector']
    # Compare the actual names with the expected names.
    if list(df.index.names) != expected_names:
        # Report the discrepancy.
        errors.append(
            f"Expected index names {expected_names}, but found {list(df.index.names)}."
        )

    # --- Step 3: Validate Index Level Data Types ---
    # Check if the first level ('date') is a DatetimeIndex.
    if not isinstance(df.index.levels[0], pd.DatetimeIndex):
        errors.append(
            f"Expected index level 0 ('date') to be a DatetimeIndex, "
            f"but found {type(df.index.levels[0])}."
        )

    # Check if the second level ('ticker') has a string/object dtype.
    if not pd.api.types.is_string_dtype(df.index.levels[1]):
        errors.append(
            f"Expected index level 1 ('ticker') to have a string dtype, "
            f"but found {df.index.levels[1].dtype}."
        )

    # Check if the third level ('sector') has a string/object dtype.
    if not pd.api.types.is_string_dtype(df.index.levels[2]):
        errors.append(
            f"Expected index level 2 ('sector') to have a string dtype, "
            f"but found {df.index.levels[2].dtype}."
        )

    # --- Step 4: Validate Index Uniqueness ---
    # The `is_unique` property provides a highly optimized check for duplicates.
    if not df.index.is_unique:
        # Report that duplicate index entries exist.
        errors.append("Duplicate entries found in the MultiIndex. Index must be unique.")

    # --- Step 5: Validate Index Sorting ---
    # The `is_monotonic_increasing` property checks if the index is sorted.
    # This is crucial for time-series integrity.
    if not df.index.is_monotonic_increasing:
        # Report the sorting failure and suggest a remedy.
        errors.append(
            "Index is not monotonically increasing. Please sort the DataFrame "
            "using `df.sort_index(inplace=True)` before proceeding."
        )

    # --- Final Validation Result ---
    # The validation is successful if and only if the errors list is empty.
    is_valid = not errors
    # Return the overall validity status and the list of detailed errors.
    return is_valid, errors


def validate_column_schema(
    df: pd.DataFrame
) -> Tuple[bool, List[str]]:
    """
    Validates the DataFrame's column schema, data types, and basic data integrity.

    This function ensures the DataFrame has the exact required columns and that
    each column conforms to its specified data type. It also performs a crucial
    integrity check for financial data: ensuring all price and volume figures
    are positive, as negative values are nonsensical and indicate data corruption.

    It verifies:
    1.  The set of column names exactly matches the expected schema.
    2.  Each column has the correct, precise data type (e.g., float64, int64).
    3.  All values in numeric price and volume columns are strictly positive.

    Args:
        df: The pandas DataFrame to be validated.

    Returns:
        A tuple containing:
        - A boolean, True if the schema is valid, False otherwise.
        - A list of strings, containing detailed descriptions of any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # --- Step 1: Validate Column Presence and Names ---
    # Define the exact set of expected column names. Using a set is robust to order.
    expected_columns: Set[str] = {
        'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume',
        'aggregated_text', 'target_return'
    }
    # Compare the set of actual columns to the expected set.
    if set(df.columns) != expected_columns:
        # Report missing and/or unexpected columns for precise debugging.
        missing = expected_columns - set(df.columns)
        extra = set(df.columns) - expected_columns
        if missing:
            errors.append(f"Missing required columns: {sorted(list(missing))}")
        if extra:
            errors.append(f"Found unexpected columns: {sorted(list(extra))}")
        # Return immediately if the column set is wrong.
        return False, errors

    # --- Step 2: Validate Column Data Types ---
    # Define the precise expected data type for each column.
    expected_dtypes: Dict[str, np.dtype] = {
        'Open': np.dtype('float64'),
        'High': np.dtype('float64'),
        'Low': np.dtype('float64'),
        'Close': np.dtype('float64'),
        'Adj Close': np.dtype('float64'),
        'Volume': np.dtype('int64'),
        'aggregated_text': np.dtype('object'),
        'target_return': np.dtype('float64')
    }
    # Iterate through the expected dtypes and compare with the actual dtypes.
    for col, expected_dtype in expected_dtypes.items():
        # Check for exact dtype match.
        if df[col].dtype != expected_dtype:
            errors.append(
                f"Column '{col}' has incorrect dtype. Expected {expected_dtype}, "
                f"but found {df[col].dtype}."
            )

    # --- Step 3: Validate Data Integrity (Positivity of Numeric Columns) ---
    # Define the columns that must contain only positive values.
    positive_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']
    # Perform a highly efficient, vectorized check for non-positive values.
    # This check ignores NaNs, which are handled separately.
    non_positive_mask = (df[positive_cols] <= 0)
    # Check if any non-positive values were found in any of these columns.
    if non_positive_mask.any().any():
        # Identify which columns contain non-positive values.
        cols_with_issues = non_positive_mask.any()[non_positive_mask.any()].index.tolist()
        errors.append(
            f"Non-positive values found in the following columns which should "
            f"be strictly positive: {cols_with_issues}."
        )

    # --- Final Validation Result ---
    # The validation is successful if and only if the errors list is empty.
    is_valid = not errors
    # Return the overall validity status and the list of detailed errors.
    return is_valid, errors


def validate_target_return_construction(
    df: pd.DataFrame
) -> Tuple[bool, List[str]]:
    """
    Validates the temporal alignment and construction of the 'target_return'.

    This function provides a critical check against lookahead bias by verifying
    that the `target_return` for day `t` is correctly calculated using the
    `Adj Close` prices of day `t` and day `t+1`. It performs this check on a
    per-ticker basis to respect the time-series nature of the data.

    It verifies:
    1.  The `target_return` value at each row mathematically corresponds to the
        percentage change in `Adj Close` from the current day to the next.
    2.  The last observation for each ticker has a `NaN` `target_return`, as
        its future return cannot be known.

    Args:
        df: The pandas DataFrame to be validated. Must have a sorted MultiIndex.

    Returns:
        A tuple containing:
        - A boolean, True if the target construction is valid, False otherwise.
        - A list of strings, containing tickers for which validation failed.
    """
    # Initialize a list to collect tickers with validation failures.
    failed_tickers = []

    # --- Input Validation ---
    # Ensure the DataFrame is not empty and has the required columns.
    if df.empty or 'Adj Close' not in df.columns or 'target_return' not in df.columns:
        return False, ["Input DataFrame is empty or missing required columns."]

    # --- Step 1: Re-calculate the Target Return in a Vectorized, Grouped Manner ---
    # Group by the 'ticker' level of the index to perform calculations per security.
    # This is essential to prevent data leakage across securities.
    # Equation: target_return[t] = (Adj_Close[t+1] - Adj_Close[t]) / Adj_Close[t] * 100
    # Calculate percentage change within the group, then shift within the group.
    # We must explicitly group the shift operation, otherwise a global shift
    # on a date-sorted DataFrame will leak data between tickers!
    pct_changes = df.groupby(level='ticker')['Adj Close'].pct_change(1)
    recalculated_return = pct_changes.groupby(level='ticker').shift(-1) * 100

    # --- Step 2: Compare Recalculated Return with Existing Target ---
    # Use `numpy.isclose` for a robust floating-point comparison.
    # `equal_nan=True` is critical, as we expect NaNs to match at the end of each series.
    is_correct = np.isclose(
        df['target_return'],
        recalculated_return,
        atol=1e-9,
        equal_nan=True
    )

    # --- Step 3: Identify Tickers with Mismatches ---
    # If not all values are correct, identify the specific tickers that failed.
    if not is_correct.all():
        # Find the rows where the comparison failed.
        mismatch_df = df[~is_correct]
        # Get the unique tickers from these mismatched rows.
        failed_tickers = mismatch_df.index.get_level_values('ticker').unique().tolist()

    # --- Final Validation Result ---
    # The validation is successful if and only if no tickers failed.
    is_valid = not failed_tickers
    # Return the overall validity status and the list of failed tickers.
    return is_valid, failed_tickers


def run_dataframe_validation_suite(
    df: pd.DataFrame
) -> None:
    """
    Executes the full suite of DataFrame validation checks for Task 2.

    This orchestrator function runs all validation steps for the input DataFrame
    and provides a consolidated report. It is the main entry point for
    validating the data structure before any processing.

    Args:
        df: The complete input pandas DataFrame.

    Raises:
        ValueError: If any of the validation checks fail, this exception is
                    raised with a detailed report of all errors.
    """
    # Initialize a list to aggregate all errors from the validation suite.
    all_errors = []

    # --- Execute Task 2, Step 1 ---
    logging.info("--- Running Task 2, Step 1: Multi-Index Integrity Validation ---")
    index_valid, index_errors = validate_multi_index_integrity(df)
    if not index_valid:
        all_errors.extend(index_errors)
        logging.error("Multi-Index integrity validation FAILED.")
    else:
        logging.info("Multi-Index integrity validation PASSED.")

    # --- Execute Task 2, Step 2 ---
    logging.info("\n--- Running Task 2, Step 2: Column Schema Validation ---")
    schema_valid, schema_errors = validate_column_schema(df)
    if not schema_valid:
        all_errors.extend(schema_errors)
        logging.error("Column schema validation FAILED.")
    else:
        logging.info("Column schema validation PASSED.")

    # --- Execute Task 2, Step 3 ---
    # This check is only meaningful if the index is sorted correctly.
    if index_valid and 'Index is not monotonically increasing' not in str(index_errors):
        logging.info("\n--- Running Task 2, Step 3: Target Return Construction Validation ---")
        target_valid, target_errors = validate_target_return_construction(df)
        if not target_valid:
            # Format the error message for failed tickers.
            error_msg = f"Target return construction is incorrect for tickers: {target_errors}"
            all_errors.append(error_msg)
            logging.error("Target return construction validation FAILED.")
        else:
            logging.info("Target return construction validation PASSED.")
    else:
        # Skip this check if the index is not sorted, as it would be invalid.
        logging.warning(
            "\n--- SKIPPING Task 2, Step 3: Target Return Construction Validation --- "
            "Reason: Index is not valid or not sorted."
        )

    # --- Final Report ---
    # Check if any errors were collected during the entire suite.
    if all_errors:
        # Format them into a single, readable report.
        error_report = "\n".join([f"- {error}" for error in all_errors])
        # Raise a ValueError with the consolidated report.
        raise ValueError(f"DataFrame validation failed with the following errors:\n{error_report}")
    else:
        # If no errors were found, log the overall success.
        logging.info("\n>>> All DataFrame structure and integrity checks passed successfully. <<<")


# Task 3: Data Quality Assessment and Cleansing

def assess_missing_data(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generates a detailed report on missing and empty data patterns.

    This function provides a diagnostic overview of data completeness. Crucially,
    it distinguishes between truly missing values (NaN) and intentionally empty
    strings (''), which is vital for the 'aggregated_text' column where an
    empty string signifies a day with no news, a meaningful data point.

    Args:
        df: The input pandas DataFrame to assess.

    Returns:
        A pandas DataFrame summarizing the missing data statistics for each column,
        including counts and percentages of NaN values and empty strings.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # --- Step 1: Calculate NaN Statistics ---
    # Calculate the number of NaN values in each column.
    nan_counts = df.isnull().sum()
    # Calculate the percentage of NaN values.
    nan_percentages = (nan_counts / len(df)) * 100

    # --- Step 2: Calculate Empty String Statistics ---
    # Initialize a series for empty string counts with zeros.
    empty_string_counts = pd.Series(0, index=df.columns, dtype=int)
    # Iterate through columns with object dtype to check for empty strings.
    for col in df.select_dtypes(include=['object']).columns:
        # This vectorized operation is highly efficient.
        empty_string_counts[col] = (df[col] == '').sum()
    # Calculate the percentage of empty strings.
    empty_string_percentages = (empty_string_counts / len(df)) * 100

    # --- Step 3: Assemble the Report ---
    # Create a DataFrame from the calculated statistics.
    report = pd.DataFrame({
        'nan_count': nan_counts,
        'nan_percentage': nan_percentages,
        'empty_string_count': empty_string_counts,
        'empty_string_percentage': empty_string_percentages
    })
    # Return the comprehensive report.
    return report


def validate_financial_data_consistency(
    df: pd.DataFrame,
    return_threshold: float = 50.0
) -> Dict[str, pd.Series]:
    """
    Performs consistency checks specific to financial market data.

    This function validates the integrity of financial data by checking for
    logical impossibilities, such as incorrect price relationships or extreme,
    likely erroneous, daily returns.

    It validates:
    1.  OHLC consistency: Low <= {Open, Close} <= High for each row.
    2.  Unrealistic returns: Flags any daily adjusted close returns exceeding a
        specified percentage threshold (e.g., +/- 50%).

    Args:
        df: The input DataFrame with a valid MultiIndex.
        return_threshold: The percentage threshold to define an unrealistic
                          daily return. Defaults to 50.0.

    Returns:
        A dictionary where keys are validation check names and values are
        boolean pandas Series. A `True` value in a series indicates the
        corresponding row passed that specific check.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    required_cols = {'Open', 'High', 'Low', 'Close', 'Adj Close'}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"DataFrame is missing required financial columns: {required_cols - set(df.columns)}")

    # --- Step 1: Validate OHLC (Open, High, Low, Close) Relationships ---
    # This vectorized boolean mask efficiently checks all rows at once.
    # A row is valid if all conditions are met.
    ohlc_valid_mask = (df['Low'] <= df['Open']) & \
                      (df['Low'] <= df['Close']) & \
                      (df['High'] >= df['Open']) & \
                      (df['High'] >= df['Close'])

    # --- Step 2: Validate for Unrealistic Returns ---
    # Calculate daily returns per ticker to avoid data leakage.
    # This is the only methodologically sound way to compute returns in panel data.
    daily_returns = df.groupby(level='ticker')['Adj Close'].pct_change() * 100
    # Create a mask where `True` indicates a realistic return.
    # The check `daily_returns.abs() <= return_threshold` identifies valid returns.
    # We must fill NaNs (first day of each ticker) with True as they are not "unrealistic".
    realistic_return_mask = (daily_returns.abs() <= return_threshold).fillna(True)

    # --- Step 3: Assemble and Return Results ---
    # Return a dictionary of boolean masks for detailed, row-level reporting.
    return {
        'ohlc_valid': ohlc_valid_mask,
        'realistic_return': realistic_return_mask
    }


def clean_and_standardize_text_data(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Cleans and standardizes the 'aggregated_text' column.

    This function performs essential text cleansing operations to prepare the
    data for NLP processing. It operates on a copy of the DataFrame to ensure
    the original data remains untouched (functional purity).

    The cleansing pipeline is:
    1.  Replace any `NaN` values in 'aggregated_text' with empty strings ('').
    2.  Ensure consistent UTF-8 encoding to prevent downstream errors.
    3.  Remove any null bytes ('\\x00'), which can corrupt text processing pipelines.

    Args:
        df: The input pandas DataFrame.

    Returns:
        A new pandas DataFrame with the 'aggregated_text' column cleaned.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")
    if 'aggregated_text' not in df.columns:
        raise ValueError("DataFrame is missing the 'aggregated_text' column.")

    # --- Operate on a copy to avoid side effects ---
    df_clean = df.copy()

    # --- Step 1: Handle NaN values ---
    # Replace any NaN values specifically in this column with an empty string.
    # This standardizes the representation of "no text available".
    df_clean['aggregated_text'] = df_clean['aggregated_text'].fillna('')

    # --- Step 2: Ensure Consistent UTF-8 Encoding ---
    # This two-step process robustly handles potential encoding issues.
    # It encodes to bytes (ignoring errors) and decodes back to a clean UTF-8 string.
    df_clean['aggregated_text'] = df_clean['aggregated_text'].str.encode(
        'utf-8', 'ignore'
    ).str.decode('utf-8')

    # --- Step 3: Remove Null Bytes ---
    # Null bytes (\x00) are problematic for many tools. This removes them.
    # `regex=False` ensures this is a fast, literal string replacement.
    df_clean['aggregated_text'] = df_clean['aggregated_text'].str.replace(
        '\x00', '', regex=False
    )

    # Return the cleaned DataFrame.
    return df_clean


def run_data_quality_and_cleansing_suite(
    df: pd.DataFrame,
    return_threshold: float = 50.0
) -> pd.DataFrame:
    """
    Orchestrates the full data quality assessment and cleansing pipeline.

    This function executes the complete suite of checks and cleansing operations
    from Task 3. It first generates diagnostic reports and then applies the
    necessary cleaning steps, returning a new, validated, and cleaned DataFrame.

    Args:
        df: The raw input pandas DataFrame.
        return_threshold: The percentage threshold for flagging unrealistic returns.

    Returns:
        A new, cleaned, and validated pandas DataFrame ready for the next phase.

    Raises:
        ValueError: If critical data consistency checks fail.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    logging.info("--- Running Task 3: Data Quality Assessment and Cleansing Suite ---")

    # --- Step 1: Assess Missing Data ---
    logging.info("\nStep 1: Assessing missing data patterns...")
    # Generate the missing data report.
    missing_data_report = assess_missing_data(df)
    logging.info("Missing Data Report:\n" + missing_data_report.to_string())
    # The key takeaway is understanding the data; cleansing happens in Step 3.

    # --- Step 2: Validate Financial Data Consistency ---
    logging.info("\nStep 2: Validating financial data consistency...")
    # Get the boolean masks for financial data validation.
    validation_results = validate_financial_data_consistency(df, return_threshold)

    # Aggregate any failures from the consistency checks.
    all_errors = []
    # Check for OHLC violations.
    if not validation_results['ohlc_valid'].all():
        # Count the number of rows with invalid OHLC data.
        num_invalid_ohlc = (~validation_results['ohlc_valid']).sum()
        all_errors.append(f"{num_invalid_ohlc} rows failed OHLC consistency check.")

    # Check for unrealistic returns.
    if not validation_results['realistic_return'].all():
        # Count the number of rows with unrealistic returns.
        num_unrealistic_returns = (~validation_results['realistic_return']).sum()
        # This is treated as a warning, not a fatal error, but is reported.
        logging.warning(
            f"{num_unrealistic_returns} rows have unrealistic daily returns "
            f"(> +/-{return_threshold}%)."
        )

    # If there are critical errors, raise an exception.
    if all_errors:
        error_report = "\n".join([f"- {error}" for error in all_errors])
        raise ValueError(f"Critical data consistency validation failed:\n{error_report}")
    else:
        logging.info("Financial data consistency validation PASSED.")

    # --- Step 3: Clean and Standardize Text Data ---
    logging.info("\nStep 3: Cleaning and standardizing text data...")
    # Apply the text cleaning pipeline. This returns a new, cleaned DataFrame.
    df_cleaned = clean_and_standardize_text_data(df)
    logging.info("Text data has been standardized (NaNs -> '', UTF-8, null bytes removed).")

    # --- Final Output ---
    logging.info("\n>>> Data quality assessment and cleansing suite completed successfully. <<<")
    # Return the final, cleaned DataFrame.
    return df_cleaned


