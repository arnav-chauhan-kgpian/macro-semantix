from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional, Union
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from scipy.sparse import csr_matrix
import logging
import torch

DataSplits = Dict[str, Dict[str, pd.DataFrame]]
TfidfFeatures = Dict[str, Dict[str, csr_matrix]]
EmbeddingFeatures = Dict[str, Dict[str, np.ndarray]]
CombinedFeatures = Dict[str, Dict[str, np.ndarray]]

# Task 7: TF-IDF Vectorization Implementation

def create_and_fit_tfidf_vectorizer(
    data_splits: DataSplits,
    tfidf_params: Dict[str, Any]
) -> Tuple[TfidfVectorizer, TfidfFeatures]:
    """
    Initializes, fits, and transforms text data using a TF-IDF vectorizer.

    This function implements the methodologically critical "fit on train,
    transform all" paradigm. It creates a single, unified vocabulary by
    fitting the vectorizer exclusively on the combined training data from all
    regimes. This ensures a consistent feature space across the entire
    experiment, which is paramount for valid cross-regime model comparison.

    Args:
        data_splits: The nested dictionary of data splits from Task 5.
        tfidf_params: A dictionary of parameters for the TfidfVectorizer,
                      e.g., {'max_features': 2000}.

    Returns:
        A tuple containing:
        - The single, fitted TfidfVectorizer object.
        - A nested dictionary containing the transformed sparse matrices for
          all 12 data subsets, mirroring the input structure.
    """
    # --- Input Validation ---
    if not data_splits:
        raise ValueError("data_splits dictionary cannot be empty.")
    if 'max_features' not in tfidf_params:
        raise ValueError("tfidf_params must contain 'max_features'.")

    # --- Step 1: Configure TF-IDF Vectorizer ---
    # Instantiate the vectorizer with the exact parameters from the config.
    # These parameters are derived from the LaTeX context (Section 5.1 and 7).
    vectorizer = TfidfVectorizer(
        max_features=tfidf_params.get('max_features', 2000),
        ngram_range=tfidf_params.get('ngram_range', (1, 2)),
        min_df=tfidf_params.get('min_df', 2),
        max_df=tfidf_params.get('max_df', 0.95),
        stop_words='english',
        lowercase=True,
        norm='l2',
        use_idf=True,
        smooth_idf=True,
        sublinear_tf=False
    )

    # --- Step 2: Assemble the Global Training Corpus ---
    # Concatenate the 'aggregated_text' from all training splits across all regimes.
    # This is the ONLY data the vectorizer's vocabulary will be based on.
    logging.info("Assembling global training corpus for TF-IDF fitting...")
    training_corpora = [
        splits['training']['aggregated_text']
        for regime, splits in data_splits.items()
        if not splits['training'].empty
    ]
    global_training_corpus = pd.concat(training_corpora, ignore_index=True)
    logging.info(f"Fitting TF-IDF on a corpus of {len(global_training_corpus)} training documents.")

    # --- Step 3: Fit the Vectorizer ---
    # Fit the vectorizer exclusively on the assembled training data.
    vectorizer.fit(global_training_corpus)

    # --- Step 4: Transform All 12 Data Subsets ---
    # Initialize the nested dictionary to store the output sparse matrices.
    tfidf_features: TfidfFeatures = {regime: {} for regime in data_splits}

    # Iterate through every regime and every split.
    for regime_name, splits in data_splits.items():
        for split_name, df in splits.items():
            logging.info(f"Transforming text for {regime_name} - {split_name} split...")
            # Use the already-fitted vectorizer to transform the data.
            # This ensures the same feature mapping is used everywhere.
            if not df.empty:
                # Transform the text and store the resulting sparse matrix.
                transformed_matrix = vectorizer.transform(df['aggregated_text'])
                tfidf_features[regime_name][split_name] = transformed_matrix
            else:
                # Handle empty splits by creating an empty sparse matrix with the correct shape.
                tfidf_features[regime_name][split_name] = csr_matrix(
                    (0, tfidf_params['max_features'])
                )

    return vectorizer, tfidf_features


def validate_tfidf_features(
    tfidf_features: TfidfFeatures,
    data_splits: DataSplits,
    expected_features: int
) -> Tuple[bool, List[str]]:
    """
    Performs a quality and integrity audit on the generated TF-IDF features.

    This function validates the output of the vectorization process to ensure
    that the resulting feature matrices are correctly shaped, normalized, and
    consistent with the input data.

    Args:
        tfidf_features: The nested dictionary of transformed sparse matrices.
        data_splits: The original nested dictionary of data splits.
        expected_features: The expected number of features (e.g., 2000).

    Returns:
        A tuple containing:
        - A boolean, True if all checks pass, False otherwise.
        - A list of strings detailing any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # Iterate through every generated feature matrix.
    for regime_name, splits in tfidf_features.items():
        for split_name, matrix in splits.items():
            # Get the corresponding original DataFrame for row count comparison.
            original_df = data_splits[regime_name][split_name]

            # --- Step 1: Validate Matrix Shape ---
            # Check number of rows.
            if matrix.shape[0] != len(original_df):
                errors.append(
                    f"[{regime_name}][{split_name}]: Row count mismatch. "
                    f"Expected {len(original_df)}, found {matrix.shape[0]}."
                )
            # Check number of columns (features).
            if matrix.shape[1] != expected_features:
                errors.append(
                    f"[{regime_name}][{split_name}]: Feature count mismatch. "
                    f"Expected {expected_features}, found {matrix.shape[1]}."
                )

            # Skip further checks for empty matrices.
            if matrix.shape[0] == 0:
                continue

            # --- Step 2: Validate L2 Normalization ---
            # Calculate the L2 norm for each row directly on the sparse matrix.
            # This is memory-efficient as it avoids creating a dense matrix.
            row_norms = np.sqrt(matrix.power(2).sum(axis=1))
            # Check if all norms are close to 1.0 (or 0.0 for empty documents).
            # A document with no terms from the vocabulary will have a zero vector.
            if not np.all(np.isclose(row_norms, 1.0) | np.isclose(row_norms, 0.0)):
                errors.append(
                    f"[{regime_name}][{split_name}]: L2 normalization validation failed. "
                    "Not all rows are unit vectors."
                )

            # --- Step 3: Report on Sparsity ---
            # Sparsity = 1 - (non-zero elements / total elements)
            sparsity = 1.0 - (matrix.nnz / (matrix.shape[0] * matrix.shape[1]))
            logging.info(
                f"[{regime_name}][{split_name}]: Matrix shape: {matrix.shape}, "
                f"Sparsity: {sparsity:.2%}"
            )

    is_valid = not errors
    return is_valid, errors


def run_tfidf_vectorization_suite(
    data_splits: DataSplits,
    study_config: Dict[str, Any]
) -> Tuple[TfidfVectorizer, TfidfFeatures]:
    """
    Orchestrates the full TF-IDF feature engineering and validation pipeline.

    Args:
        data_splits: The nested dictionary of data splits from Task 5.
        study_config: The complete study configuration dictionary.

    Returns:
        A tuple containing the fitted vectorizer and the dictionary of features.

    Raises:
        ValueError: If the post-vectorization validation fails.
    """
    logging.info("--- Running Task 7: TF-IDF Vectorization Suite ---")

    # Retrieve TF-IDF parameters from the configuration.
    tfidf_params = study_config['feature_engineering']['tfidf']

    # --- Step 1 & 2: Configure, Fit, and Transform ---
    logging.info("\nStep 1 & 2: Fitting a single global vectorizer and transforming all splits...")
    vectorizer, tfidf_features = create_and_fit_tfidf_vectorizer(data_splits, tfidf_params)
    logging.info(f"TF-IDF fitting and transformation complete. Vocabulary size: {len(vectorizer.vocabulary_)}")

    # --- Step 3: Validate Feature Quality ---
    logging.info("\nStep 3: Validating TF-IDF feature quality...")
    is_valid, errors = validate_tfidf_features(
        tfidf_features,
        data_splits,
        tfidf_params['max_features']
    )

    if not is_valid:
        error_report = "\n".join([f"- {error}" for error in errors])
        raise ValueError(f"TF-IDF feature validation failed:\n{error_report}")
    else:
        logging.info("TF-IDF feature validation PASSED.")

    logging.info("\n>>> TF-IDF vectorization suite completed successfully. <<<")
    return vectorizer, tfidf_features


# Task 8: Sentence Embedding Extraction

def initialize_sentence_transformer(
    model_identifier: str
) -> SentenceTransformer:
    """
    Initializes a SentenceTransformer model and moves it to the optimal device.

    This function handles the loading of a pre-trained model from the
    HuggingFace Hub, detects GPU availability, and sets the model to
    evaluation mode for deterministic inference.

    Args:
        model_identifier: The HuggingFace identifier for the model,
                          e.g., 'sentence-transformers/all-MiniLM-L6-v2'.

    Returns:
        The initialized SentenceTransformer model object.

    Raises:
        RuntimeError: If the model cannot be loaded due to network issues or
                      an invalid identifier.
    """
    # --- Step 1: Determine Optimal Computing Device ---
    # Check for CUDA-enabled GPU availability for accelerated processing.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logging.info(f"Initializing sentence transformer on device: '{device}'")

    # --- Step 2: Load the Pre-trained Model ---
    try:
        # Instantiate the model. This will download it from the Hub if not cached.
        model = SentenceTransformer(model_identifier, device=device)

        # --- Step 3: Set Model to Evaluation Mode ---
        # This is a critical step to ensure deterministic outputs by disabling
        # layers like dropout that behave differently during training.
        model.eval()

        logging.info(f"Successfully loaded model '{model_identifier}'.")
        logging.info(f"Embedding dimension: {model.get_sentence_embedding_dimension()}")

        return model

    except Exception as e:
        # Catch potential errors (e.g., network, invalid name) and raise a specific exception.
        raise RuntimeError(
            f"Failed to initialize SentenceTransformer model '{model_identifier}'. "
            f"Please check the model name and your network connection. Original error: {e}"
        )


def extract_sentence_embeddings(
    data_splits: DataSplits,
    model: SentenceTransformer,
    batch_size: int = 64
) -> EmbeddingFeatures:
    """
    Generates sentence embeddings for all text data in the data splits.

    This function uses a pre-initialized SentenceTransformer model to encode
    the 'aggregated_text' from all 12 data subsets into dense numerical vectors.
    It leverages efficient batch processing for high throughput.

    Args:
        data_splits: The nested dictionary of data splits from Task 5.
        model: The initialized SentenceTransformer model.
        batch_size: The number of sentences to process in a single batch.

    Returns:
        A nested dictionary containing the NumPy arrays of embeddings,
        mirroring the input structure.
    """
    # Initialize the nested dictionary to store the output embedding arrays.
    embedding_features: EmbeddingFeatures = {regime: {} for regime in data_splits}

    # Iterate through every regime and every split.
    for regime_name, splits in data_splits.items():
        for split_name, df in splits.items():
            logging.info(f"Generating embeddings for {regime_name} - {split_name} split...")

            # Extract the text corpus for the current split.
            corpus = df['aggregated_text'].tolist()

            if not corpus:
                # Handle empty splits by creating an empty array with the correct shape.
                embedding_dim = model.get_sentence_embedding_dimension()
                embeddings = np.empty((0, embedding_dim), dtype=np.float32)
            else:
                # --- Use model.encode for efficient, batched inference ---
                embeddings = model.encode(
                    corpus,
                    batch_size=batch_size,
                    show_progress_bar=True,  # Provides valuable user feedback.
                    convert_to_numpy=True    # Directly output as a NumPy array.
                )

            # Store the resulting embedding matrix.
            embedding_features[regime_name][split_name] = embeddings

    return embedding_features


def validate_embedding_features(
    embedding_features: EmbeddingFeatures,
    data_splits: DataSplits,
    expected_dimension: int
) -> Tuple[bool, List[str]]:
    """
    Performs a quality and integrity audit on the generated sentence embeddings.

    This function validates the output of the embedding process to ensure
    that the resulting matrices are correctly shaped, numerically stable, and
    properly normalized.

    Args:
        embedding_features: The nested dictionary of embedding matrices.
        data_splits: The original nested dictionary of data splits.
        expected_dimension: The expected embedding dimension of the model.

    Returns:
        A tuple containing:
        - A boolean, True if all checks pass, False otherwise.
        - A list of strings detailing any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # Iterate through every generated embedding matrix.
    for regime_name, splits in embedding_features.items():
        for split_name, embeddings in splits.items():
            original_df = data_splits[regime_name][split_name]

            # --- Step 1: Validate Matrix Shape ---
            if embeddings.shape[0] != len(original_df):
                errors.append(
                    f"[{regime_name}][{split_name}]: Row count mismatch. "
                    f"Expected {len(original_df)}, found {embeddings.shape[0]}."
                )
            if embeddings.shape[1] != expected_dimension and embeddings.shape[0] > 0:
                errors.append(
                    f"[{regime_name}][{split_name}]: Dimension mismatch. "
                    f"Expected {expected_dimension}, found {embeddings.shape[1]}."
                )

            # Skip further checks for empty matrices.
            if embeddings.shape[0] == 0:
                continue

            # --- Step 2: Validate Numerical Integrity ---
            if np.isnan(embeddings).any():
                errors.append(f"[{regime_name}][{split_name}]: Found NaN values in embeddings.")
            if np.isinf(embeddings).any():
                errors.append(f"[{regime_name}][{split_name}]: Found infinite values in embeddings.")

            # --- Step 3: Validate L2 Normalization ---
            # Calculate the L2 norm for each embedding vector.
            norms = np.linalg.norm(embeddings, axis=1)
            # Check if all norms are approximately equal to 1.0.
            if not np.all(np.isclose(norms, 1.0, atol=1e-6)):
                errors.append(
                    f"[{regime_name}][{split_name}]: L2 normalization validation failed. "
                    "Not all embedding vectors are unit vectors."
                )

    is_valid = not errors
    return is_valid, errors


def run_embedding_extraction_suite(
    data_splits: DataSplits,
    study_config: Dict[str, Any]
) -> EmbeddingFeatures:
    """
    Orchestrates the full sentence embedding extraction and validation pipeline.

    Args:
        data_splits: The nested dictionary of data splits from Task 5.
        study_config: The complete study configuration dictionary.

    Returns:
        A nested dictionary containing the 12 validated embedding matrices.

    Raises:
        ValueError: If the post-extraction validation fails.
    """
    logging.info("--- Running Task 8: Sentence Embedding Extraction Suite ---")

    # Retrieve embedding parameters from the configuration.
    embedding_params = study_config['feature_engineering']['sentence_embeddings']
    model_id = embedding_params['model_identifier']
    expected_dim = embedding_params['embedding_dimension']

    # --- Step 1: Initialize the Model ---
    logging.info("\nStep 1: Initializing Sentence Transformer model...")
    model = initialize_sentence_transformer(model_id)

    # --- Step 2: Extract Embeddings ---
    logging.info("\nStep 2: Extracting embeddings for all 12 data splits...")
    # A batch size of 64 is a reasonable default for models of this size.
    embedding_features = extract_sentence_embeddings(data_splits, model, batch_size=64)
    logging.info("Embedding extraction complete.")

    # --- Step 3: Validate Feature Quality ---
    logging.info("\nStep 3: Validating embedding feature quality...")
    is_valid, errors = validate_embedding_features(
        embedding_features,
        data_splits,
        expected_dim
    )

    if not is_valid:
        error_report = "\n".join([f"- {error}" for error in errors])
        raise ValueError(f"Embedding feature validation failed:\n{error_report}")
    else:
        logging.info("Embedding feature validation PASSED.")

    logging.info("\n>>> Sentence embedding extraction suite completed successfully. <<<")
    return embedding_features, model


# Task 9: Feature Concatenation and Validation

def concatenate_features(
    tfidf_features: TfidfFeatures,
    embedding_features: EmbeddingFeatures
) -> CombinedFeatures:
    """
    Concatenates sparse TF-IDF features and dense sentence embeddings.

    This function synthesizes the two feature types into a single, unified
    feature matrix for each of the 12 data subsets. It ensures mathematical
    correctness and memory efficiency.

    The concatenation follows the precise formulation:
    x_combined = [v_tfidf || e_sentence]

    Args:
        tfidf_features: Nested dictionary of TF-IDF sparse matrices.
        embedding_features: Nested dictionary of sentence embedding NumPy arrays.

    Returns:
        A new nested dictionary containing the concatenated dense feature
        matrices as NumPy arrays of dtype float32.

    Raises:
        ValueError: If there is a row count mismatch between corresponding
                    TF-IDF and embedding matrices.
        MemoryError: If converting a sparse matrix to dense exceeds available memory.
    """
    # Initialize the nested dictionary to store the output combined matrices.
    combined_features: CombinedFeatures = {regime: {} for regime in tfidf_features}

    # Iterate through every regime and split.
    for regime_name, splits in tfidf_features.items():
        for split_name, tfidf_matrix in splits.items():
            # Retrieve the corresponding embedding matrix.
            embedding_matrix = embedding_features[regime_name][split_name]

            # --- Critical Safety Check: Row Alignment ---
            # Assert that the number of samples is identical before concatenation.
            if tfidf_matrix.shape[0] != embedding_matrix.shape[0]:
                raise ValueError(
                    f"[{regime_name}][{split_name}]: Row count mismatch. "
                    f"TF-IDF has {tfidf_matrix.shape[0]} rows, but embeddings "
                    f"have {embedding_matrix.shape[0]} rows."
                )

            # Handle empty splits gracefully.
            if tfidf_matrix.shape[0] == 0:
                # If empty, create an empty combined matrix with the correct number of columns.
                combined_dim = tfidf_matrix.shape[1] + embedding_matrix.shape[1]
                combined_features[regime_name][split_name] = np.empty(
                    (0, combined_dim), dtype=np.float32
                )
                continue

            # --- Step 1: Convert Sparse to Dense and Concatenate ---
            try:
                # Convert the sparse TF-IDF matrix to a dense NumPy array.
                # This is a potential memory bottleneck for extremely large datasets.
                tfidf_dense = tfidf_matrix.toarray()

                # Concatenate the two dense matrices horizontally.
                # np.hstack is a clear and efficient choice for this.
                concatenated_matrix = np.hstack([tfidf_dense, embedding_matrix])

                # --- Step 2: Standardize Data Type ---
                # Cast the final matrix to float32 for memory efficiency and GPU compatibility.
                combined_features[regime_name][split_name] = concatenated_matrix.astype(np.float32)

            except MemoryError:
                # Provide a specific, actionable error message if densification fails.
                raise MemoryError(
                    f"[{regime_name}][{split_name}]: Failed to convert sparse TF-IDF "
                    f"matrix of shape {tfidf_matrix.shape} to dense. "
                    "The dataset may be too large for available RAM."
                )

    return combined_features


def validate_combined_features(
    combined_features: CombinedFeatures,
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    expected_dimension: int
) -> Tuple[bool, List[str]]:
    """
    Performs a quality and integrity audit on the combined feature matrices.

    This function validates the output of the concatenation process to ensure
    the final matrices are correctly shaped and numerically stable.

    Args:
        combined_features: The nested dictionary of combined feature matrices.
        data_splits: The original nested dictionary of data splits.
        expected_dimension: The expected total number of features after
                            concatenation (e.g., 2384).

    Returns:
        A tuple containing:
        - A boolean, True if all checks pass, False otherwise.
        - A list of strings detailing any validation failures.
    """
    # Initialize a list to collect detailed error messages.
    errors = []

    # Iterate through every generated combined feature matrix.
    for regime_name, splits in combined_features.items():
        for split_name, matrix in splits.items():
            original_df = data_splits[regime_name][split_name]

            # --- Step 1: Validate Matrix Shape ---
            if matrix.shape[0] != len(original_df):
                errors.append(
                    f"[{regime_name}][{split_name}]: Row count mismatch. "
                    f"Expected {len(original_df)}, found {matrix.shape[0]}."
                )
            if matrix.shape[1] != expected_dimension and matrix.shape[0] > 0:
                errors.append(
                    f"[{regime_name}][{split_name}]: Feature dimension mismatch. "
                    f"Expected {expected_dimension}, found {matrix.shape[1]}."
                )

            # Skip further checks for empty matrices.
            if matrix.shape[0] == 0:
                continue

            # --- Step 2: Validate Numerical Integrity ---
            if np.isnan(matrix).any():
                errors.append(f"[{regime_name}][{split_name}]: Found NaN values in combined features.")
            if np.isinf(matrix).any():
                errors.append(f"[{regime_name}][{split_name}]: Found infinite values in combined features.")

    is_valid = not errors
    return is_valid, errors


def run_feature_concatenation_suite(
    tfidf_features: TfidfFeatures,
    embedding_features: EmbeddingFeatures,
    data_splits: DataSplits,
    study_config: Dict[str, Any]
) -> CombinedFeatures:
    """
    Orchestrates the full feature concatenation and validation pipeline.

    Args:
        tfidf_features: Nested dictionary of TF-IDF sparse matrices.
        embedding_features: Nested dictionary of sentence embedding NumPy arrays.
        data_splits: The original nested dictionary of data splits.
        study_config: The complete study configuration dictionary.

    Returns:
        A nested dictionary containing the 12 validated combined feature matrices.

    Raises:
        ValueError: If the post-concatenation validation fails.
    """
    logging.info("--- Running Task 9: Feature Concatenation and Validation Suite ---")

    # --- Step 1: Concatenate Features ---
    logging.info("\nStep 1: Concatenating TF-IDF and embedding features for all 12 splits...")
    combined_features = concatenate_features(tfidf_features, embedding_features)
    logging.info("Feature concatenation complete.")

    # --- Step 2: Validate Combined Features ---
    logging.info("\nStep 2: Validating combined feature matrices...")
    # Retrieve expected dimension from the configuration for validation.
    expected_dim = study_config['model_training']['architectures']['feature_transformer']['input_size']
    is_valid, errors = validate_combined_features(
        combined_features,
        data_splits,
        expected_dim
    )

    if not is_valid:
        error_report = "\n".join([f"- {error}" for error in errors])
        raise ValueError(f"Combined feature validation failed:\n{error_report}")
    else:
        logging.info("Combined feature validation PASSED.")

    logging.info("\n>>> Feature concatenation suite completed successfully. <<<")
    return combined_features

