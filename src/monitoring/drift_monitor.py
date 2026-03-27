from __future__ import annotations
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Union
import logging
from itertools import combinations
from scipy.stats import entropy, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


def compute_js_divergence_matrix(
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    study_config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Computes the pairwise Jensen-Shannon (J-S) Divergence between all regimes.

    This function quantifies the semantic shift between different macroeconomic
    regimes by treating their entire text corpora as documents and calculating
    the J-S Divergence between their vocabulary distributions.

    The process is as follows:
    1.  A unified vocabulary is created from the text of all regimes combined.
    2.  For each regime, its text corpus is transformed into a term frequency
        vector based on the unified vocabulary.
    3.  These vectors are averaged and normalized to create a probability
        distribution for each regime.
    4.  The pairwise J-S Divergence is calculated for all regime pairs.

    Args:
        data_splits: The nested dictionary of data splits, used to access the
                     raw text for all samples in each regime.
        study_config: The complete study configuration dictionary, used to get
                      TF-IDF parameters.

    Returns:
        A pandas DataFrame representing the symmetric J-S Divergence matrix,
        where both the index and columns are the regime names.
    """
    logging.info("--- Running Task 25: Jensen-Shannon Divergence Computation ---")

    # --- Step 1: Extract Corpora and Create Unified Vocabulary ---
    logging.info("Step 1: Creating a unified vocabulary across all regimes...")

    # Get TF-IDF parameters from the config.
    tfidf_params = study_config['feature_engineering']['tfidf']

    # Assemble the full text corpus from all splits and all regimes.
    all_texts = []
    regime_corpora = {}
    regime_names = sorted(data_splits.keys()) # Sort for deterministic order.

    for regime_name in regime_names:
        # Concatenate text from train, val, and test splits for the current regime.
        regime_corpus_series = pd.concat([
            splits_df['aggregated_text']
            for split_name, splits_df in data_splits[regime_name].items()
        ])
        all_texts.append(regime_corpus_series)
        regime_corpora[regime_name] = regime_corpus_series

    global_corpus = pd.concat(all_texts)

    # Create a vectorizer to define the common feature space (vocabulary).
    # We use CountVectorizer as we only need term frequencies for this task.
    vocab_vectorizer = TfidfVectorizer(
        max_features=tfidf_params.get('max_features', 2000),
        ngram_range=tfidf_params.get('ngram_range', (1, 2)),
        min_df=tfidf_params.get('min_df', 2),
        max_df=tfidf_params.get('max_df', 0.95),
        stop_words='english',
        use_idf=False # We only need term frequencies.
    )

    # Fit on the global corpus to establish the unified vocabulary.
    vocab_vectorizer.fit(global_corpus)
    unified_vocabulary = vocab_vectorizer.vocabulary_

    # --- Step 2: Create Probability Distributions for Each Regime ---
    logging.info("Step 2: Generating probability distributions for each regime...")

    # Create a new vectorizer that will use the fixed, unified vocabulary.
    dist_vectorizer = TfidfVectorizer(
        ngram_range=tfidf_params.get('ngram_range', (1, 2)),
        stop_words='english',
        vocabulary=unified_vocabulary,
        use_idf=False
    )

    regime_distributions = {}
    epsilon = 1e-10  # Smoothing constant to avoid log(0)

    for regime_name, corpus in regime_corpora.items():
        # Transform the regime's corpus into term frequency vectors.
        tf_vectors = dist_vectorizer.fit_transform(corpus)

        # Compute the average term frequency vector for the "average document".
        avg_tf_vector = np.array(tf_vectors.mean(axis=0)).flatten()

        # Add smoothing constant.
        avg_tf_vector += epsilon

        # Normalize the vector to create a valid probability distribution.
        distribution = avg_tf_vector / avg_tf_vector.sum()
        regime_distributions[regime_name] = distribution

    # --- Step 3: Calculate Pairwise Jensen-Shannon Divergence ---
    logging.info("Step 3: Calculating the pairwise J-S Divergence matrix...")

    # Initialize a DataFrame to store the results.
    js_matrix = pd.DataFrame(
        np.zeros((len(regime_names), len(regime_names))),
        index=regime_names,
        columns=regime_names
    )

    # Iterate over all unique pairs of regimes.
    for r1, r2 in combinations(regime_names, 2):
        # Get the corresponding probability distributions.
        p = regime_distributions[r1]
        q = regime_distributions[r2]

        # --- J-S Divergence Calculation ---
        # 1. Calculate the mixture distribution M.
        m = 0.5 * (p + q)

        # 2. Calculate the two KL divergences using scipy's stable entropy function.
        # D_KL(P || M) = sum(p_i * log2(p_i / m_i))
        kl_p_m = entropy(pk=p, qk=m, base=2)
        kl_q_m = entropy(pk=q, qk=m, base=2)

        # 3. Calculate the J-S Divergence.
        # D_JS(P, Q) = 0.5 * D_KL(P || M) + 0.5 * D_KL(Q || M)
        js_divergence = 0.5 * kl_p_m + 0.5 * kl_q_m

        # Store the symmetric result in the matrix.
        js_matrix.loc[r1, r2] = js_divergence
        js_matrix.loc[r2, r1] = js_divergence

    # --- Step 4: Validate and Visualize Results ---
    logging.info("\nJensen-Shannon Divergence Matrix (raw values):\n" + js_matrix.to_string(float_format='{:.4f}'.format))

    # Create a heatmap for visualization, as shown in Figure 2 of the paper.
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        js_matrix,
        annot=True,
        fmt=".2f",
        cmap="viridis",
        linewidths=.5
    )
    import os
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/js_divergence_heatmap.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    logging.info("Saved J-S divergence heatmap to reports/js_divergence_heatmap.png")

    logging.info("\n>>> Jensen-Shannon Divergence computation completed successfully. <<<")

    return js_matrix


# Task 26: Dimensionality Reduction and Visualization

def _prepare_data_for_tsne(
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    embedding_features: Dict[str, Dict[str, np.ndarray]],
    max_samples: int = 5000
) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    Internal helper to aggregate test set embeddings and metadata for t-SNE.

    This function extracts all embeddings from the 'test' splits, aligns them
    with their regime and sector labels, and performs stratified subsampling
    if the total number of samples exceeds a given threshold.

    Args:
        data_splits: The nested dictionary of data splits.
        embedding_features: The nested dictionary of sentence embedding features.
        max_samples: The maximum number of samples to use for t-SNE. If the
                     total exceeds this, stratified sampling is performed.

    Returns:
        A tuple containing:
        - A NumPy array of the selected embeddings.
        - A pandas DataFrame containing the corresponding metadata (labels).
    """
    # --- 1. Aggregate all test set embeddings and metadata ---
    all_embeddings = []
    all_metadata = []

    # Iterate through each regime in a sorted order for determinism.
    for regime_name in sorted(data_splits.keys()):
        # Get the test split DataFrame and its corresponding embeddings.
        test_df = data_splits[regime_name]['test']
        test_embeddings = embedding_features[regime_name]['test']

        # Ensure consistency.
        if len(test_df) != test_embeddings.shape[0] or test_df.empty:
            continue

        # Append the embeddings to the master list.
        all_embeddings.append(test_embeddings)

        # Create and append metadata for each sample.
        metadata_df = pd.DataFrame({
            'regime': test_df['regime'],
            'sector': test_df.index.get_level_values('sector')
        })
        all_metadata.append(metadata_df)

    # Concatenate all embeddings and metadata into single structures.
    if not all_embeddings:
        raise ValueError("No test set embeddings found to process for t-SNE.")

    full_embeddings_array = np.vstack(all_embeddings)
    full_metadata_df = pd.concat(all_metadata)

    # --- 2. Perform Stratified Subsampling if Necessary ---
    n_total_samples = full_embeddings_array.shape[0]
    if n_total_samples > max_samples:
        logging.warning(
            f"Total samples ({n_total_samples}) exceed max_samples ({max_samples}). "
            "Performing stratified subsampling for t-SNE efficiency."
        )

        # Use train_test_split as a convenient way to perform stratified sampling.
        # We create a combined stratification key to preserve joint distribution.
        stratify_key = full_metadata_df['regime'].astype(str) + "_" + full_metadata_df['sector'].astype(str)

        # We only need the 'train' part of the split, which will be our subsample.
        sampled_embeddings, _, sampled_metadata, _ = train_test_split(
            full_embeddings_array,
            full_metadata_df,
            train_size=max_samples,
            stratify=stratify_key,
            random_state=42
        )
        return sampled_embeddings, sampled_metadata
    else:
        # If below the threshold, use all data.
        return full_embeddings_array, full_metadata_df


def _create_tsne_plot(
    tsne_df: pd.DataFrame,
    hue_column: str,
    title: str,
    palette: str = "viridis"
) -> None:
    """
    Internal helper to generate and display a single t-SNE scatter plot.
    """
    # Create a new figure for the plot.
    plt.figure(figsize=(12, 10))

    # Generate the scatter plot using seaborn for aesthetics.
    ax = sns.scatterplot(
        data=tsne_df,
        x='tsne_dim_1',
        y='tsne_dim_2',
        hue=hue_column,
        palette=palette,
        alpha=0.7,
        s=50, # Marker size
        legend='full'
    )

    # Set plot titles and labels.
    ax.set_title(title, fontsize=16, fontweight='bold')
    ax.set_xlabel("t-SNE Component 1", fontsize=12)
    ax.set_ylabel("t-SNE Component 2", fontsize=12)

    # Improve legend placement.
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.)
    plt.tight_layout(rect=[0, 0, 0.85, 1]) # Adjust layout to make space for legend

    # Save the plot to a file instead of blocking.
    import os
    os.makedirs('reports', exist_ok=True)
    plt.savefig('reports/tsne_visualization.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    logging.info("Saved t-SNE visualization to reports/tsne_visualization.png")


def run_tsne_visualization_suite(
    data_splits: Dict[str, Dict[str, pd.DataFrame]],
    embedding_features: Dict[str, Dict[str, np.ndarray]],
    tsne_params: Dict[str, Any] = None
) -> pd.DataFrame:
    """
    Orchestrates the t-SNE dimensionality reduction and visualization pipeline.

    This function reproduces the analysis for Figures 3 and 4 from the paper.
    It aggregates all test set embeddings, performs t-SNE to project them into
    2D space, and generates two scatter plots: one colored by macroeconomic
    regime and another colored by industry sector.

    Args:
        data_splits: The nested dictionary of data splits.
        embedding_features: The nested dictionary of sentence embedding features.
        tsne_params: Optional dictionary of parameters to pass to the
                     sklearn.manifold.TSNE constructor.

    Returns:
        A pandas DataFrame containing the 2D t-SNE coordinates and the
        corresponding metadata for each sample, which can be used for further
        interactive analysis.
    """
    logging.info("--- Running Task 26: Dimensionality Reduction and Visualization Suite ---")

    # --- Step 1: Prepare Embeddings and Metadata for t-SNE ---
    logging.info("Step 1: Aggregating test set embeddings and metadata...")
    try:
        # This helper function handles aggregation and stratified subsampling.
        embeddings_to_process, metadata_df = _prepare_data_for_tsne(
            data_splits, embedding_features
        )
        logging.info(f"Prepared {embeddings_to_process.shape[0]} samples for t-SNE.")
    except ValueError as e:
        logging.error(f"Failed to prepare data for t-SNE: {e}")
        return pd.DataFrame()

    # --- Step 2: Execute t-SNE Dimensionality Reduction ---
    logging.info("Step 2: Executing t-SNE algorithm... (This may take several minutes)")

    # Define default t-SNE parameters, which can be overridden.
    default_params = {
        'n_components': 2,
        'perplexity': 30,
        'learning_rate': 'auto',
        'n_iter': 1000,
        'random_state': 42,
        'n_jobs': -1 # Use all available CPU cores
    }
    if tsne_params:
        default_params.update(tsne_params)

    # Initialize and run the t-SNE algorithm.
    tsne = TSNE(**default_params)
    tsne_results = tsne.fit_transform(embeddings_to_process)

    # Create a DataFrame to hold the results and metadata.
    tsne_df = pd.DataFrame(
        tsne_results,
        columns=['tsne_dim_1', 'tsne_dim_2'],
        index=metadata_df.index
    )
    tsne_df = pd.concat([tsne_df, metadata_df], axis=1)

    logging.info("t-SNE computation complete.")

    # --- Step 3: Generate Visualization Plots ---
    logging.info("Step 3: Generating visualization plots...")

    # Plot 1: Colored by Economic Regime (reproducing Figure 3)
    _create_tsne_plot(
        tsne_df=tsne_df,
        hue_column='regime',
        title='t-SNE Visualization of Financial News Embeddings by Economic Regime',
        palette='viridis'
    )

    # Plot 2: Colored by Industry Sector (reproducing Figure 4)
    _create_tsne_plot(
        tsne_df=tsne_df,
        hue_column='sector',
        title='t-SNE Visualization of Financial News Embeddings by Industry Sector',
        palette='tab20' # A palette suitable for many categories
    )

    logging.info("\n>>> t-SNE visualization suite completed successfully. <<<")

    return tsne_df


# Task 27: Cross-Regime Analysis Integration

def run_cross_regime_analysis_suite(
    js_divergence_matrix: pd.DataFrame,
    robustness_profile: pd.DataFrame
) -> pd.DataFrame:
    """
    Integrates and analyzes the relationship between semantic drift and model performance.

    This function tests the paper's central hypothesis by correlating the
    Jensen-Shannon (J-S) Divergence between regime pairs with the corresponding
    degradation in model performance (measured by the change in MSE).

    The process is as follows:
    1.  Create a tidy DataFrame aligning each unique regime pair with its
        J-S divergence.
    2.  For each model, calculate the absolute difference in MSE between the
        regimes in each pair.
    3.  For each model, compute the Spearman rank correlation between the
        J-S divergences and the MSE differences.
    4.  Generate scatter plots to visualize this relationship for each model.

    Args:
        js_divergence_matrix: The symmetric DataFrame of pairwise J-S divergences.
        robustness_profile: The DataFrame containing the complete set of
                            diagnostic metrics, including MSE.

    Returns:
        A pandas DataFrame summarizing the Spearman correlation coefficient (rho)
        and p-value for each model type, quantifying the strength and
        significance of the relationship between semantic drift and error.
    """
    logging.info("--- Running Task 27: Cross-Regime Analysis Integration Suite ---")

    # Guard: if robustness profile is empty, return an empty correlation table.
    if robustness_profile.empty or 'MSE' not in robustness_profile.columns:
        logging.warning("Robustness profile is empty or has no MSE column. Skipping cross-regime analysis.")
        return pd.DataFrame(columns=['spearman_rho', 'p_value'])

    # --- Step 1: Align Semantic Drift and Performance Degradation Data ---
    logging.info("Step 1: Aligning J-S Divergence with MSE degradation...")

    # Get the names of all regimes.
    regime_names = js_divergence_matrix.index.tolist()
    # Get the names of all model types.
    model_types = robustness_profile.index.get_level_values('model_type').unique().tolist()

    # Create a list of all unique, unordered regime pairs.
    regime_pairs = list(combinations(regime_names, 2))

    # This list will hold the structured data for our analysis.
    analysis_data = []

    # Iterate through each model type to create a separate analysis.
    for model_type in model_types:
        # Filter the robustness profile for the current model.
        model_mse = robustness_profile.xs(model_type, level='model_type')['MSE']

        # Iterate through each unique regime pair.
        for r1, r2 in regime_pairs:
            # Look up the J-S divergence for the pair.
            js_div = js_divergence_matrix.loc[r1, r2]

            # Calculate the absolute difference in MSE for the model between the two regimes.
            mse_degradation = abs(model_mse.loc[r1] - model_mse.loc[r2])

            # Append the aligned data point.
            analysis_data.append({
                'model_type': model_type,
                'regime_pair': f"{r1}-{r2}",
                'js_divergence': js_div,
                'mse_degradation': mse_degradation
            })

    # Create a single, tidy DataFrame from the collected data.
    analysis_df = pd.DataFrame(analysis_data)

    logging.info("Successfully created aligned analysis DataFrame.")

    # --- Step 2: Correlate Semantic Drift with Model Performance ---
    logging.info("\nStep 2: Computing Spearman correlation for each model...")

    correlation_results = []

    # Iterate through each model type to compute its correlation.
    for model_type in model_types:
        # Filter the DataFrame for the current model.
        model_df = analysis_df[analysis_df['model_type'] == model_type]

        # --- Spearman Rank Correlation ---
        # This is a non-parametric test that assesses how well the relationship
        # between two variables can be described using a monotonic function.
        # It is robust to outliers and non-linearities.
        rho, p_value = spearmanr(model_df['js_divergence'], model_df['mse_degradation'])

        # Store the results.
        correlation_results.append({
            'model_type': model_type,
            'spearman_rho': rho,
            'p_value': p_value
        })

    # Create a DataFrame to summarize the correlation results.
    correlation_df = pd.DataFrame(correlation_results).set_index('model_type')

    logging.info("Correlation Analysis Results:\n" + correlation_df.to_string(float_format='{:.4f}'.format))
    logging.warning(
        "Note: p-values should be interpreted with caution due to the small "
        f"sample size (N={len(regime_pairs)} regime pairs)."
    )

    # --- Step 3: Generate Visualization Plots ---
    logging.info("\nStep 3: Generating visualization plots...")

    # Use seaborn's `lmplot` to create a scatter plot with a regression line
    # for each model type, faceted by model.
    g = sns.lmplot(
        data=analysis_df,
        x='js_divergence',
        y='mse_degradation',
        col='model_type',
        hue='model_type',
        height=5,
        aspect=1.2,
        scatter_kws={'s': 100, 'alpha': 0.8},
        ci=95 # Show 95% confidence interval for the regression line.
    )

    # Set a comprehensive title for the entire figure.
    g.fig.suptitle("Relationship Between Semantic Drift (J-S Divergence) and Model Error (MSE Degradation)", y=1.03, fontsize=16, fontweight='bold')

    # Improve axis labels.
    g.set_axis_labels("Jensen-Shannon Divergence", "Absolute Difference in MSE")

    # Save the plot to a file instead of blocking with plt.show().
    import os
    os.makedirs('reports', exist_ok=True)
    g.fig.savefig('reports/cross_regime_analysis.png', dpi=150, bbox_inches='tight')
    plt.close('all')
    logging.info("Saved cross-regime analysis plot to reports/cross_regime_analysis.png")

    logging.info("\n>>> Cross-regime analysis suite completed successfully. <<<")

    return correlation_df

