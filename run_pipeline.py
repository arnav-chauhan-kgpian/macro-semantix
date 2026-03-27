import os
import sys
from pathlib import Path
import yaml
import logging
from prefect import task, flow
import mlflow

# Testing Configuration
TEST_MODE = True # Set to False for full production run
FORCE_RETRAIN = False # Set to True to overwrite existing model checkpoints

# Add the project root to the python path
project_root = Path(__file__).resolve().parent
sys.path.append(str(project_root))

from src.ingestion.ingest import run_dataframe_validation_suite, run_config_validation_suite, run_data_quality_and_cleansing_suite
from src.preprocessing.preprocess import run_regime_assignment_suite, run_chronological_splitting_suite
from src.features.feature_engineering import run_tfidf_vectorization_suite, run_embedding_extraction_suite, run_feature_concatenation_suite
from src.training.train import run_regime_specific_training_pipeline
from src.explainability.diagnostics import run_diagnostic_metrics_orchestrator
from src.monitoring.drift_monitor import compute_js_divergence_matrix, run_cross_regime_analysis_suite

# Define Prefect Tasks
@task(name="Load Configuration")
def load_config(config_path: str):
    with open(config_path, "r", encoding='utf-8') as f:
        return yaml.safe_load(f)

@task(name="Ingestion and Validation")
def ingest_data(df_path: str, config: dict):
    import pandas as pd
    # Support both CSV and Pickle formats
    if df_path.endswith('.pkl'):
        df = pd.read_pickle(df_path)
    else:
        df = pd.read_csv(df_path)
    
    # The validation suites act as assertions
    run_dataframe_validation_suite(df)
    run_config_validation_suite(config)
    clean_df = run_data_quality_and_cleansing_suite(df)
    return clean_df

@task(name="Data Partitioning")
def partition_data(df, config):
    regimed_df = run_regime_assignment_suite(df, config)
    data_splits = run_chronological_splitting_suite(regimed_df, config)
    return data_splits

@task(name="Feature Engineering")
def build_features(data_splits, config):
    vectorizer, tfidf_features = run_tfidf_vectorization_suite(data_splits, config)
    embedding_features, st_model = run_embedding_extraction_suite(data_splits, config)
    combined_features = run_feature_concatenation_suite(tfidf_features, embedding_features, data_splits, config)
    return tfidf_features, embedding_features, combined_features, vectorizer, st_model

@task(name="Model Training")
def train_models(data_splits, tfidf_features, embedding_features, combined_features, config):
    from src.training.train import run_regime_specific_training_pipeline
    mlflow.set_experiment("Semantic_Shift_Financial_NLP")
    
    # Work with a copy of the config if in test mode to avoid affecting downstream tasks
    task_config = config.copy()
    if config.get('test_mode', False):
        # In test mode, we only train the first architecture to save time.
        model_training = config['model_training'].copy()
        architectures = model_training['architectures']
        first_arch = list(architectures.keys())[0]
        model_training['architectures'] = {first_arch: architectures[first_arch]}
        task_config['model_training'] = model_training

    results = run_regime_specific_training_pipeline(
        data_splits=data_splits,
        tfidf_features=tfidf_features,
        embedding_features=embedding_features,
        combined_features=combined_features,
        study_config=task_config,
        base_checkpoint_dir="checkpoints/run1",
        force_retrain=config.get('force_retrain', False),
        test_mode=config.get('test_mode', False)
    )
    return results

@task(name="Model Inference")
def run_inference(training_results, data_splits, tfidf_features, embedding_features, combined_features, config):
    from src.training.train import run_inference_pipeline
    predictions_df = run_inference_pipeline(
        training_results=training_results,
        data_splits=data_splits,
        tfidf_features=tfidf_features,
        embedding_features=embedding_features,
        combined_features=combined_features,
        study_config=config
    )
    return predictions_df

@task(name="Diagnostic Metrics")
def run_diagnostics(predictions_df, data_splits, embedding_features, training_results, vectorizer, st_model, config):
    from src.explainability.diagnostics import run_diagnostic_metrics_orchestrator
    import pandas as pd
    
    # Normally we'd use a real tokenizer here
    from transformers import AutoTokenizer
    # Use the first available transformer model identifier or a default
    archs = config['model_training']['architectures']
    transformer_config = archs.get('text_transformer') or next(iter(archs.values()))
    tokenizer_id = transformer_config.get('base_model_identifier', 'distilbert-base-uncased')
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    
    diag_results = run_diagnostic_metrics_orchestrator(
        predictions_df=predictions_df,
        study_config=config,
        data_splits=data_splits,
        embedding_features=embedding_features,
        training_results=training_results,
        vectorizer=vectorizer,
        st_model=st_model,
        tokenizer=tokenizer
    )
    return diag_results

@task(name="Drift and Cross-Regime Analysis")
def run_monitoring(data_splits, diag_results, config):
    from src.monitoring.drift_monitor import compute_js_divergence_matrix, run_cross_regime_analysis_suite
    js_matrix = compute_js_divergence_matrix(data_splits, config)
    correlation_df = run_cross_regime_analysis_suite(js_matrix, diag_results)
    return js_matrix, correlation_df

@flow(name="NLP MLOps Pipeline Flow")
def run_full_pipeline(df_path: str, config_path: str):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    config = load_config(config_path)
    clean_df = ingest_data(df_path, config)
    data_splits = partition_data(clean_df, config)
    
    features = build_features(data_splits, config)
    tfidf_features, embedding_features, combined_features, vectorizer, st_model = features
    
    # Pass test_mode from config if available, otherwise use global constant
    current_config = config.copy()
    if TEST_MODE:
        current_config['test_mode'] = True
    
    if FORCE_RETRAIN:
        current_config['force_retrain'] = True
    else:
        current_config['force_retrain'] = False
        
    training_results = train_models(data_splits, tfidf_features, embedding_features, combined_features, current_config)
    
    # NEW: Run Inference
    predictions_df = run_inference(training_results, data_splits, tfidf_features, embedding_features, combined_features, current_config)
    
    # NEW: Run Diagnostics and Monitoring
    diag_results = run_diagnostics(predictions_df, data_splits, embedding_features, training_results, vectorizer, st_model, current_config)
    monitoring_results = run_monitoring(data_splits, diag_results, current_config)
    
    logging.info("Pipeline completed successfully! Models, diagnostics, and monitoring artifacts are logged to MLflow.")

if __name__ == "__main__":
    # Point to the processed data generated by prepare_pipeline_data.py
    df_path = "data/processed/financial_data.pkl"
    
    if not os.path.exists(df_path):
        print(f"Warning: {df_path} not found. Running data preparation...")
        from prepare_pipeline_data import prepare_pipeline_data
        prepare_pipeline_data()
    
    run_full_pipeline(df_path, "config.yaml")
