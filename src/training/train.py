import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List, Optional, Union
import random
import time
from pathlib import Path
import logging
from transformers import AutoTokenizer, PreTrainedTokenizerBase
from src.training.models import LSTMRegressionModel, TextTransformerRegressionModel, FeatureEnhancedMLP
from scipy.sparse import csr_matrix
from tqdm.auto import tqdm
import mlflow

DataSplits = Dict[str, Dict[str, pd.DataFrame]]
TfidfFeatures = Dict[str, Dict[str, csr_matrix]]
EmbeddingFeatures = Dict[str, Dict[str, np.ndarray]]
CombinedFeatures = Dict[str, Dict[str, np.ndarray]]

# Task 13: Training Infrastructure Setup

def setup_training_environment(seed: int = 42) -> torch.device:
    """
    Configures the environment for reproducible and optimized PyTorch training.

    This function performs two critical setup tasks:
    1.  Sets random seeds for all relevant libraries (torch, numpy, random) to
        ensure run-to-run reproducibility.
    2.  Configures PyTorch to use deterministic algorithms and detects the optimal
        compute device (GPU if available, otherwise CPU).

    Args:
        seed: The integer seed for all random number generators.

    Returns:
        The configured torch.device object ('cuda' or 'cpu').
    """
    # --- Step 1: Set Seeds for Reproducibility ---
    # Set seed for the `random` module.
    random.seed(seed)
    # Set seed for NumPy.
    np.random.seed(seed)
    # Set seed for PyTorch on both CPU and GPU.
    torch.manual_seed(seed)
    # Ensure reproducibility for CUDA operations.
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # --- Step 2: Configure for Deterministic Operations ---
    # Using deterministic algorithms can have a performance impact but is crucial
    # for reproducibility. `benchmark=False` prevents cuDNN from choosing
    # non-deterministic algorithms.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # --- Step 3: Select Compute Device ---
    # Select GPU if available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logging.info(f"Training environment configured. Seed: {seed}. Device: {device}.")
    logging.info(f"cuDNN deterministic: {torch.backends.cudnn.deterministic}, benchmark: {torch.backends.cudnn.benchmark}")

    return device


class FinancialDataset(Dataset):
    """
    A PyTorch Dataset for standard numerical feature matrices.

    This class serves as a robust interface between NumPy-based feature arrays
    (e.g., TF-IDF, combined features) and the PyTorch DataLoader. It is designed
    for models that expect a single feature tensor per sample, such as the LSTM
    and MLP architectures in this study. The class handles the conversion of
    NumPy arrays to PyTorch tensors with the appropriate data types.

    Attributes:
        features (torch.Tensor): A tensor holding all feature data.
        targets (torch.Tensor): A tensor holding all target data.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        """
        Initializes the FinancialDataset.

        Args:
            features (np.ndarray): A 2D NumPy array of input features, where
                                   each row is a sample.
                                   Shape: (num_samples, num_features).
            targets (np.ndarray): A 1D NumPy array of target values.
                                  Shape: (num_samples,).

        Raises:
            ValueError: If the number of samples in features and targets
                        do not match.
            TypeError: If inputs are not NumPy arrays.
        """
        # --- Input Type and Integrity Validation ---
        # Ensure features are a NumPy array.
        if not isinstance(features, np.ndarray):
            raise TypeError(f"Features must be a NumPy array, but got {type(features)}.")

        # Ensure targets are a NumPy array.
        if not isinstance(targets, np.ndarray):
            raise TypeError(f"Targets must be a NumPy array, but got {type(targets)}.")

        # Ensure the number of samples is consistent between features and targets.
        if features.shape[0] != targets.shape[0]:
            raise ValueError(
                f"Inconsistent number of samples. Features have {features.shape[0]} "
                f"samples, but targets have {targets.shape[0]} samples."
            )

        # --- Data Conversion and Storage ---
        # Convert the NumPy feature array to a PyTorch tensor of type float32.
        # float32 is the standard precision for features in most deep learning tasks.
        self.features: torch.Tensor = torch.tensor(features, dtype=torch.float32)

        # Convert the NumPy target array to a PyTorch tensor of type float32.
        self.targets: torch.Tensor = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        """
        Returns the total number of samples in the dataset.

        This method is required by the PyTorch Dataset API and is used by the
        DataLoader to determine the size of the dataset.

        Returns:
            int: The total number of samples.
        """
        # Return the number of rows in the features tensor.
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Retrieves a single sample (features and target) from the dataset.

        This method is required by the PyTorch Dataset API. It is called by the
        DataLoader to fetch a single data point at the specified index.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - The feature tensor for the sample. Shape: (num_features,).
                - The target tensor for the sample. Shape: (1,). The target is
                  unsqueezed to ensure a consistent shape for loss calculation.
        """
        # Retrieve the feature tensor at the specified index.
        feature_sample = self.features[idx]

        # Retrieve the target tensor at the specified index.
        target_sample = self.targets[idx]

        # Unsqueeze the target tensor to add a dimension, changing its shape
        # from a scalar-like tensor to a 1D tensor of shape (1,).
        # This is best practice for regression tasks to align with model outputs
        # that typically have shape (batch_size, 1).
        return feature_sample, target_sample.unsqueeze(0)


class TextTransformerDataset(Dataset):
    """
    A PyTorch Dataset for tokenized text data for Transformer models.

    This class is specifically designed to work with the output of a HuggingFace
    tokenizer. It handles dictionary-based inputs (e.g., 'input_ids',
    'attention_mask') required by Transformer models like DistilBERT.

    Attributes:
        encodings (Dict[str, torch.Tensor]): A dictionary of tensors, where keys
            are tokenizer-generated names (e.g., 'input_ids') and values are
            the corresponding tensors for the entire dataset.
        targets (torch.Tensor): A tensor holding all target data.
    """

    def __init__(self, encodings: Dict[str, np.ndarray], targets: np.ndarray) -> None:
        """
        Initializes the TextTransformerDataset.

        Args:
            encodings (Dict[str, np.ndarray]): A dictionary where keys are strings
                (e.g., 'input_ids', 'attention_mask') and values are NumPy arrays.
                All arrays must have the same first dimension (num_samples).
            targets (np.ndarray): A 1D NumPy array of target values.
                                  Shape: (num_samples,).

        Raises:
            ValueError: If the number of samples in encodings and targets
                        do not match, or if 'input_ids' is missing.
            TypeError: If inputs are not of the expected types.
        """
        # --- Input Type and Integrity Validation ---
        # Ensure encodings is a dictionary.
        # Ensure encodings behaves like a dictionary.
        if not hasattr(encodings, "__getitem__") or 'input_ids' not in encodings:
            raise TypeError(f"Encodings must be a dictionary-like object containing 'input_ids', but got {type(encodings)}.")

        # Ensure 'input_ids' is present, as it's the minimum requirement.
        if 'input_ids' not in encodings:
            raise ValueError("Encodings dictionary must contain the key 'input_ids'.")

        # Ensure targets is a NumPy array.
        if not isinstance(targets, np.ndarray):
            raise TypeError(f"Targets must be a NumPy array, but got {type(targets)}.")

        # Get the number of samples from the 'input_ids' array.
        num_samples = encodings['input_ids'].shape[0]

        # Ensure the number of samples is consistent across all encoding arrays.
        for key, value in encodings.items():
            if not isinstance(value, np.ndarray):
                raise TypeError(f"Value for key '{key}' in encodings must be a NumPy array.")
            if value.shape[0] != num_samples:
                raise ValueError(
                    f"Inconsistent number of samples in encodings. 'input_ids' has "
                    f"{num_samples} samples, but '{key}' has {value.shape[0]}."
                )

        # Ensure the number of samples in targets matches.
        if targets.shape[0] != num_samples:
            raise ValueError(
                f"Inconsistent number of samples. Encodings have {num_samples} "
                f"samples, but targets have {targets.shape[0]} samples."
            )

        # --- Data Conversion and Storage ---
        # Convert each NumPy array in the encodings dictionary to a PyTorch tensor.
        # The tensor type is inferred from the NumPy array (usually int64 for IDs).
        self.encodings: Dict[str, torch.Tensor] = {
            key: torch.tensor(val) for key, val in encodings.items()
        }

        # Convert the NumPy target array to a PyTorch tensor of type float32.
        self.targets: torch.Tensor = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        """
        Returns the total number of samples in the dataset.

        Returns:
            int: The total number of samples.
        """
        # Return the number of rows in the targets tensor.
        return self.targets.shape[0]

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        """
        Retrieves a single sample (encoding dictionary and target) from the dataset.

        Args:
            idx (int): The index of the sample to retrieve.

        Returns:
            Tuple[Dict[str, torch.Tensor], torch.Tensor]: A tuple containing:
                - A dictionary where keys are 'input_ids', 'attention_mask', etc.,
                  and values are the corresponding tensors for the single sample.
                - The target tensor for the sample. Shape: (1,).
        """
        # Create a dictionary for the single sample by slicing each tensor
        # in the main encodings dictionary at the specified index.
        item = {key: val[idx] for key, val in self.encodings.items()}

        # Retrieve the target tensor at the specified index.
        target = self.targets[idx]

        # Unsqueeze the target tensor to shape (1,) for consistency.
        return item, target.unsqueeze(0)


def create_dataloaders(
    features: Union[np.ndarray, Dict[str, np.ndarray]],
    targets: np.ndarray,
    model_type: str,
    batch_size: int,
    shuffle: bool
) -> DataLoader:
    """
    Factory function to create a PyTorch DataLoader for a given dataset.

    This function selects the appropriate Dataset class based on the model type
    and configures a DataLoader with specified parameters.

    Args:
        features: The input features (either a NumPy array or a dictionary of tokenized data).
        targets: The corresponding target values.
        model_type: The type of model ('lstm', 'feature_transformer', or 'text_transformer').
        batch_size: The size of each batch.
        shuffle: Whether to shuffle the data (True for training, False for val/test).

    Returns:
        A configured PyTorch DataLoader instance.
    """
    # --- Select the appropriate Dataset class based on model type ---
    if model_type in ['lstm', 'feature_transformer']:
        # For LSTM and MLP, use the standard numerical dataset.
        dataset = FinancialDataset(features, targets)
    elif model_type == 'text_transformer':
        # For the text transformer, use the specialized dictionary-based dataset.
        dataset = TextTransformerDataset(features, targets)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # --- Configure and return the DataLoader ---
    # `num_workers` > 0 enables multi-process data loading.
    # `pin_memory=True` speeds up CPU-to-GPU data transfer.
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=4,
        pin_memory=True
    )


def setup_optimization_components(
    model: nn.Module,
    train_config: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Configures the loss function, optimizer, and learning rate scheduler.

    Args:
        model: The PyTorch model whose parameters will be optimized.
        train_config: The 'global_params' section of the study configuration.

    Returns:
        A dictionary containing the instantiated 'criterion' (loss function),
        'optimizer', and 'scheduler'.
    """
    # --- Step 1: Configure Loss Function ---
    # The paper specifies Mean Squared Error for this regression task.
    # Equation: L_MSE = 1/N * sum((y_pred - y_true)^2)
    if train_config['loss_function'] == 'MeanSquaredError':
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported loss function: {train_config['loss_function']}")

    # --- Step 2: Configure Optimizer ---
    # The paper specifies the Adam optimizer.
    if train_config['optimizer'] == 'Adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=train_config['learning_rate']
        )
    else:
        raise ValueError(f"Unsupported optimizer: {train_config['optimizer']}")

    # --- Step 3: Configure Learning Rate Scheduler ---
    # ReduceLROnPlateau adaptively reduces the learning rate when the validation
    # loss stops improving, which is a robust strategy.
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',      # Reduce LR when the monitored quantity has stopped decreasing.
        factor=0.5,      # Factor by which the learning rate will be reduced.
        patience=3       # Number of epochs with no improvement after which LR is reduced.
    )

    logging.info("Optimization components configured (MSE Loss, Adam Optimizer, ReduceLROnPlateau Scheduler).")

    return {'criterion': criterion, 'optimizer': optimizer, 'scheduler': scheduler}


# Task 14: Model Training Loop Implementation

def _handle_batch_input(
    batch: Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], torch.Tensor],
    device: torch.device
) -> Tuple[Union[torch.Tensor, Dict[str, torch.Tensor]], torch.Tensor]:
    """
    Internal helper to move a batch of data to the correct device.
    Handles both standard tensor and dictionary-based (for transformers) inputs.
    """
    # Unpack the batch into features and targets.
    features, targets = batch

    # Move the targets tensor to the specified device.
    targets = targets.to(device, non_blocking=True)

    # Check if the features are a dictionary (for transformer models).
    if isinstance(features, dict):
        # If so, move each tensor within the dictionary to the device.
        features = {key: val.to(device, non_blocking=True) for key, val in features.items()}
    else:
        # Otherwise, move the single feature tensor to the device.
        features = features.to(device, non_blocking=True)

    return features, targets


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: GradScaler,
    max_grad_norm: float = 1.0
) -> float:
    """
    Executes a single training epoch for the given model.

    This function iterates over the training dataloader, performs the forward
    and backward passes, and updates the model weights. It incorporates best
    practices such as gradient clipping and automatic mixed precision (AMP) for
    stable and efficient training.

    Args:
        model: The PyTorch model to be trained.
        dataloader: The DataLoader for the training set.
        optimizer: The optimizer for updating model weights.
        criterion: The loss function.
        device: The device to perform computations on ('cuda' or 'cpu').
        scaler: The GradScaler for mixed-precision training.
        max_grad_norm: The maximum norm for gradient clipping.

    Returns:
        The average training loss for the epoch.
    """
    # --- Set the model to training mode ---
    # This enables layers like Dropout and BatchNorm to function correctly.
    model.train()

    # Initialize running loss for the epoch.
    running_loss = 0.0

    # --- Iterate over the training data ---
    # Use tqdm for a descriptive progress bar.
    for batch in tqdm(dataloader, desc="Training"):
        # Move the batch of data to the configured device.
        features, targets = _handle_batch_input(batch, device)

        # --- Core Training Steps ---
        # 1. Zero the gradients from the previous iteration.
        optimizer.zero_grad()

        # 2. Forward pass with Automatic Mixed Precision (AMP).
        # `autocast` automatically casts operations to lower-precision dtypes (like float16)
        # to speed up computation and reduce memory usage on compatible GPUs.
        with autocast(enabled=(device.type == 'cuda')):
            # Get model predictions.
            if isinstance(features, dict):
                predictions = model(**features)
            else:
                predictions = model(features)
            # Calculate the loss.
            loss = criterion(predictions, targets)

        # 3. Backward pass with the GradScaler.
        # `scaler.scale(loss)` multiplies the loss by a scaling factor to prevent
        # gradients from underflowing (becoming zero) in mixed precision.
        scaler.scale(loss).backward()

        # 4. Gradient Clipping.
        # Unscales the gradients before clipping to view their true values.
        scaler.unscale_(optimizer)
        # Clips the norm of the gradients to prevent them from exploding, which
        # can destabilize training.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        # 5. Optimizer step.
        # `scaler.step` unscales the gradients and calls `optimizer.step()`.
        # It skips the step if the gradients contain NaNs or Infs.
        scaler.step(optimizer)

        # 6. Update the GradScaler for the next iteration.
        scaler.update()

        # Accumulate the loss for the epoch.
        running_loss += loss.item()

    # Calculate the average loss for the epoch.
    avg_epoch_loss = running_loss / len(dataloader)
    return avg_epoch_loss


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """
    Executes a single validation epoch for the given model.

    This function iterates over the validation dataloader to compute the
    model's loss on unseen data. It runs in inference mode, disabling gradients
    for efficiency and correctness.

    Args:
        model: The PyTorch model to be validated.
        dataloader: The DataLoader for the validation set.
        criterion: The loss function.
        device: The device to perform computations on ('cuda' or 'cpu').

    Returns:
        The average validation loss for the epoch.
    """
    # --- Set the model to evaluation mode ---
    # This is critical: it disables Dropout and sets other layers to inference mode.
    model.eval()

    # Initialize running loss for the epoch.
    running_loss = 0.0

    # --- Disable gradient computation ---
    # This context manager reduces memory usage and speeds up computations, as
    # no gradients need to be stored for the backward pass.
    with torch.no_grad():
        # --- Iterate over the validation data ---
        for batch in tqdm(dataloader, desc="Validating"):
            # Move the batch of data to the configured device.
            features, targets = _handle_batch_input(batch, device)

            # Perform the forward pass.
            if isinstance(features, dict):
                predictions = model(**features)
            else:
                predictions = model(features)

            # Calculate the loss.
            loss = criterion(predictions, targets)

            # Accumulate the loss.
            running_loss += loss.item()

    # Calculate the average loss for the epoch.
    avg_epoch_loss = running_loss / len(dataloader)
    return avg_epoch_loss


def run_training_orchestrator(
    model: nn.Module,
    optimization_components: Dict[str, Any],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int,
    patience: int,
    checkpoint_path: Union[str, Path]
) -> Dict[str, Any]:
    """
    Orchestrates the complete model training loop.

    This function manages the entire training process over multiple epochs,
    integrating training, validation, learning rate scheduling, early stopping,
    and model checkpointing.

    Args:
        model: The PyTorch model to train.
        optimization_components: A dictionary containing the optimizer, criterion, and scheduler.
        train_loader: The DataLoader for the training set.
        val_loader: The DataLoader for the validation set.
        device: The compute device.
        num_epochs: The maximum number of epochs to train for.
        patience: The number of epochs to wait for validation loss improvement
                  before stopping early.
        checkpoint_path: The file path to save the best model weights.

    Returns:
        A dictionary containing the training history and the path to the best model.
    """
    # --- Unpack optimization components ---
    optimizer = optimization_components['optimizer']
    criterion = optimization_components['criterion']
    scheduler = optimization_components['scheduler']

    # --- Initialize training state variables ---
    best_val_loss = float('inf')
    epochs_no_improve = 0
    history = {'train_loss': [], 'val_loss': []}

    # Initialize the GradScaler for mixed-precision training.
    scaler = GradScaler(enabled=(device.type == 'cuda'))

    # Ensure the directory for the checkpoint exists.
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    # --- Main Training Loop ---
    for epoch in range(1, num_epochs + 1):
        start_time = time.time()

        # --- Run Training and Validation for one epoch ---
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, scaler)
        val_loss = validate_epoch(model, val_loader, criterion, device)

        end_time = time.time()
        epoch_duration = end_time - start_time

        logging.info(
            f"Epoch {epoch}/{num_epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Duration: {epoch_duration:.2f}s"
        )

        # --- Record history ---
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # --- Learning Rate Scheduling ---
        # The scheduler adjusts the LR based on the validation loss.
        scheduler.step(val_loss)

        # --- Checkpointing and Early Stopping ---
        if val_loss < best_val_loss:
            # If validation loss has improved, save the model and reset counter.
            logging.info(f"Validation loss improved ({best_val_loss:.4f} -> {val_loss:.4f}). Saving model...")
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            epochs_no_improve = 0
        else:
            # If no improvement, increment the patience counter.
            epochs_no_improve += 1
            logging.info(f"No improvement in validation loss for {epochs_no_improve} epoch(s).")

        # Check for early stopping.
        if epochs_no_improve >= patience:
            logging.info(f"Early stopping triggered after {patience} epochs with no improvement.")
            break

    logging.info(f"Training finished. Best validation loss: {best_val_loss:.4f}")

    return {
        'history': history,
        'best_model_path': checkpoint_path
    }


# Task 15: Regime-Specific Training Orchestration

def _get_model_and_features_for_run(
    model_type: str,
    regime_name: str,
    split_name: str,
    study_config: Dict[str, Any],
    data_splits: DataSplits,
    tfidf_features: TfidfFeatures,
    embedding_features: EmbeddingFeatures,
    combined_features: CombinedFeatures,
    tokenizer: PreTrainedTokenizerBase
) -> Tuple[nn.Module, Union[np.ndarray, Dict[str, np.ndarray]], np.ndarray]:
    """
    Internal helper to select the correct model class and feature set for a training run.
    This acts as a factory for models and their corresponding data.
    """
    # --- Select Model Class ---
    model_classes = {
        'lstm': LSTMRegressionModel,
        'text_transformer': TextTransformerRegressionModel,
        'feature_transformer': FeatureEnhancedMLP
    }
    if model_type not in model_classes:
        raise ValueError(f"Unknown model_type: {model_type}")

    # Instantiate the correct model with its specific configuration.
    model_config = study_config['model_training']['architectures'][model_type]
    model = model_classes[model_type](model_config)

    # --- Select Corresponding Features and Targets ---
    # Get the target values for the current split.
    targets = data_splits[regime_name][split_name]['target_return'].values

    # Select the feature set based on the model type.
    if model_type == 'lstm':
        # LSTM model uses TF-IDF features.
        features = tfidf_features[regime_name][split_name].toarray()
    elif model_type == 'feature_transformer':
        # Feature-enhanced model uses the combined features.
        features = combined_features[regime_name][split_name]
    elif model_type == 'text_transformer':
        # Text transformer requires tokenized text.
        text_corpus = data_splits[regime_name][split_name]['aggregated_text'].tolist()
        features = tokenizer(
            text_corpus,
            max_length=512,
            padding='max_length',
            truncation=True,
            return_tensors='np' # Return NumPy arrays for the Dataset class
        )
    else:
        # This case is already handled, but included for logical completeness.
        raise ValueError(f"Feature selection logic not implemented for model_type: {model_type}")

    return model, features, targets


def run_regime_specific_training_pipeline(
    data_splits: DataSplits,
    tfidf_features: TfidfFeatures,
    embedding_features: EmbeddingFeatures,
    combined_features: CombinedFeatures,
    study_config: Dict[str, Any],
    base_checkpoint_dir: str = "checkpoints",
    force_retrain: bool = False,
    test_mode: bool = False
) -> Dict[str, Any]:
    """
    Orchestrates the entire regime-specific training pipeline for all models.

    This master function iterates through each regime and each model architecture
    defined in the study configuration. For each of the 12 combinations, it:
    1. Sets up a reproducible training environment.
    2. Selects the correct model, features, and data.
    3. Configures DataLoaders, optimizer, and loss function.
    4. Executes the full training loop with validation, checkpointing, and early stopping.
    5. Stores the results (path to best model and training history).

    Args:
        data_splits: The nested dictionary of data splits.
        tfidf_features: The nested dictionary of TF-IDF features.
        embedding_features: The nested dictionary of sentence embedding features.
        combined_features: The nested dictionary of combined features.
        study_config: The complete study configuration dictionary.
        base_checkpoint_dir: The root directory to save model checkpoints.
        force_retrain: If True, retrains models even if a checkpoint exists.

    Returns:
        A nested dictionary containing the results of all training runs.
        Structure: {regime: {model_type: {'best_model_path': ..., 'history': ...}}}
    """
    logging.info("====== Starting Full Regime-Specific Training Pipeline ======")

    # --- Initialize environment and results dictionary ---
    # Setup a reproducible environment. The same seed is used for all runs for consistency.
    device = setup_training_environment(seed=42)
    # This dictionary will store the final results of all 12 training runs.
    all_training_results = {regime: {} for regime in data_splits.keys()}

    # --- Pre-load the tokenizer for the text transformer model ---
    # This is done once to avoid repeated loading inside the loop.
    tokenizer = None
    architectures = study_config['model_training']['architectures']
    if 'text_transformer' in architectures:
        tokenizer_id = architectures['text_transformer']['base_model_identifier']
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)
    else:
        logging.info("Text transformer not in selected architectures. Skipping tokenizer pre-load.")

    # --- Main Experimental Loop: Iterate through Regimes and Models ---
    for regime_name in data_splits.keys():
        for model_type in study_config['model_training']['architectures'].keys():

            logging.info(f"\n--- Starting Training Run: [Regime: {regime_name}] - [Model: {model_type}] ---")

            # --- Step 1: Setup Checkpoint Path and Check for Existing Model ---
            # Define a systematic path for saving the model checkpoint.
            checkpoint_path = Path(base_checkpoint_dir) / regime_name / f"{model_type}_best.pth"

            # Idempotency: Skip training if the model already exists and not forcing retrain.
            if checkpoint_path.exists() and not force_retrain:
                logging.info(f"Checkpoint found at '{checkpoint_path}'. Skipping training.")
                # Store the existing path and a placeholder for history.
                all_training_results[regime_name][model_type] = {
                    'best_model_path': str(checkpoint_path),
                    'history': 'Skipped; loaded from checkpoint.'
                }
                continue

            with mlflow.start_run(run_name=f"{regime_name}_{model_type}"):
                mlflow.log_params({
                    "regime": regime_name,
                    "model_type": model_type,
                    "batch_size": study_config['model_training']['global_params']['batch_size'],
                    "learning_rate": study_config['model_training']['global_params']['learning_rate']
                })
            
                # --- Step 2: Instantiate Model and Prepare Data ---
                # Use the factory helper to get the correct model and features.
                model, train_features, train_targets = _get_model_and_features_for_run(
                    model_type, regime_name, 'training', study_config, data_splits,
                    tfidf_features, embedding_features, combined_features, tokenizer
                )
                _, val_features, val_targets = _get_model_and_features_for_run(
                    model_type, regime_name, 'validation', study_config, data_splits,
                    tfidf_features, embedding_features, combined_features, tokenizer
                )
    
                # Move the model to the configured compute device.
                model.to(device)
    
                # --- Step 3: Create DataLoaders ---
                # Configure DataLoaders for training and validation sets.
                train_loader = create_dataloaders(
                    train_features, train_targets, model_type,
                    batch_size=study_config['model_training']['global_params']['batch_size'],
                    shuffle=True
                )
                val_loader = create_dataloaders(
                    val_features, val_targets, model_type,
                    batch_size=study_config['model_training']['global_params']['batch_size'],
                    shuffle=False
                )
    
                # --- Step 4: Setup Optimization Components ---
                # Configure the loss function, optimizer, and scheduler for this model.
                optimization_components = setup_optimization_components(
                    model, study_config['model_training']['global_params']
                )
    
                # --- Step 5: Execute the Training Orchestrator ---
                # Delegate the actual training process to the function from Task 14.
                training_result = run_training_orchestrator(
                    model=model,
                    optimization_components=optimization_components,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    num_epochs=50,  # A reasonable maximum number of epochs.
                    patience=5,     # Standard patience for early stopping.
                    checkpoint_path=checkpoint_path
                )
                
                # Log metrics and artifacts
                best_val_loss = training_result['history']['val_loss'][-1] if training_result['history']['val_loss'] else float('inf')
                mlflow.log_metric("best_val_loss", best_val_loss)
                mlflow.log_artifact(str(checkpoint_path))

            # --- Step 6: Store Results ---
            # Save the training history and the path to the best model.
            all_training_results[regime_name][model_type] = training_result

            logging.info(f"--- Finished Training Run: [Regime: {regime_name}] - [Model: {model_type}] ---")
            if test_mode:
                logging.info("Test mode: stopping after first model configuration.")
                return all_training_results
        if test_mode: break
    return all_training_results


# Task 16: Model Loading and Inference Setup

def generate_predictions_for_split(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> np.ndarray:
    """
    Generates predictions for a given dataset using a trained model.
    """
    model.eval()
    all_predictions = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Generating Predictions", leave=False):
            features, _ = _handle_batch_input(batch, device)

            if isinstance(features, dict):
                predictions = model(**features)
            else:
                predictions = model(features)

            all_predictions.append(predictions.cpu().numpy())

    predictions_array = np.vstack(all_predictions)
    return predictions_array.flatten()


def run_inference_pipeline(
    training_results: Dict[str, Any],
    data_splits: DataSplits,
    tfidf_features: TfidfFeatures,
    embedding_features: EmbeddingFeatures,
    combined_features: CombinedFeatures,
    study_config: Dict[str, Any]
) -> pd.DataFrame:
    """
    Orchestrates the entire inference pipeline for all trained models.
    """
    logging.info("====== Starting Full Inference Pipeline ======")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = None
    architectures = study_config['model_training']['architectures']
    if 'text_transformer' in architectures:
        tokenizer_id = architectures['text_transformer']['base_model_identifier']
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_id)

    all_results_dfs = []

    for regime_name, model_runs in training_results.items():
        for model_type, run_result in model_runs.items():

            logging.info(f"\n--- Generating Predictions for: [Regime: {regime_name}] - [Model: {model_type}] ---")

            checkpoint_path = run_result['best_model_path']
            if not Path(checkpoint_path).exists():
                logging.warning(f"Checkpoint not found for {regime_name}-{model_type} at {checkpoint_path}. Skipping.")
                continue

            model_config = study_config['model_training']['architectures'][model_type]
            model_classes = {
                'lstm': LSTMRegressionModel,
                'text_transformer': TextTransformerRegressionModel,
                'feature_transformer': FeatureEnhancedMLP
            }
            model = model_classes[model_type](model_config)

            model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
            model.to(device)
            model.eval()

            # Note: Using 'testing' not 'test' as data_splits uses 'testing'
            test_df = data_splits[regime_name]['testing']
            if test_df.empty:
                logging.warning(f"Test set for {regime_name}-{model_type} is empty. Skipping.")
                continue

            _, test_features, test_targets = _get_model_and_features_for_run(
                model_type, regime_name, 'testing', study_config, data_splits,
                tfidf_features, embedding_features, combined_features, tokenizer
            )

            test_loader = create_dataloaders(
                test_features, test_targets, model_type,
                batch_size=study_config['model_training']['global_params']['batch_size'] * 2,
                shuffle=False
            )

            predictions = generate_predictions_for_split(model, test_loader, device)

            result_df = test_df.copy()
            result_df['model_type'] = model_type
            result_df['prediction'] = predictions
            result_df = result_df.rename(columns={'target_return': 'ground_truth'})
            
            # Predict quality diagnostics (Task 18 notebook equivalent)
            result_df['squared_error'] = (result_df['prediction'] - result_df['ground_truth']) ** 2
            result_df['absolute_error'] = (result_df['prediction'] - result_df['ground_truth']).abs()
            result_df['directional_accuracy'] = np.sign(result_df['prediction']) == np.sign(result_df['ground_truth'])

            all_results_dfs.append(result_df)

            logging.info(f"Generated {len(predictions)} predictions.")

    if not all_results_dfs:
        logging.warning("No predictions were generated. Returning an empty DataFrame.")
        return pd.DataFrame()

    final_predictions_df = pd.concat(all_results_dfs)

    logging.info("\n====== Full Inference Pipeline Finished. ======")
    logging.info(f"Total predictions generated: {len(final_predictions_df)}")

    return final_predictions_df

