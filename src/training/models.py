from __future__ import annotations
import logging
import torch
import torch.nn as nn
from typing import Dict, Any, Tuple, List, Optional, Union
from transformers import AutoModel, DistilBertModel, PreTrainedModel

# Task 10: LSTM Architecture Specification

class LSTMRegressionModel(nn.Module):
    """
    An LSTM-based regression model for predicting stock returns from TF-IDF features.

    This model architecture is designed as specified in the research paper. It
    treats the static TF-IDF vector for a given day as a sequence of length 1.
    The architecture consists of a single LSTM layer followed by a dropout layer
    and a final linear layer for regression output.

    Attributes:
        input_size (int): The dimensionality of the input features (e.g., 2000 for TF-IDF).
        hidden_size (int): The number of features in the LSTM hidden state.
        dropout_rate (float): The dropout probability.
        lstm (nn.LSTM): The core LSTM layer.
        dropout (nn.Dropout): The dropout layer for regularization.
        regressor (nn.Linear): The final linear layer for outputting a single regression value.
    """
    def __init__(self, model_config: Dict[str, Any]):
        """
        Initializes the LSTMRegressionModel with parameters from a configuration dictionary.

        Args:
            model_config: A dictionary containing the model's hyperparameters:
                          'input_size', 'hidden_size', and 'dropout'.

        Raises:
            KeyError: If a required key is missing from the model_config.
        """
        # Call the constructor of the parent class (nn.Module).
        super().__init__()

        # --- Parameter Extraction and Validation ---
        try:
            # The number of features in the input TF-IDF vector.
            self.input_size: int = model_config['input_size']
            # The dimensionality of the LSTM's hidden state.
            self.hidden_size: int = model_config['hidden_size']
            # The probability for the dropout layer.
            self.dropout_rate: float = model_config['dropout']
        except KeyError as e:
            raise KeyError(f"Missing required key in model_config: {e}")

        # --- Step 1: Define LSTM Network Components ---
        # The core LSTM layer.
        # `input_size`: The number of expected features in the input x.
        # `hidden_size`: The number of features in the hidden state h.
        # `num_layers`: Number of recurrent layers.
        # `batch_first=True`: This crucial argument means the input and output
        # tensors are provided as (batch, seq, feature), which is the standard
        # for PyTorch data loaders.
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=1,
            batch_first=True
        )

        # A dropout layer for regularization, applied to the LSTM's output.
        self.dropout = nn.Dropout(p=self.dropout_rate)

        # The final linear layer (regression head).
        # It maps the LSTM's hidden state to a single output value (the predicted return).
        self.regressor = nn.Linear(
            in_features=self.hidden_size,
            out_features=1
        )

        # --- Step 3: Configure Weight Initialization ---
        # Apply a custom weight initialization scheme for better training stability.
        self._init_weights()

        logging.info("LSTMRegressionModel initialized successfully.")
        logging.info(f"  - Input Size: {self.input_size}")
        logging.info(f"  - Hidden Size: {self.hidden_size}")
        logging.info(f"  - Dropout Rate: {self.dropout_rate}")

    def _init_weights(self) -> None:
        """
        Applies a custom weight initialization scheme to the model's layers.
        """
        # Iterate through all modules (layers) in the network.
        for module in self.modules():
            # Check if the module is a Linear layer.
            if isinstance(module, nn.Linear):
                # Apply Xavier uniform initialization to the weights. This is a
                # standard practice for layers with linear or no activation.
                nn.init.xavier_uniform_(module.weight)
                # Initialize the bias to zero.
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            # Check if the module is an LSTM layer.
            elif isinstance(module, nn.LSTM):
                # Iterate through all named parameters of the LSTM.
                for name, param in module.named_parameters():
                    # Initialize weight matrices (e.g., 'weight_ih_l0').
                    if 'weight' in name:
                        nn.init.xavier_uniform_(param)
                    # Initialize bias vectors (e.g., 'bias_hh_l0').
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the model.

        Args:
            x: The input tensor of TF-IDF features.
               Shape: (batch_size, input_size), e.g., (64, 2000).

        Returns:
            The output tensor of predicted returns.
               Shape: (batch_size, 1), e.g., (64, 1).
        """
        # --- Input Shape Validation ---
        # A robust check to ensure the input data has the correct dimensions.
        if x.dim() != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input of shape (batch_size, {self.input_size}), "
                f"but got {x.shape}."
            )

        # --- Step 2: Implement LSTM Forward Pass Logic ---
        # 1. Reshape the input for the LSTM layer.
        # The LSTM expects a 3D tensor: (batch, seq_len, features).
        # Since our TF-IDF vector is a static feature set for one time step,
        # we treat it as a sequence of length 1.
        # Shape change: (batch_size, 2000) -> (batch_size, 1, 2000).
        x_reshaped = x.unsqueeze(1)

        # 2. Pass the reshaped tensor through the LSTM.
        # We don't need the final hidden/cell states `(h_n, c_n)` for this architecture.
        # `lstm_out` will contain the hidden state for each element in the sequence.
        # Shape of lstm_out: (batch_size, 1, hidden_size), e.g., (64, 1, 256).
        lstm_out, _ = self.lstm(x_reshaped)

        # 3. Extract the final hidden state.
        # Since our sequence length is 1, we take the output from the first (and only) time step.
        # The slice `[:, -1, :]` is a robust way to get the last time step's output.
        # Shape change: (batch_size, 1, 256) -> (batch_size, 256).
        last_hidden_state = lstm_out[:, -1, :]

        # 4. Apply dropout for regularization.
        # Shape remains: (batch_size, 256).
        regularized_hidden_state = self.dropout(last_hidden_state)

        # 5. Pass the result through the final linear regressor.
        # Shape change: (batch_size, 256) -> (batch_size, 1).
        prediction = self.regressor(regularized_hidden_state)

        return prediction


# Task 11: Text Transformer Architecture Specification

class TextTransformerRegressionModel(nn.Module):
    """
    A Transformer-based regression model for predicting stock returns from raw text.

    This model leverages a pre-trained DistilBERT model as its core feature
    extractor. It fine-tunes the entire transformer and adds a custom two-layer
    MLP regression head on top of the [CLS] token representation to predict a
    single continuous value.

    Attributes:
        base_model_identifier (str): The HuggingFace identifier for the base model.
        dropout_rate (float): The dropout probability for the regression head.
        distilbert (PreTrainedModel): The pre-trained DistilBERT base model.
        pre_classifier (nn.Linear): The first linear layer of the regression head.
        relu (nn.ReLU): The ReLU activation function.
        dropout (nn.Dropout): The dropout layer for regularization.
        regressor (nn.Linear): The final output linear layer.
    """
    def __init__(self, model_config: Dict[str, Any]):
        """
        Initializes the TextTransformerRegressionModel.

        Args:
            model_config: A dictionary containing the model's hyperparameters:
                          'base_model_identifier', 'hidden_size', and 'dropout'.

        Raises:
            KeyError: If a required key is missing from the model_config.
            RuntimeError: If the pre-trained model cannot be loaded.
        """
        # Call the constructor of the parent class (nn.Module).
        super().__init__()

        # --- Parameter Extraction and Validation ---
        try:
            # The HuggingFace identifier for the pre-trained model.
            self.base_model_identifier: str = model_config['base_model_identifier']
            # The dropout probability for the regression head.
            self.dropout_rate: float = model_config['dropout']
            # The hidden size of the transformer's output.
            self.transformer_hidden_size: int = model_config['hidden_size']
        except KeyError as e:
            raise KeyError(f"Missing required key in model_config: {e}")

        # --- Step 1: Define Transformer Network Components ---
        try:
            # Load the pre-trained DistilBERT model from HuggingFace.
            # This downloads and caches the model weights and configuration.
            self.distilbert: PreTrainedModel = DistilBertModel.from_pretrained(
                self.base_model_identifier
            )
        except Exception as e:
            # Provide a clear error if the model fails to load.
            raise RuntimeError(
                f"Failed to load pre-trained model '{self.base_model_identifier}'. "
                f"Check model name and network connection. Original error: {e}"
            )

        # --- Define the custom regression head ---
        # A two-layer MLP is a robust choice for mapping the complex text
        # representation to a single regression output.

        # First linear layer: maps DistilBERT output to an intermediate dimension.
        self.pre_classifier = nn.Linear(self.transformer_hidden_size, 256)

        # ReLU activation function.
        self.relu = nn.ReLU()

        # Dropout layer for regularization, applied to the [CLS] token representation.
        self.dropout = nn.Dropout(p=self.dropout_rate)

        # Final linear layer: maps the intermediate dimension to the single output value.
        self.regressor = nn.Linear(256, 1)

        # Note: For fine-tuning, we do not apply a custom weight initialization
        # to the pre-trained distilbert part. We only initialize the new layers
        # (the regression head).
        self._init_head_weights()

        logging.info("TextTransformerRegressionModel initialized successfully.")
        logging.info(f"  - Base Model: {self.base_model_identifier}")
        logging.info(f"  - Transformer Hidden Size: {self.transformer_hidden_size}")
        logging.info(f"  - Dropout Rate: {self.dropout_rate}")

    def _init_head_weights(self) -> None:
        """
        Initializes the weights of the custom regression head layers.
        """
        # Apply Xavier uniform initialization to the first linear layer.
        nn.init.xavier_uniform_(self.pre_classifier.weight)
        # Initialize its bias to zero.
        nn.init.constant_(self.pre_classifier.bias, 0)

        # Apply Xavier uniform initialization to the final regressor layer.
        nn.init.xavier_uniform_(self.regressor.weight)
        # Initialize its bias to zero.
        nn.init.constant_(self.regressor.bias, 0)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        Defines the forward pass of the model.

        Args:
            input_ids: A tensor of token IDs.
                       Shape: (batch_size, sequence_length).
            attention_mask: A tensor of attention masks (1 for real tokens,
                            0 for padding).
                            Shape: (batch_size, sequence_length).

        Returns:
            The output tensor of predicted returns.
               Shape: (batch_size, 1).
        """
        # --- Step 3: Implement Transformer Forward Pass ---
        # 1. Pass inputs through the base DistilBERT model.
        # The attention_mask ensures that the model does not perform attention
        # on padded tokens, which is critical for correctness.
        distilbert_output = self.distilbert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # 2. Extract the [CLS] token representation.
        # The `last_hidden_state` contains the output embeddings for all tokens
        # in the sequence. For classification/regression, we use the state of
        # the first token, the [CLS] token.
        # Shape of last_hidden_state: (batch_size, sequence_length, hidden_size).
        # We slice `[:, 0, :]` to get the [CLS] token for each item in the batch.
        # Shape of cls_token_state: (batch_size, hidden_size), e.g., (64, 768).
        cls_token_state = distilbert_output.last_hidden_state[:, 0, :]

        # 3. Apply dropout to the [CLS] token representation for regularization.
        # Shape remains: (batch_size, 768).
        regularized_cls_token = self.dropout(cls_token_state)

        # 4. Pass the representation through the custom regression head.
        # Shape change: (batch_size, 768) -> (batch_size, 256).
        intermediate_output = self.pre_classifier(regularized_cls_token)
        # Apply ReLU activation.
        intermediate_output = self.relu(intermediate_output)

        # Shape change: (batch_size, 256) -> (batch_size, 1).
        prediction = self.regressor(intermediate_output)

        return prediction


# Task 12: Feature-Enhanced Transformer Architecture Specification

class FeatureEnhancedMLP(nn.Module):
    """
    An MLP model for predicting returns from combined TF-IDF and embedding features.

    This model, referred to as the "Feature-based Transformer" in the paper,
    is implemented as a Multi-Layer Perceptron (MLP). It processes the static,
    concatenated vector of sparse (TF-IDF) and dense (sentence embedding)
    features through a simple but effective neural network architecture.

    The architecture consists of:
    1. A hidden layer mapping the combined features to a smaller dimension.
    2. A ReLU activation function.
    3. A dropout layer for regularization.
    4. A final linear layer for regression output.

    Attributes:
        input_size (int): The dimensionality of the concatenated input features (e.g., 2384).
        hidden_size (int): The number of neurons in the hidden layer.
        dropout_rate (float): The dropout probability.
        hidden_layer (nn.Linear): The first linear layer mapping input to hidden size.
        activation (nn.ReLU): The non-linear activation function.
        dropout (nn.Dropout): The dropout layer for regularization.
        regressor (nn.Linear): The final output linear layer.
    """
    def __init__(self, model_config: Dict[str, Any]):
        """
        Initializes the FeatureEnhancedMLP with parameters from a configuration dictionary.

        Args:
            model_config: A dictionary containing the model's hyperparameters:
                          'input_size', 'hidden_size', and 'dropout'.

        Raises:
            KeyError: If a required key is missing from the model_config.
        """
        # Call the constructor of the parent class (nn.Module).
        super().__init__()

        # --- Parameter Extraction and Validation ---
        try:
            # The number of features in the concatenated input vector.
            self.input_size: int = model_config['input_size']
            # The number of neurons in the hidden layer.
            self.hidden_size: int = model_config['hidden_size']
            # The probability for the dropout layer.
            self.dropout_rate: float = model_config['dropout']
        except KeyError as e:
            raise KeyError(f"Missing required key in model_config: {e}")

        # --- Step 1: Define MLP Architecture Components ---
        # A sequential container for a clean, readable architecture definition.
        self.network = nn.Sequential(
            # First linear layer: maps the input vector to the hidden dimension.
            nn.Linear(self.input_size, self.hidden_size),
            # ReLU activation function to introduce non-linearity.
            nn.ReLU(),
            # Dropout layer for regularization to prevent overfitting.
            nn.Dropout(self.dropout_rate),
            # Final linear layer: maps the hidden representation to a single output value.
            nn.Linear(self.hidden_size, 1)
        )

        # --- Step 3: Configure Weight Initialization ---
        # Apply a custom weight initialization scheme.
        self._init_weights()

        logging.info("FeatureEnhancedMLP initialized successfully.")
        logging.info(f"  - Input Size: {self.input_size}")
        logging.info(f"  - Hidden Size: {self.hidden_size}")
        logging.info(f"  - Dropout Rate: {self.dropout_rate}")

    def _init_weights(self) -> None:
        """
        Applies a custom weight initialization scheme to the model's layers.
        """
        # Iterate through all modules (layers) in the network.
        for module in self.network.modules():
            # Check if the module is a Linear layer.
            if isinstance(module, nn.Linear):
                # Use He (Kaiming) initialization for the weights of layers
                # that are followed by a ReLU activation. This is theoretically
                # sound as it preserves variance through the activation.
                if module.out_features == self.hidden_size:
                    nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
                # Use Xavier (Glorot) initialization for the final output layer,
                # which has a linear activation.
                else:
                    nn.init.xavier_uniform_(module.weight)

                # Initialize all biases to zero.
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Defines the forward pass of the model.

        Args:
            x: The input tensor of concatenated features.
               Shape: (batch_size, input_size), e.g., (64, 2384).

        Returns:
            The output tensor of predicted returns.
               Shape: (batch_size, 1), e.g., (64, 1).
        """
        # --- Input Shape Validation ---
        # A robust check to ensure the input data has the correct dimensions.
        if x.dim() != 2 or x.shape[1] != self.input_size:
            raise ValueError(
                f"Expected input of shape (batch_size, {self.input_size}), "
                f"but got {x.shape}."
            )

        # --- Step 2: Implement MLP Forward Pass ---
        # The forward pass is a simple, sequential execution of the defined network.
        # Shape flow: (batch, 2384) -> (batch, 256) -> (batch, 1).
        prediction = self.network(x)

        return prediction

