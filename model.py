import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, AutoConfig

class MultiLingualFakeNewsDetector(nn.Module):
    """
    Multi-lingual Fake News Detection Model using pre-trained transformer
    Supports English and Hindi languages
    """
    def __init__(self, model_name='xlm-roberta-base', num_classes=2, dropout_rate=0.3):
        """
        Initialize the model
        
        Args:
            model_name: Pre-trained transformer model name
            num_classes: Number of output classes (2 for binary classification: fake/real)
            dropout_rate: Dropout rate for regularization
        """
        super(MultiLingualFakeNewsDetector, self).__init__()
        
        # Load pre-trained transformer model
        self.transformer = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Get hidden size from transformer config
        hidden_size = self.config.hidden_size
        
        # Classification head with multiple layers
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_size, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            input_ids: Token IDs from tokenizer
            attention_mask: Attention mask for padding
            
        Returns:
            logits: Raw predictions
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation (first token)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Pass through classification head
        logits = self.classifier(pooled_output)
        
        return logits
    
    def predict(self, input_ids, attention_mask):
        """
        Make predictions with probabilities
        
        Args:
            input_ids: Token IDs from tokenizer
            attention_mask: Attention mask for padding
            
        Returns:
            predictions: Class predictions (0 or 1)
            probabilities: Probability scores for each class
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
        
        return predictions, probabilities


class BiLSTMFakeNewsDetector(nn.Module):
    """
    Alternative model using BiLSTM with transformer embeddings
    Good for sequence modeling
    """
    def __init__(self, model_name='xlm-roberta-base', num_classes=2, 
                 lstm_hidden_size=256, lstm_layers=2, dropout_rate=0.3):
        """
        Initialize BiLSTM model
        
        Args:
            model_name: Pre-trained transformer model name
            num_classes: Number of output classes
            lstm_hidden_size: Hidden size for LSTM layers
            lstm_layers: Number of LSTM layers
            dropout_rate: Dropout rate
        """
        super(BiLSTMFakeNewsDetector, self).__init__()
        
        # Load pre-trained transformer for embeddings
        self.transformer = AutoModel.from_pretrained(model_name)
        self.config = AutoConfig.from_pretrained(model_name)
        
        # Freeze transformer parameters (use only as feature extractor)
        for param in self.transformer.parameters():
            param.requires_grad = False
        
        hidden_size = self.config.hidden_size
        
        # BiLSTM layers
        self.lstm = nn.LSTM(
            hidden_size,
            lstm_hidden_size,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout_rate if lstm_layers > 1 else 0
        )
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(lstm_hidden_size * 2, 256),  # *2 for bidirectional
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, input_ids, attention_mask):
        """Forward pass"""
        # Get transformer embeddings
        with torch.no_grad():
            outputs = self.transformer(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        
        # Get sequence output
        sequence_output = outputs.last_hidden_state
        
        # Pass through BiLSTM
        lstm_output, (hidden, cell) = self.lstm(sequence_output)
        
        # Use last hidden state (concatenate forward and backward)
        hidden_concat = torch.cat((hidden[-2], hidden[-1]), dim=1)
        
        # Classification
        logits = self.classifier(hidden_concat)
        
        return logits
    
    def predict(self, input_ids, attention_mask):
        """Make predictions"""
        self.eval()
        with torch.no_grad():
            logits = self.forward(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            predictions = torch.argmax(probabilities, dim=1)
        
        return predictions, probabilities


def load_model(model_path, model_type='transformer', device='cpu'):
    """
    Load a trained model from checkpoint
    
    Args:
        model_path: Path to model checkpoint
        model_type: Type of model ('transformer' or 'bilstm')
        device: Device to load model on
        
    Returns:
        model: Loaded model
        tokenizer: Corresponding tokenizer
    """
    model_name = 'xlm-roberta-base'
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Initialize model
    if model_type == 'transformer':
        model = MultiLingualFakeNewsDetector(model_name=model_name)
    else:
        model = BiLSTMFakeNewsDetector(model_name=model_name)
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, tokenizer


def get_model_info(model):
    """
    Get information about model architecture and parameters
    
    Args:
        model: PyTorch model
        
    Returns:
        dict: Model information
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)  # Assuming float32
    }


if __name__ == "__main__":
    # Test model initialization
    print("Testing Multi-Lingual Fake News Detection Model")
    print("=" * 60)
    
    # Initialize model
    model = MultiLingualFakeNewsDetector()
    
    # Get model info
    info = get_model_info(model)
    print("\nModel Information:")
    print(f"Total Parameters: {info['total_parameters']:,}")
    print(f"Trainable Parameters: {info['trainable_parameters']:,}")
    print(f"Model Size: {info['model_size_mb']:.2f} MB")
    
    # Test with dummy input
    print("\nTesting forward pass...")
    batch_size = 4
    seq_length = 128
    
    dummy_input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    dummy_attention_mask = torch.ones((batch_size, seq_length))
    
    output = model(dummy_input_ids, dummy_attention_mask)
    print(f"Input shape: {dummy_input_ids.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output: {output}")
    
    print("\n" + "=" * 60)
    print("Model test completed successfully!")
