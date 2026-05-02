import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import os
import json
from datetime import datetime

from model import MultiLingualFakeNewsDetector, BiLSTMFakeNewsDetector


class FakeNewsDataset(Dataset):
    """Custom Dataset for Fake News Detection"""
    
    def __init__(self, texts, labels, tokenizer, max_length=256):
        """
        Initialize dataset
        
        Args:
            texts: List of text samples
            labels: List of labels (0 for real, 1 for fake)
            tokenizer: Tokenizer for encoding texts
            max_length: Maximum sequence length
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


def load_datasets(english_path, hindi_path, combine=True):
    """
    Load English and Hindi datasets
    
    Args:
        english_path: Path to English dataset CSV
        hindi_path: Path to Hindi dataset CSV
        combine: Whether to combine both datasets
        
    Returns:
        DataFrame or tuple of DataFrames
    """
    print("Loading datasets...")
    
    # Load English dataset
    df_english = pd.read_csv(english_path)
    print(f"English dataset: {len(df_english)} samples")
    print(f"  - Real news: {len(df_english[df_english['label']==0])}")
    print(f"  - Fake news: {len(df_english[df_english['label']==1])}")
    
    # Load Hindi dataset
    df_hindi = pd.read_csv(hindi_path)
    print(f"Hindi dataset: {len(df_hindi)} samples")
    print(f"  - Real news: {len(df_hindi[df_hindi['label']==0])}")
    print(f"  - Fake news: {len(df_hindi[df_hindi['label']==1])}")
    
    if combine:
        # Combine datasets
        df_combined = pd.concat([df_english, df_hindi], ignore_index=True)
        df_combined = df_combined.sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"\nCombined dataset: {len(df_combined)} samples")
        return df_combined
    else:
        return df_english, df_hindi


def prepare_data_loaders(df, tokenizer, batch_size=16, max_length=256, test_size=0.2, val_size=0.1):
    """
    Prepare train, validation, and test data loaders
    
    Args:
        df: DataFrame with 'text' and 'label' columns
        tokenizer: Tokenizer for encoding
        batch_size: Batch size for training
        max_length: Maximum sequence length
        test_size: Proportion of data for testing
        val_size: Proportion of training data for validation
        
    Returns:
        train_loader, val_loader, test_loader
    """
    print("\nPreparing data loaders...")
    
    # Split into train+val and test
    train_val_texts, test_texts, train_val_labels, test_labels = train_test_split(
        df['text'].values,
        df['label'].values,
        test_size=test_size,
        random_state=42,
        stratify=df['label'].values
    )
    
    # Split train+val into train and val
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_val_texts,
        train_val_labels,
        test_size=val_size,
        random_state=42,
        stratify=train_val_labels
    )
    
    print(f"Train samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    print(f"Test samples: {len(test_texts)}")
    
    # Create datasets
    train_dataset = FakeNewsDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = FakeNewsDataset(val_texts, val_labels, tokenizer, max_length)
    test_dataset = FakeNewsDataset(test_texts, test_labels, tokenizer, max_length)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def train_epoch(model, data_loader, optimizer, scheduler, device, criterion):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    predictions = []
    true_labels = []
    
    progress_bar = tqdm(data_loader, desc='Training')
    
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        outputs = model(input_ids, attention_mask)
        loss = criterion(outputs, labels)
        
        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        
        # Track metrics
        total_loss += loss.item()
        preds = torch.argmax(outputs, dim=1)
        predictions.extend(preds.cpu().numpy())
        true_labels.extend(labels.cpu().numpy())
        
        # Update progress bar
        progress_bar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(true_labels, predictions)
    
    return avg_loss, accuracy


def evaluate(model, data_loader, device, criterion):
    """Evaluate model"""
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(data_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            outputs = model(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(data_loader)
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, predictions, average='binary'
    )
    
    return avg_loss, accuracy, precision, recall, f1, predictions, true_labels


def plot_training_history(history, save_path='training_history.png'):
    """Plot training history"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot loss
    axes[0].plot(history['train_loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot accuracy
    axes[1].plot(history['train_acc'], label='Train Accuracy')
    axes[1].plot(history['val_acc'], label='Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('Training and Validation Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to {save_path}")


def plot_confusion_matrix(true_labels, predictions, save_path='confusion_matrix.png'):
    """Plot confusion matrix"""
    cm = confusion_matrix(true_labels, predictions)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Real', 'Fake'],
                yticklabels=['Real', 'Fake'])
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to {save_path}")


def train_model(config):
    """
    Main training function
    
    Args:
        config: Dictionary with training configuration
    """
    print("="*60)
    print("Multi-Lingual Fake News Detection - Training")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Load datasets
    df = load_datasets(
        config['english_dataset_path'],
        config['hindi_dataset_path'],
        combine=True
    )
    
    # Initialize tokenizer
    print(f"\nLoading tokenizer: {config['model_name']}")
    tokenizer = AutoTokenizer.from_pretrained(config['model_name'])
    
    # Prepare data loaders
    train_loader, val_loader, test_loader = prepare_data_loaders(
        df, tokenizer,
        batch_size=config['batch_size'],
        max_length=config['max_length'],
        test_size=config['test_size'],
        val_size=config['val_size']
    )
    
    # Initialize model
    print(f"\nInitializing model: {config['model_type']}")
    if config['model_type'] == 'transformer':
        model = MultiLingualFakeNewsDetector(
            model_name=config['model_name'],
            dropout_rate=config['dropout_rate']
        )
    else:
        model = BiLSTMFakeNewsDetector(
            model_name=config['model_name'],
            dropout_rate=config['dropout_rate']
        )
    
    model.to(device)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    total_steps = len(train_loader) * config['num_epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0
    best_model_path = 'best_model.pt'
    
    # Training loop
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    
    for epoch in range(config['num_epochs']):
        print(f"\nEpoch {epoch + 1}/{config['num_epochs']}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, criterion
        )
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1, _, _ = evaluate(
            model, val_loader, device, criterion
        )
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        print(f"Val Precision: {val_precision:.4f} | Val Recall: {val_recall:.4f} | Val F1: {val_f1:.4f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'config': config
            }, best_model_path)
            print(f"[OK] Best model saved (Val Acc: {val_acc:.4f})")
    
    # Load best model for final evaluation
    print("\n" + "="*60)
    print("Final Evaluation on Test Set")
    print("="*60)
    
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc, test_precision, test_recall, test_f1, predictions, true_labels = evaluate(
        model, test_loader, device, criterion
    )
    
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test F1-Score: {test_f1:.4f}")
    
    # Classification report
    print("\n" + "="*60)
    print("Classification Report")
    print("="*60)
    print(classification_report(true_labels, predictions, 
                                target_names=['Real News', 'Fake News']))
    
    # Plot results
    plot_training_history(history)
    plot_confusion_matrix(true_labels, predictions)
    
    # Save final results
    results = {
        'test_accuracy': float(test_acc),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'test_f1': float(test_f1),
        'best_val_accuracy': float(best_val_acc),
        'config': config,
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open('training_results.json', 'w') as f:
        json.dump(results, f, indent=4)
    
    print("\n" + "="*60)
    print("Training completed successfully!")
    print(f"Best model saved to: {best_model_path}")
    print(f"Results saved to: training_results.json")
    print("="*60)


if __name__ == "__main__":
    # Training configuration
    config = {
        'english_dataset_path': 'english_fake_news_dataset.csv',
        'hindi_dataset_path': 'hindi_fake_news_dataset.csv',
        'model_name': 'xlm-roberta-base',  # Multi-lingual model
        'model_type': 'transformer',  # or 'bilstm'
        'batch_size': 16,
        'max_length': 256,
        'num_epochs': 5,
        'learning_rate': 2e-5,
        'weight_decay': 0.01,
        'dropout_rate': 0.3,
        'test_size': 0.2,
        'val_size': 0.1
    }
    
    # Train model
    train_model(config)
