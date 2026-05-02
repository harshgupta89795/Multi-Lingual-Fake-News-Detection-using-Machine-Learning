# Multi-Lingual Fake News Detection

A sophisticated deep learning system for detecting fake news in both **English** and **Hindi** languages using state-of-the-art transformer models.

## 🌟 Features

- **Multi-lingual Support**: Works with both English and Hindi text
- **High Accuracy**: Uses XLM-RoBERTa transformer model for superior performance
- **Large Datasets**: 30,000+ samples each for English and Hindi
- **Balanced Classes**: Equal representation of real and fake news
- **Easy to Use**: Simple command-line interface and interactive mode
- **Comprehensive Metrics**: Detailed evaluation with precision, recall, F1-score
- **Visualization**: Training history plots and confusion matrices

## 📋 Project Structure

```
Multi-Lingual Fake News Detection/
├── generate_english_dataset.py    # Generate English dataset
├── generate_hindi_dataset.py      # Generate Hindi dataset
├── model.py                       # Model architectures
├── train.py                       # Training script
├── predict.py                     # Prediction/inference script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Setup Instructions

### 1. Install Python

Download and install Python 3.8 or higher from:
- **Windows**: https://www.python.org/downloads/
  - Make sure to check "Add Python to PATH" during installation
- **Alternative**: Install from Microsoft Store

### 2. Install Dependencies

Open a terminal/PowerShell in the project directory and run:

```powershell
# Create a virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# On Windows:
.\venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 3. Generate Datasets

Generate the English dataset (30,000 samples):
```powershell
python generate_english_dataset.py
```

Generate the Hindi dataset (30,000 samples):
```powershell
python generate_hindi_dataset.py
```

This will create two CSV files:
- `english_fake_news_dataset.csv` (30,000 samples)
- `hindi_fake_news_dataset.csv` (30,000 samples)

### 4. Train the Model

Train the multi-lingual model:
```powershell
python train.py
```

**Training Parameters:**
- Model: XLM-RoBERTa (multi-lingual transformer)
- Batch Size: 16
- Epochs: 5
- Learning Rate: 2e-5
- Max Sequence Length: 256
- Train/Val/Test Split: 72% / 8% / 20%

**What happens during training:**
- Combines both English and Hindi datasets
- Trains the model on 60,000 total samples
- Evaluates on validation set after each epoch
- Saves the best model based on validation accuracy
- Generates training history plots
- Creates confusion matrix visualization
- Saves results to `training_results.json`

**Expected Training Time:**
- With GPU: ~30-45 minutes
- With CPU: ~2-3 hours

**Output Files:**
- `best_model.pt` - Trained model checkpoint
- `training_history.png` - Loss and accuracy curves
- `confusion_matrix.png` - Classification results
- `training_results.json` - Detailed metrics

## 🔍 Using the Model

### Interactive Mode (Recommended)

Run the predictor in interactive mode:
```powershell
python predict.py --interactive
```

This allows you to enter news text and get instant predictions.

**Example Session:**
```
Enter news text: The government announced new infrastructure plans worth $5 billion.

RESULTS
========================================
Text: The government announced new infrastructure plans worth $5 billion.
Language: English
Prediction: REAL
Confidence: 94.32%

Probabilities:
  Real News: 94.32%
  Fake News: 5.68%

✓ This appears to be REAL news with Very High confidence
```

### Single Prediction

Predict a single text:
```powershell
python predict.py --text "Your news text here"
```

### Batch Prediction

Create a text file with one news article per line, then:
```powershell
python predict.py --input_file news_articles.txt --output_file results.json
```

## 📊 Model Architecture

### Transformer Model (Default)
- Pre-trained XLM-RoBERTa base (multi-lingual)
- Custom classification head with 3 layers
- Dropout and Batch Normalization for regularization
- 278M+ parameters

### Alternative: BiLSTM Model
To use the BiLSTM variant, modify `config` in `train.py`:
```python
config = {
    ...
    'model_type': 'bilstm',  # Change from 'transformer'
    ...
}
```

## 📈 Expected Performance

Based on the training setup, you can expect:

- **Accuracy**: 85-95%
- **Precision**: 85-95%
- **Recall**: 85-95%
- **F1-Score**: 85-95%

Performance may vary based on:
- Quality of synthetic data
- Training duration
- Hardware capabilities
- Random initialization

## 🔧 Configuration

You can customize training by modifying the `config` dictionary in `train.py`:

```python
config = {
    'english_dataset_path': 'english_fake_news_dataset.csv',
    'hindi_dataset_path': 'hindi_fake_news_dataset.csv',
    'model_name': 'xlm-roberta-base',  # Multi-lingual transformer
    'model_type': 'transformer',        # or 'bilstm'
    'batch_size': 16,                   # Reduce if out of memory
    'max_length': 256,                  # Maximum text length
    'num_epochs': 5,                    # Training epochs
    'learning_rate': 2e-5,              # Learning rate
    'weight_decay': 0.01,               # L2 regularization
    'dropout_rate': 0.3,                # Dropout probability
    'test_size': 0.2,                   # Test set proportion
    'val_size': 0.1                     # Validation set proportion
}
```

## 💡 Usage Examples

### English Example:
```python
from predict import FakeNewsPredictor

predictor = FakeNewsPredictor('best_model.pt')

text = "Scientists shocked! This miracle cure can eliminate cancer in 3 days!"
prediction, confidence, probs = predictor.predict(text)
print(f"Prediction: {prediction} (Confidence: {confidence:.2%})")
# Output: Prediction: FAKE (Confidence: 96.54%)
```

### Hindi Example:
```python
text = "सरकार ने वित्तीय वर्ष के लिए 5 अरब रुपये की नई योजनाओं की घोषणा की।"
prediction, confidence, probs = predictor.predict(text)
print(f"Prediction: {prediction} (Confidence: {confidence:.2%})")
# Output: Prediction: REAL (Confidence: 92.31%)
```

## 🐛 Troubleshooting

### Out of Memory Error
Reduce batch size in `train.py`:
```python
'batch_size': 8,  # or 4
```

### Slow Training
- Use GPU if available (CUDA-enabled GPU)
- Reduce max_length: `'max_length': 128`
- Reduce number of epochs: `'num_epochs': 3`

### Import Errors
Make sure all dependencies are installed:
```powershell
pip install -r requirements.txt --upgrade
```

## 📝 Dataset Information

### English Dataset (30,000 samples)
- **Real News**: 15,000 samples
  - Politics, Economy, Technology, Health, Environment, Sports, Education, Culture
  - Factual, balanced, well-sourced content
  
- **Fake News**: 15,000 samples
  - Conspiracy theories, Medical misinformation, Political misinformation
  - Financial scams, Sensational claims, Technology fears

### Hindi Dataset (30,000 samples)
- **Real News**: 15,000 samples
  - Same categories as English, translated to Hindi
  - Natural Devanagari script
  
- **Fake News**: 15,000 samples
  - Same misinformation patterns, adapted for Hindi context

## 🎯 Model Capabilities

The model can detect various types of fake news:
- ✅ Conspiracy theories
- ✅ Medical misinformation
- ✅ Political propaganda
- ✅ Financial scams
- ✅ Sensational clickbait
- ✅ False success stories
- ✅ Doctored statistics
- ✅ Misleading headlines

## 🔐 Model Details

- **Architecture**: Transformer-based (XLM-RoBERTa)
- **Languages**: English, Hindi
- **Input**: Text (up to 256 tokens)
- **Output**: Binary classification (Real/Fake) with confidence scores
- **Training Data**: 60,000 samples (30K English + 30K Hindi)

## 📚 Technical Stack

- **PyTorch**: Deep learning framework
- **Transformers (Hugging Face)**: Pre-trained models
- **XLM-RoBERTa**: Multi-lingual transformer model
- **Scikit-learn**: Evaluation metrics
- **Pandas**: Data processing
- **Matplotlib/Seaborn**: Visualization

## 🤝 Contributing

To improve the model:
1. Add more diverse training data
2. Experiment with different model architectures
3. Tune hyperparameters
4. Add more languages
5. Implement ensemble methods

## 📄 License

This project is for educational purposes. Feel free to use and modify.

## ⚠️ Disclaimer

This model is trained on synthetic data for demonstration purposes. For production use:
- Use real, verified datasets
- Conduct thorough validation
- Consider ethical implications
- Monitor for biases
- Regular model updates

## 🎓 References

- XLM-RoBERTa: https://huggingface.co/xlm-roberta-base
- Transformers Library: https://huggingface.co/transformers/
- PyTorch: https://pytorch.org/

## 📞 Support

For issues or questions:
1. Check the Troubleshooting section
2. Review the code comments
3. Verify all dependencies are installed
4. Ensure datasets are generated correctly

---

**Happy Fake News Detection! 🎯**
