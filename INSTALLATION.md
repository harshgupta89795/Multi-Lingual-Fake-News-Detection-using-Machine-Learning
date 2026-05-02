# Installation & Setup Guide

## Quick Installation Steps

### 1. Install Python (if not already installed)

#### Windows:
1. Visit https://www.python.org/downloads/
2. Download Python 3.8 or higher
3. Run the installer
4. ⚠️ **IMPORTANT**: Check "Add Python to PATH" during installation
5. Click "Install Now"

**Alternative (Microsoft Store):**
1. Open Microsoft Store
2. Search for "Python 3.11" (or latest version)
3. Click Install

### 2. Verify Python Installation

Open PowerShell or Command Prompt and run:
```powershell
python --version
```

You should see something like: `Python 3.11.x`

If you get an error, Python is not in PATH. Reinstall and check the "Add to PATH" option.

### 3. Install Project Dependencies

Navigate to the project folder:
```powershell
cd "c:\Users\v-harshgup\OneDrive - Microsoft\Desktop\Multi-Lingual Fake News Detection"
```

Install required packages:
```powershell
pip install -r requirements.txt
```

This will install:
- PyTorch (deep learning)
- Transformers (NLP models)
- Pandas (data processing)
- Scikit-learn (ML utilities)
- Matplotlib & Seaborn (visualization)
- And other dependencies

**Note:** Installation may take 5-10 minutes depending on your internet speed.

### 4. Optional: Create Virtual Environment (Recommended)

A virtual environment keeps project dependencies isolated:

```powershell
# Create virtual environment
python -m venv venv

# Activate it
.\venv\Scripts\activate

# You should see (venv) in your prompt
# Now install dependencies
pip install -r requirements.txt
```

To deactivate later:
```powershell
deactivate
```

## Usage Steps

### Step 1: Generate Datasets

Generate English dataset (30,000 samples):
```powershell
python generate_english_dataset.py
```

Generate Hindi dataset (30,000 samples):
```powershell
python generate_hindi_dataset.py
```

**Time:** ~1-2 minutes each

### Step 2: Analyze Datasets (Optional)

Visualize the generated datasets:
```powershell
python analyze_dataset.py
```

This creates `dataset_analysis.png` with visualizations.

### Step 3: Train the Model

Train the multi-lingual model:
```powershell
python train.py
```

**Time:** 
- With GPU (CUDA): ~30-45 minutes
- With CPU: ~2-3 hours

**What it does:**
- Combines English and Hindi datasets (60,000 total samples)
- Trains XLM-RoBERTa transformer model
- Evaluates on validation set
- Saves best model as `best_model.pt`
- Creates visualizations: `training_history.png`, `confusion_matrix.png`

### Step 4: Make Predictions

#### Interactive Mode (Recommended for Testing):
```powershell
python predict.py --interactive
```

Type or paste news text and get instant predictions!

#### Single Prediction:
```powershell
python predict.py --text "Your news text here"
```

#### Batch Prediction:
Create a file `news.txt` with one article per line, then:
```powershell
python predict.py --input_file news.txt --output_file results.json
```

## Automated Setup (Easy Way)

Use the quick start script:
```powershell
python quick_start.py
```

This script will:
1. Check if datasets exist (generate if needed)
2. Check if model is trained (train if needed)
3. Test predictions

## Troubleshooting

### "Python not found" error
- Python is not installed or not in PATH
- Reinstall Python with "Add to PATH" checked
- Or use: `py` instead of `python`

### "pip not found" error
```powershell
python -m pip install -r requirements.txt
```

### Out of Memory during training
Edit `train.py` and change:
```python
'batch_size': 8,  # Reduce from 16
```

### Slow training
- Use a GPU if available
- Reduce epochs: `'num_epochs': 3`
- Reduce max_length: `'max_length': 128`

### Import errors
Update packages:
```powershell
pip install -r requirements.txt --upgrade
```

## System Requirements

### Minimum:
- Python 3.8+
- 8 GB RAM
- 5 GB free disk space
- Windows 10/11, macOS, or Linux

### Recommended:
- Python 3.10+
- 16 GB RAM
- NVIDIA GPU with CUDA support (for faster training)
- 10 GB free disk space

## GPU Support (Optional but Recommended)

For faster training with NVIDIA GPU:

1. Install CUDA Toolkit: https://developer.nvidia.com/cuda-downloads
2. Install PyTorch with CUDA:
```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU is available:
```python
import torch
print(torch.cuda.is_available())  # Should print True
```

## File Structure After Setup

```
Multi-Lingual Fake News Detection/
├── generate_english_dataset.py
├── generate_hindi_dataset.py
├── model.py
├── train.py
├── predict.py
├── analyze_dataset.py
├── quick_start.py
├── requirements.txt
├── README.md
├── INSTALLATION.md (this file)
│
├── english_fake_news_dataset.csv       # Generated dataset
├── hindi_fake_news_dataset.csv         # Generated dataset
├── best_model.pt                       # Trained model
├── training_history.png                # Training plots
├── confusion_matrix.png                # Model evaluation
├── dataset_analysis.png                # Dataset visualization
└── training_results.json               # Training metrics
```

## Next Steps

1. ✅ Install Python and dependencies
2. ✅ Generate datasets
3. ✅ Train model  
4. ✅ Make predictions
5. 📚 Read README.md for detailed documentation
6. 🎯 Experiment with different texts
7. 🔧 Fine-tune model parameters for better results

## Getting Help

If you encounter issues:
1. Check this guide's Troubleshooting section
2. Review README.md
3. Check file permissions
4. Verify internet connection (for downloading models)
5. Make sure all datasets are generated
6. Check Python version: `python --version`

## Additional Resources

- PyTorch Documentation: https://pytorch.org/docs/
- Hugging Face Transformers: https://huggingface.co/docs/transformers/
- XLM-RoBERTa Model: https://huggingface.co/xlm-roberta-base

---

**Happy Coding! 🚀**
