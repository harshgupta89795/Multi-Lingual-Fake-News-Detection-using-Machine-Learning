"""
Test Script - Verify Installation and Functionality
Run this script to check if everything is set up correctly
"""

import sys
import importlib

def test_imports():
    """Test if all required packages are installed"""
    print("\n" + "="*60)
    print("Testing Package Imports")
    print("="*60 + "\n")
    
    packages = [
        ('torch', 'PyTorch'),
        ('transformers', 'Transformers'),
        ('pandas', 'Pandas'),
        ('numpy', 'NumPy'),
        ('sklearn', 'Scikit-learn'),
        ('matplotlib', 'Matplotlib'),
        ('seaborn', 'Seaborn'),
        ('tqdm', 'tqdm'),
    ]
    
    all_passed = True
    
    for package, name in packages:
        try:
            module = importlib.import_module(package)
            version = getattr(module, '__version__', 'unknown')
            print(f"✅ {name:20} - Version {version}")
        except ImportError:
            print(f"❌ {name:20} - NOT INSTALLED")
            all_passed = False
    
    return all_passed

def test_torch_cuda():
    """Test if CUDA is available"""
    print("\n" + "="*60)
    print("Testing PyTorch & CUDA")
    print("="*60 + "\n")
    
    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU Device: {torch.cuda.get_device_name(0)}")
            print("✅ You can use GPU acceleration for training!")
        else:
            print("⚠️  CUDA not available - training will use CPU (slower)")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def test_model_loading():
    """Test if the model architecture can be loaded"""
    print("\n" + "="*60)
    print("Testing Model Architecture")
    print("="*60 + "\n")
    
    try:
        from model import MultiLingualFakeNewsDetector
        print("✅ Model imported successfully")
        
        # Try to initialize model
        print("Testing model initialization...")
        model = MultiLingualFakeNewsDetector()
        print("✅ Model initialized successfully")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_dataset_files():
    """Test if dataset files exist"""
    print("\n" + "="*60)
    print("Testing Dataset Files")
    print("="*60 + "\n")
    
    import os
    
    files = [
        'english_fake_news_dataset.csv',
        'hindi_fake_news_dataset.csv'
    ]
    
    all_exist = True
    
    for filename in files:
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)  # MB
            print(f"✅ {filename:40} - {size:.2f} MB")
        else:
            print(f"❌ {filename:40} - NOT FOUND")
            all_exist = False
    
    if not all_exist:
        print("\n⚠️  Datasets not found. Generate them first:")
        print("   python generate_english_dataset.py")
        print("   python generate_hindi_dataset.py")
    
    return all_exist

def test_trained_model():
    """Test if trained model exists"""
    print("\n" + "="*60)
    print("Testing Trained Model")
    print("="*60 + "\n")
    
    import os
    
    if os.path.exists('best_model.pt'):
        size = os.path.getsize('best_model.pt') / (1024 * 1024)  # MB
        print(f"✅ Trained model found - {size:.2f} MB")
        
        # Try to load it
        try:
            import torch
            checkpoint = torch.load('best_model.pt', map_location='cpu')
            print(f"✅ Model checkpoint loaded successfully")
            
            if 'val_acc' in checkpoint:
                print(f"   Validation accuracy: {checkpoint['val_acc']:.4f}")
            
            return True
        except Exception as e:
            print(f"⚠️  Model file exists but couldn't load: {e}")
            return False
    else:
        print("❌ Trained model not found (best_model.pt)")
        print("\n⚠️  Train the model first:")
        print("   python train.py")
        return False

def test_text_prediction():
    """Test if predictions work"""
    print("\n" + "="*60)
    print("Testing Prediction Functionality")
    print("="*60 + "\n")
    
    import os
    
    if not os.path.exists('best_model.pt'):
        print("⚠️  Cannot test predictions - model not trained yet")
        return False
    
    try:
        from predict import FakeNewsPredictor
        
        print("Loading predictor...")
        predictor = FakeNewsPredictor('best_model.pt')
        print("✅ Predictor loaded successfully")
        
        # Test with sample texts
        test_cases = [
            ("Government announced new infrastructure plans.", "English", "REAL"),
            ("Scientists shocked! Miracle cure found!", "English", "FAKE"),
        ]
        
        print("\nTesting sample predictions:")
        print("-" * 60)
        
        for text, lang, expected in test_cases:
            prediction, confidence, _ = predictor.predict(text, return_probs=True)
            status = "✅" if prediction == expected else "⚠️"
            print(f"{status} {lang}: {prediction} ({confidence:.2%} confidence)")
            print(f"   Text: {text}")
        
        print("\n✅ Prediction functionality working!")
        return True
        
    except Exception as e:
        print(f"❌ Error during prediction test: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("\n" + "="*70)
    print("  Multi-Lingual Fake News Detection - System Test")
    print("="*70)
    
    results = {
        'Package Imports': test_imports(),
        'PyTorch & CUDA': test_torch_cuda(),
        'Model Architecture': test_model_loading(),
        'Dataset Files': test_dataset_files(),
        'Trained Model': test_trained_model(),
        'Predictions': test_text_prediction()
    }
    
    # Summary
    print("\n" + "="*70)
    print("  Test Summary")
    print("="*70 + "\n")
    
    passed = sum(results.values())
    total = len(results)
    
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10} - {test_name}")
    
    print("\n" + "-"*70)
    print(f"Results: {passed}/{total} tests passed")
    print("-"*70)
    
    if passed == total:
        print("\n🎉 All tests passed! System is fully operational.")
        print("\n📚 Next steps:")
        print("   • Run predictions: python predict.py --interactive")
        print("   • Check README.md for usage examples")
    else:
        print("\n⚠️  Some tests failed. Please check the errors above.")
        print("\n📋 Common fixes:")
        print("   • Install packages: pip install -r requirements.txt")
        print("   • Generate datasets: python generate_english_dataset.py")
        print("   • Train model: python train.py")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
