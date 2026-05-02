"""
Quick Start Script for Multi-Lingual Fake News Detection
This script helps you get started quickly by automating the setup process
"""

import subprocess
import sys
import os

def print_header(text):
    """Print a formatted header"""
    print("\n" + "="*70)
    print(f"  {text}")
    print("="*70 + "\n")

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"⏳ {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, 
                              capture_output=True, text=True)
        print(f"✅ {description} - SUCCESS")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED")
        print(f"Error: {e.stderr}")
        return False

def check_file_exists(filename):
    """Check if a file exists"""
    exists = os.path.exists(filename)
    status = "✅" if exists else "❌"
    print(f"{status} {filename}")
    return exists

def main():
    print_header("Multi-Lingual Fake News Detection - Quick Start")
    
    print("This script will help you:")
    print("1. Generate datasets (English and Hindi)")
    print("2. Train the model")
    print("3. Test predictions")
    print()
    
    choice = input("Do you want to proceed? (yes/no): ").strip().lower()
    if choice not in ['yes', 'y']:
        print("Setup cancelled.")
        return
    
    # Step 1: Check if datasets exist
    print_header("Step 1: Checking Datasets")
    
    english_exists = check_file_exists("english_fake_news_dataset.csv")
    hindi_exists = check_file_exists("hindi_fake_news_dataset.csv")
    
    if not english_exists or not hindi_exists:
        print("\n📊 Generating datasets...")
        
        if not english_exists:
            print("\n▶ Generating English dataset (30,000 samples)...")
            if run_command("python generate_english_dataset.py", 
                         "English dataset generation"):
                print("   Created: english_fake_news_dataset.csv")
        
        if not hindi_exists:
            print("\n▶ Generating Hindi dataset (30,000 samples)...")
            if run_command("python generate_hindi_dataset.py", 
                         "Hindi dataset generation"):
                print("   Created: hindi_fake_news_dataset.csv")
    else:
        print("\n✅ Both datasets already exist!")
    
    # Step 2: Check if model is trained
    print_header("Step 2: Checking Model")
    
    model_exists = check_file_exists("best_model.pt")
    
    if not model_exists:
        print("\n🤖 Model not found. Starting training...")
        print("⚠️  This may take 30-45 minutes with GPU or 2-3 hours with CPU")
        
        choice = input("\nDo you want to train the model now? (yes/no): ").strip().lower()
        if choice in ['yes', 'y']:
            print("\n▶ Training model...")
            if run_command("python train.py", "Model training"):
                print("\n✅ Training completed successfully!")
                print("   Created files:")
                print("   - best_model.pt")
                print("   - training_history.png")
                print("   - confusion_matrix.png")
                print("   - training_results.json")
        else:
            print("⏭️  Skipping training. You'll need to train before making predictions.")
    else:
        print("\n✅ Trained model found: best_model.pt")
    
    # Step 3: Test predictions
    print_header("Step 3: Testing Predictions")
    
    if os.path.exists("best_model.pt"):
        print("You can now make predictions!")
        print("\nOptions:")
        print("1. Interactive mode (recommended for testing)")
        print("2. Single prediction")
        print("3. Skip")
        
        choice = input("\nSelect an option (1/2/3): ").strip()
        
        if choice == "1":
            print("\n▶ Starting interactive mode...")
            print("You can test with examples like:")
            print("  - English: 'Scientists shocked! This miracle cure eliminates cancer!'")
            print("  - Hindi: 'सरकार ने नई बुनियादी ढांचा योजनाओं की घोषणा की।'")
            print()
            run_command("python predict.py --interactive", "Interactive mode")
        
        elif choice == "2":
            test_text = input("\nEnter text to analyze: ").strip()
            if test_text:
                print("\n▶ Making prediction...")
                run_command(f'python predict.py --text "{test_text}"', "Prediction")
        
        else:
            print("⏭️  Skipping predictions.")
    else:
        print("⚠️  Model not found. Train the model first before making predictions.")
    
    # Summary
    print_header("Setup Complete!")
    
    print("📁 Generated Files:")
    files_to_check = [
        "english_fake_news_dataset.csv",
        "hindi_fake_news_dataset.csv",
        "best_model.pt",
        "training_history.png",
        "confusion_matrix.png",
        "training_results.json"
    ]
    
    for filename in files_to_check:
        check_file_exists(filename)
    
    print("\n📖 Next Steps:")
    print("1. Read README.md for detailed documentation")
    print("2. Run predictions: python predict.py --interactive")
    print("3. View training results: training_results.json")
    print("4. Check visualizations: training_history.png, confusion_matrix.png")
    
    print("\n💡 Quick Commands:")
    print("  • Interactive mode: python predict.py --interactive")
    print("  • Single prediction: python predict.py --text 'Your text'")
    print("  • Batch prediction: python predict.py --input_file news.txt")
    
    print("\n✨ Happy Fake News Detection!")

if __name__ == "__main__":
    main()
