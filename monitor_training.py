"""
Training Monitor
Quick script to check training progress
"""

import os
import json
import time

def check_training_status():
    """Check the current training status"""
    print("="*60)
    print("Multi-Lingual Fake News Detection - Training Monitor")
    print("="*60)
    
    files_to_check = {
        'best_model.pt': 'Trained Model',
        'training_results.json': 'Training Results',
        'training_history.png': 'Training Plots',
        'confusion_matrix.png': 'Confusion Matrix'
    }
    
    print("\n📊 Training Status:\n")
    
    any_exist = False
    for filename, description in files_to_check.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)  # MB
            mod_time = time.ctime(os.path.getmtime(filename))
            print(f"✅ {description:<20} - {size:>8.2f} MB (Modified: {mod_time})")
            any_exist = True
        else:
            print(f"⏳ {description:<20} - Not yet created")
    
    print("\n" + "-"*60)
    
    if os.path.exists('training_results.json'):
        print("\n📈 Training Results:")
        with open('training_results.json', 'r') as f:
            results = json.load(f)
        print(f"  Test Accuracy:  {results['test_accuracy']:.4f}")
        print(f"  Test Precision: {results['test_precision']:.4f}")
        print(f"  Test Recall:    {results['test_recall']:.4f}")
        print(f"  Test F1-Score:  {results['test_f1']:.4f}")
        print(f"  Completed:      {results['timestamp']}")
        print("\n✅ Training is COMPLETE!")
    elif any_exist:
        print("\n⏳ Training is IN PROGRESS...")
        print("   The model is being trained. This may take:")
        print("   • 30-45 minutes with GPU")
        print("   • 2-3 hours with CPU")
    else:
        print("\n🚀 Training has STARTED...")
        print("   Initializing model and loading datasets...")
    
    print("\n" + "="*60)
    
    return os.path.exists('training_results.json')

if __name__ == "__main__":
    completed = check_training_status()
    
    if completed:
        print("\n🎉 You can now make predictions!")
        print("\nRun: python predict.py --interactive")
    else:
        print("\n💡 Tip: Run this script again to check progress")
        print("   python monitor_training.py")
