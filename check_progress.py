"""
Enhanced Training Monitor with Log Viewing
"""

import os
import time

def check_logs():
    """Check training logs"""
    print("="*70)
    print("  Training Progress Monitor")
    print("="*70)
    
    # Check if log files exist
    output_log = "training_output.log"
    error_log = "training_error.log"
    
    print("\n📝 Log Files Status:")
    
    if os.path.exists(output_log):
        size = os.path.getsize(output_log)
        print(f"  ✅ Output Log: {size:,} bytes")
        
        # Read last 50 lines
        try:
            with open(output_log, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                if lines:
                    print(f"\n📊 Latest Output (last 30 lines):")
                    print("-" * 70)
                    for line in lines[-30:]:
                        print(line.rstrip())
                else:
                    print("  Log file is empty (training initializing...)")
        except Exception as e:
            print(f"  Error reading log: {e}")
    else:
        print("  ⏳ Output log not created yet")
    
    if os.path.exists(error_log):
        size = os.path.getsize(error_log)
        if size > 0:
            print(f"\n⚠️  Error Log: {size:,} bytes")
            try:
                with open(error_log, 'r', encoding='utf-8', errors='ignore') as f:
                    errors = f.read()
                    if errors:
                        print("-" * 70)
                        print(errors[-1000:])  # Last 1000 chars
            except Exception as e:
                print(f"  Error reading error log: {e}")
    
    # Check for completion files
    print("\n" + "="*70)
    print("📁 Training Output Files:")
    print("="*70)
    
    files = {
        'best_model.pt': 'Trained Model',
        'training_results.json': 'Results JSON',
        'training_history.png': 'Training Plots',
        'confusion_matrix.png': 'Confusion Matrix'
    }
    
    completed = False
    for filename, description in files.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename) / (1024 * 1024)
            print(f"  ✅ {description:<20} - {size:>8.2f} MB")
            if filename == 'training_results.json':
                completed = True
        else:
            print(f"  ⏳ {description:<20} - Not created yet")
    
    print("\n" + "="*70)
    
    if completed:
        print("\n🎉 TRAINING COMPLETED!")
        print("\nRun predictions: python predict.py --interactive")
    else:
        print("\n⏳ Training in progress...")
        print("\nRefresh: python check_progress.py")
    
    print("="*70)

if __name__ == "__main__":
    check_logs()
