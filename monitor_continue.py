"""
Monitor Continued Training Progress
"""

import os
import time

def check_continued_training():
    print("="*70)
    print("  Continued Training Monitor - Epochs 2-5")
    print("="*70)
    
    # Check error log
    error_log = "training_error_continue.log"
    if os.path.exists(error_log):
        print("\n📊 Latest Progress:\n")
        try:
            with open(error_log, 'r', encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                if lines:
                    # Show last 5 lines
                    for line in lines[-5:]:
                        print(line.rstrip())
                else:
                    print("Training initializing...")
        except Exception as e:
            print(f"Error reading log: {e}")
    else:
        print("\n⏳ Training starting...")
    
    # Check output log
    output_log = "training_output_continue.log"
    if os.path.exists(output_log):
        try:
            with open(output_log, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                if "Epoch" in content:
                    # Extract epoch info
                    lines = content.split('\n')
                    for line in reversed(lines):
                        if "Epoch" in line and "/" in line:
                            print(f"\n📍 Current: {line.strip()}")
                            break
        except Exception as e:
            pass
    
    # Check for new output files
    print("\n" + "="*70)
    print("📁 Output Files:")
    print("="*70)
    
    files = ['best_model.pt', 'training_results.json', 'training_history.png', 'confusion_matrix.png']
    for f in files:
        if os.path.exists(f):
            size = os.path.getsize(f) / (1024*1024)
            mod_time = time.ctime(os.path.getmtime(f))
            print(f"  [OK] {f:<30} {size:>8.2f} MB  ({mod_time})")
        else:
            print(f"  [ ] {f:<30} {'Pending':>8}")
    
    print("\n" + "="*70)
    print("\n💡 Refresh: python monitor_continue.py")
    print("="*70)

if __name__ == "__main__":
    check_continued_training()
