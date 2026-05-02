"""
Real-time Training Status Checker
Monitors running Python process and output files
"""

import os
import time
import psutil

def format_bytes(bytes_val):
    """Format bytes to human readable"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_val < 1024.0:
            return f"{bytes_val:.1f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.1f} TB"

def check_training_process():
    """Check if training is running"""
    print("="*70)
    print("  🤖 Multi-Lingual Fake News Detection - Live Training Monitor")
    print("="*70)
    
    # Check for Python processes
    python_processes = []
    for proc in psutil.process_iter(['pid', 'name', 'cpu_percent', 'memory_info', 'cmdline']):
        try:
            if 'python' in proc.info['name'].lower():
                cmdline = proc.info.get('cmdline', [])
                if cmdline and 'train.py' in ' '.join(cmdline):
                    python_processes.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    
    print("\n🔍 Training Process Status:\n")
    
    if python_processes:
        for proc in python_processes:
            try:
                mem_info = proc.memory_info()
                cpu = proc.cpu_percent(interval=1)
                print(f"  ✅ Training is RUNNING")
                print(f"     PID: {proc.pid}")
                print(f"     CPU Usage: {cpu:.1f}%")
                print(f"     Memory: {format_bytes(mem_info.rss)}")
                print(f"     Status: {'Downloading model' if mem_info.rss < 500*1024*1024 else 'Training in progress'}")
            except:
                print(f"  ✅ Training process found (PID: {proc.pid})")
    else:
        print("  ⚠️  No training process detected")
        print("     Start training: python train.py")
    
    # Check output files
    print("\n" + "="*70)
    print("📊 Training Output Files:")
    print("="*70 + "\n")
    
    files_info = {
        'best_model.pt': ('Trained Model', 'Model training complete!'),
        'training_results.json': ('Training Results', 'Training finished successfully!'),
        'training_history.png': ('Loss/Accuracy Plots', 'Visualizations created'),
        'confusion_matrix.png': ('Confusion Matrix', 'Performance analysis ready'),
    }
    
    any_exist = False
    all_exist = True
    
    for filename, (desc, msg) in files_info.items():
        if os.path.exists(filename):
            size = os.path.getsize(filename)
            mod_time = time.ctime(os.path.getmtime(filename))
            print(f"  ✅ {desc:<25} {format_bytes(size):>12}")
            print(f"     Modified: {mod_time}")
            any_exist = True
        else:
            print(f"  ⏳ {desc:<25} {'Pending':>12}")
            all_exist = False
    
    print("\n" + "="*70)
    
    # Status summary
    if all_exist:
        print("\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
        print("\n✨ Next Steps:")
        print("   1. Test your model: python predict.py --interactive")
        print("   2. View results: cat training_results.json")
        print("   3. Check plots: training_history.png, confusion_matrix.png")
    elif any_exist:
        print("\n⏳ Training in PROGRESS (saving checkpoints)...")
        print("\n💡 This process takes time:")
        print("   • With GPU: 30-45 minutes")
        print("   • With CPU: 2-3 hours") 
        print("\n🔄 Refresh status: python training_status.py")
    elif python_processes:
        print("\n🚀 Training INITIATED...")
        print("\n📥 Current stage: Downloading XLM-RoBERTa model (~1.1 GB)")
        print("   This is a one-time download and may take 5-10 minutes")
        print("\n⏳ Then training will begin on 60,000 samples")
        print("\n🔄 Refresh status: python training_status.py")
    else:
        print("\n⚠️  Training not running")
        print("\n▶️  Start training: python train.py")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    try:
        check_training_process()
    except KeyboardInterrupt:
        print("\n\nMonitor stopped.")
    except Exception as e:
        print(f"\nError: {e}")
