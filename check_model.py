import torch

print("Loading model checkpoint...")
checkpoint = torch.load('best_model.pt', map_location='cpu')

print("\n" + "="*60)
print("Model Checkpoint Information")
print("="*60)
print(f"Epoch Completed: {checkpoint['epoch'] + 1}")
print(f"Validation Accuracy: {checkpoint['val_acc']:.4f} ({checkpoint['val_acc']*100:.2f}%)")
print(f"\nModel is ready to use!")
print("="*60)
