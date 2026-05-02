import torch
from transformers import AutoTokenizer
from model import load_model

print("Loading model...")
model, tokenizer, device, info = load_model('best_model.pt')
print(f"Model loaded! Validation Accuracy: {info['validation_accuracy']:.4f}")
print(f"Device: {device}")

# Test text
text = "Virat Kohli passed away in London in March 2026"
print(f"\nAnalyzing: '{text}'")
print("-" * 60)

# Tokenize
inputs = tokenizer(
    text,
    padding=True,
    truncation=True,
    max_length=512,
    return_tensors='pt'
)

# Move to device
inputs = {k: v.to(device) for k, v in inputs.items()}

# Predict
model.eval()
with torch.no_grad():
    outputs = model(**inputs)
    probs = torch.nn.functional.softmax(outputs, dim=1)
    prediction = torch.argmax(probs, dim=1).item()
    confidence = probs[0][prediction].item()

# Results
label = "REAL" if prediction == 0 else "FAKE"
print(f"\nPrediction: {label}")
print(f"Confidence: {confidence:.2%}")
print(f"Probabilities:")
print(f"  Real: {probs[0][0].item():.2%}")
print(f"  Fake: {probs[0][1].item():.2%}")

# Explanation
print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)

if label == "REAL":
    print("✓ The model classified this as REAL NEWS")
    print("  Reason: Writing style appears factual and neutral")
else:
    print("✗ The model classified this as FAKE NEWS")
    print("  Reason: Writing style contains patterns typical of misinformation")

print("\nIMPORTANT NOTE:")
print("This model detects WRITING STYLE, not factual accuracy.")
print("It cannot verify if events actually happened or check dates.")
print("For fact-checking, consult reliable news sources.")
