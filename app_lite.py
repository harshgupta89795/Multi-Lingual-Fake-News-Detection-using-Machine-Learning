from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import torch
from transformers import AutoTokenizer
from model import MultiLingualFakeNewsDetector
import os

app = Flask(__name__)
CORS(app)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
model_loading = False
model_loaded = False
model_error = None

def load_model_sync():
    """Load model synchronously (used on first prediction request)"""
    global model, tokenizer, device, model_loading, model_loaded, model_error
    
    try:
        model_loading = True
        print("\n[Sync] Loading model...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("[Sync] Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base', local_files_only=False)
        
        print("[Sync] Initializing model architecture...")
        model = MultiLingualFakeNewsDetector(model_name='xlm-roberta-base')
        
        print("[Sync] Loading model weights...")
        checkpoint = torch.load('best_model.pt', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        model_loaded = True
        print(f"[Sync] ✓ Model loaded successfully on {device}")
        print(f"[Sync] ✓ Validation accuracy: {checkpoint['val_acc']:.4f}")
        
    except Exception as e:
        model_error = str(e)
        print(f"[Sync] ✗ Error loading model: {e}")
        import traceback
        traceback.print_exc()
    finally:
        model_loading = False

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/api/status', methods=['GET'])
def status():
    """Get model loading status"""
    return jsonify({
        'model_loaded': model_loaded,
        'model_loading': model_loading,
        'model_error': model_error,
        'device': str(device) if device else 'unknown'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
    global model, tokenizer, device, model_loading, model_loaded, model_error
    
    # Load model on first request if not loaded yet
    if not model_loaded and not model_loading and model_error is None:
        print("\n[First Request] Loading model now...")
        load_model_sync()
    
    if not model_loaded:
        return jsonify({'error': 'Model is still loading. Please wait...'}), 503
    
    try:
        data = request.get_json()
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Detect language (simple heuristic)
        has_hindi = any('\u0900' <= char <= '\u097F' for char in text)
        language = 'Hindi' if has_hindi else 'English'
        
        # Tokenize
        encoding = tokenizer(
            text,
            add_special_tokens=True,
            max_length=256,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        # Predict
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        # Prepare response
        prediction = 'REAL' if predicted_class == 0 else 'FAKE'
        
        result = {
            'prediction': prediction,
            'confidence': f"{confidence:.2%}",
            'confidence_value': confidence,
            'language': language,
            'probabilities': {
                'real': f"{probabilities[0][0].item():.2%}",
                'fake': f"{probabilities[0][1].item():.2%}"
            }
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_loaded,
        'device': str(device) if device else 'unknown'
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Multi-Lingual Fake News Detector - Web Application")
    print("="*60)
    print("\nServer starting...")
    print("Open your browser at: http://localhost:5000")
    print("\nModel will load on first prediction (takes 1-2 minutes)")
    print("="*60 + "\n")
    
    # Check if model file exists
    if not os.path.exists('best_model.pt'):
        print("⚠ Warning: best_model.pt not found. Please train the model first.")
        model_error = "best_model.pt not found"
    
    # Start Flask server immediately (model loads on first prediction)
    print("Starting Flask server on http://0.0.0.0:5000\n")
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False, threaded=True)
