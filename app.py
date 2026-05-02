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

def load_model():
    """Load the trained model on startup"""
    global model, tokenizer, device
    
    try:
        print("Loading model...")
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer
        print("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')
        
        # Load model
        print("Initializing model architecture...")
        model = MultiLingualFakeNewsDetector(model_name='xlm-roberta-base')
        
        print("Loading model weights...")
        checkpoint = torch.load('best_model.pt', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"Model loaded successfully on {device}")
        print(f"Validation accuracy: {checkpoint['val_acc']:.4f}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False

@app.route('/')
def home():
    """Render the home page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """API endpoint for predictions"""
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
        'model_loaded': model is not None,
        'device': str(device)
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Multi-Lingual Fake News Detector - Web Application")
    print("="*60)
    print("\nServer starting...")
    print("Opening browser at: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server")
    print("="*60 + "\n")
    
    # Load model on startup
    if os.path.exists('best_model.pt'):
        print("Loading model... (this will take a minute)")
        load_model()
    else:
        print("Warning: best_model.pt not found. Please train the model first.")
    
    print("\nStarting Flask server...\n")
    app.run(debug=False, host='0.0.0.0', port=5000, use_reloader=False)
