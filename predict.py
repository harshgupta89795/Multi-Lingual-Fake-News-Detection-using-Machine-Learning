import torch
from transformers import AutoTokenizer
import argparse
import json
from model import MultiLingualFakeNewsDetector, BiLSTMFakeNewsDetector


class FakeNewsPredictor:
    """
    Predictor class for Multi-Lingual Fake News Detection
    Supports both English and Hindi text
    """
    
    def __init__(self, model_path='best_model.pt', device=None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model checkpoint
            device: Device to run inference on (cuda/cpu)
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        print(f"Loading model from {model_path}...")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Get config
        config = checkpoint['config']
        model_name = config['model_name']
        model_type = config.get('model_type', 'transformer')
        
        # Load tokenizer
        print(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Initialize model
        if model_type == 'transformer':
            self.model = MultiLingualFakeNewsDetector(model_name=model_name)
        else:
            self.model = BiLSTMFakeNewsDetector(model_name=model_name)
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.max_length = config.get('max_length', 256)
        
        print("Model loaded successfully!")
        print(f"Validation accuracy: {checkpoint['val_acc']:.4f}")
    
    def predict(self, text, return_probs=True):
        """
        Predict if a news article is fake or real
        
        Args:
            text: News text (English or Hindi)
            return_probs: Whether to return probabilities
            
        Returns:
            prediction: 'REAL' or 'FAKE'
            confidence: Confidence score (0-1)
            probabilities: Dict with probabilities for each class (if return_probs=True)
        """
        # Tokenize text
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Make prediction
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            confidence = probabilities[0][predicted_class].item()
        
        # Convert to label
        prediction = 'REAL' if predicted_class == 0 else 'FAKE'
        
        if return_probs:
            probs_dict = {
                'REAL': probabilities[0][0].item(),
                'FAKE': probabilities[0][1].item()
            }
            return prediction, confidence, probs_dict
        else:
            return prediction, confidence
    
    def predict_batch(self, texts):
        """
        Predict for multiple texts
        
        Args:
            texts: List of news texts
            
        Returns:
            List of (prediction, confidence, probabilities) tuples
        """
        results = []
        for text in texts:
            result = self.predict(text, return_probs=True)
            results.append(result)
        return results
    
    def explain_prediction(self, text):
        """
        Get detailed explanation of prediction
        
        Args:
            text: News text
            
        Returns:
            Dict with detailed prediction information
        """
        prediction, confidence, probs = self.predict(text, return_probs=True)
        
        # Determine language (simple heuristic)
        has_hindi = any('\u0900' <= char <= '\u097F' for char in text)
        language = 'Hindi' if has_hindi else 'English'
        
        explanation = {
            'text': text[:200] + '...' if len(text) > 200 else text,
            'language': language,
            'prediction': prediction,
            'confidence': f"{confidence:.2%}",
            'probabilities': {
                'Real News': f"{probs['REAL']:.2%}",
                'Fake News': f"{probs['FAKE']:.2%}"
            },
            'verdict': self._get_verdict(prediction, confidence)
        }
        
        return explanation
    
    def _get_verdict(self, prediction, confidence):
        """Get human-readable verdict"""
        if confidence >= 0.9:
            certainty = "Very High"
        elif confidence >= 0.8:
            certainty = "High"
        elif confidence >= 0.7:
            certainty = "Moderate"
        else:
            certainty = "Low"
        
        if prediction == 'FAKE':
            return f"⚠️ This appears to be FAKE news with {certainty} confidence"
        else:
            return f"✓ This appears to be REAL news with {certainty} confidence"


def interactive_mode(predictor):
    """Run predictor in interactive mode"""
    print("\n" + "="*60)
    print("Multi-Lingual Fake News Detector - Interactive Mode")
    print("="*60)
    print("\nEnter news text to check if it's fake or real")
    print("Supports both English and Hindi")
    print("Type 'quit' or 'exit' to stop\n")
    
    while True:
        # Get input
        print("-" * 60)
        text = input("\nEnter news text: ").strip()
        
        if text.lower() in ['quit', 'exit', 'q']:
            print("\nExiting...")
            break
        
        if not text:
            print("Please enter some text!")
            continue
        
        # Make prediction
        print("\nAnalyzing...")
        explanation = predictor.explain_prediction(text)
        
        # Display results
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(f"Text: {explanation['text']}")
        print(f"Language: {explanation['language']}")
        print(f"\nPrediction: {explanation['prediction']}")
        print(f"Confidence: {explanation['confidence']}")
        print(f"\nProbabilities:")
        print(f"  Real News: {explanation['probabilities']['Real News']}")
        print(f"  Fake News: {explanation['probabilities']['Fake News']}")
        print(f"\n{explanation['verdict']}")


def batch_mode(predictor, input_file, output_file):
    """Process batch of texts from file"""
    print(f"\nProcessing batch from {input_file}...")
    
    # Read input file
    with open(input_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    print(f"Found {len(texts)} texts to process")
    
    # Make predictions
    results = []
    for i, text in enumerate(texts, 1):
        print(f"Processing {i}/{len(texts)}...", end='\r')
        explanation = predictor.explain_prediction(text)
        results.append(explanation)
    
    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nResults saved to {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='Multi-Lingual Fake News Detection - Prediction Tool'
    )
    parser.add_argument(
        '--model_path',
        type=str,
        default='best_model.pt',
        help='Path to trained model checkpoint'
    )
    parser.add_argument(
        '--text',
        type=str,
        help='Single text to analyze'
    )
    parser.add_argument(
        '--input_file',
        type=str,
        help='Input file with texts (one per line)'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default='predictions.json',
        help='Output file for batch predictions'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    
    args = parser.parse_args()
    
    # Load predictor
    predictor = FakeNewsPredictor(model_path=args.model_path)
    
    if args.text:
        # Single prediction
        explanation = predictor.explain_prediction(args.text)
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(json.dumps(explanation, indent=2, ensure_ascii=False))
    
    elif args.input_file:
        # Batch prediction
        batch_mode(predictor, args.input_file, args.output_file)
    
    elif args.interactive:
        # Interactive mode
        interactive_mode(predictor)
    
    else:
        # Default to interactive mode
        interactive_mode(predictor)


if __name__ == "__main__":
    main()
