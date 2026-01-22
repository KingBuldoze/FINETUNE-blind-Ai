"""
Intent Classification Model using Transformer-based Architecture

This module implements a fine-tuned BERT/DistilBERT model for intent classification
with support for confidence scoring and handling noisy voice-transcribed text.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Tuple, Dict, Optional
import numpy as np
from pathlib import Path
import json


class IntentClassifier:
    """
    Transformer-based intent classifier for voice commands.
    
    Uses a fine-tuned BERT/DistilBERT model to classify preprocessed text
    into one of the supported intents with confidence scoring.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        confidence_threshold: float = 0.7
    ):
        """
        Initialize intent classifier.
        
        Args:
            model_name: Hugging Face model name for base model
            model_path: Path to fine-tuned model (if available)
            device: Device to run model on ('cuda', 'cpu', or None for auto)
            confidence_threshold: Minimum confidence for valid predictions
        """
        self.model_name = model_name
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Intent labels
        self.intent_labels = [
            "object_detect",
            "read_text",
            "call_contact",
            "add_face",
            "unknown"
        ]
        self.num_labels = len(self.intent_labels)
        self.label_to_id = {label: idx for idx, label in enumerate(self.intent_labels)}
        self.id_to_label = {idx: label for idx, label in enumerate(self.intent_labels)}
        
        # Load tokenizer and model
        self._load_model()
    
    def _load_model(self):
        """Load tokenizer and model"""
        print(f"Loading intent classifier on {self.device}...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Load model
        if self.model_path and Path(self.model_path).exists():
            # Load fine-tuned model
            print(f"Loading fine-tuned model from {self.model_path}")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path,
                num_labels=self.num_labels
            )
        else:
            # Load base model (for initial setup or inference without fine-tuning)
            print(f"Loading base model: {self.model_name}")
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=self.num_labels
            )
        
        self.model.to(self.device)
        self.model.eval()
        
        print("Intent classifier loaded successfully!")
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict intent for a single text input.
        
        Args:
            text: Preprocessed text input
            
        Returns:
            Tuple of (predicted_intent, confidence, all_probabilities)
        """
        # Tokenize input
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        
        # Get predicted class and confidence
        confidence, predicted_idx = torch.max(probabilities, dim=-1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()
        predicted_intent = self.id_to_label[predicted_idx]
        
        # Get all probabilities
        all_probs = {
            self.id_to_label[i]: probabilities[0][i].item()
            for i in range(self.num_labels)
        }
        
        # Apply confidence threshold
        if confidence < self.confidence_threshold:
            predicted_intent = "unknown"
        
        return predicted_intent, confidence, all_probs
    
    def predict_batch(self, texts: List[str]) -> List[Tuple[str, float, Dict[str, float]]]:
        """
        Predict intents for a batch of texts.
        
        Args:
            texts: List of preprocessed text inputs
            
        Returns:
            List of tuples (predicted_intent, confidence, all_probabilities)
        """
        # Tokenize batch
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)
        
        # Process results
        results = []
        for i in range(len(texts)):
            confidence, predicted_idx = torch.max(probabilities[i], dim=-1)
            confidence = confidence.item()
            predicted_idx = predicted_idx.item()
            predicted_intent = self.id_to_label[predicted_idx]
            
            # Get all probabilities
            all_probs = {
                self.id_to_label[j]: probabilities[i][j].item()
                for j in range(self.num_labels)
            }
            
            # Apply confidence threshold
            if confidence < self.confidence_threshold:
                predicted_intent = "unknown"
            
            results.append((predicted_intent, confidence, all_probs))
        
        return results
    
    def get_top_k_intents(self, text: str, k: int = 3) -> List[Tuple[str, float]]:
        """
        Get top-k most likely intents for a text.
        
        Args:
            text: Preprocessed text input
            k: Number of top intents to return
            
        Returns:
            List of (intent, probability) tuples sorted by probability
        """
        _, _, all_probs = self.predict(text)
        
        # Sort by probability
        sorted_intents = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_intents[:k]
    
    def save_model(self, save_path: str):
        """
        Save fine-tuned model to disk.
        
        Args:
            save_path: Directory to save model
        """
        save_path = Path(save_path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving model to {save_path}...")
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        
        # Save label mapping
        label_mapping = {
            'intent_labels': self.intent_labels,
            'label_to_id': self.label_to_id,
            'id_to_label': {int(k): v for k, v in self.id_to_label.items()}
        }
        with open(save_path / 'label_mapping.json', 'w') as f:
            json.dump(label_mapping, f, indent=2)
        
        print("Model saved successfully!")
    
    def update_confidence_threshold(self, threshold: float):
        """
        Update confidence threshold for predictions.
        
        Args:
            threshold: New confidence threshold (0.0 to 1.0)
        """
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")
        
        self.confidence_threshold = threshold
        print(f"Confidence threshold updated to {threshold}")


# ============================================================================
# Rule-Based Fallback Classifier (for initial testing without trained model)
# ============================================================================

class RuleBasedIntentClassifier:
    """
    Simple rule-based intent classifier for testing and fallback.
    
    This is used when a trained model is not available or as a fallback
    for very high-confidence keyword matches.
    """
    
    def __init__(self):
        """Initialize rule-based classifier with keyword patterns"""
        self.intent_keywords = {
            "object_detect": [
                "what", "see", "front", "detect", "object", "identify",
                "recognize", "look", "find", "spot", "locate", "where"
            ],
            "read_text": [
                "read", "text", "screen", "document", "paper", "sign",
                "label", "book", "page", "display", "writing", "written"
            ],
            "call_contact": [
                "call", "phone", "dial", "ring", "contact", "reach"
            ],
            "add_face": [
                "remember", "add", "save", "store", "face", "person",
                "recognize", "this is", "meet"
            ]
        }
    
    def predict(self, text: str) -> Tuple[str, float, Dict[str, float]]:
        """
        Predict intent using keyword matching.
        
        Args:
            text: Preprocessed text input
            
        Returns:
            Tuple of (predicted_intent, confidence, all_scores)
        """
        text_lower = text.lower()
        scores = {intent: 0.0 for intent in self.intent_keywords}
        
        # Count keyword matches
        for intent, keywords in self.intent_keywords.items():
            for keyword in keywords:
                if keyword in text_lower:
                    scores[intent] += 1.0
        
        # Normalize scores
        total_score = sum(scores.values())
        if total_score > 0:
            scores = {k: v / total_score for k, v in scores.items()}
        
        # Get best match
        if total_score > 0:
            predicted_intent = max(scores, key=scores.get)
            confidence = scores[predicted_intent]
        else:
            predicted_intent = "unknown"
            confidence = 0.0
        
        # Add unknown to scores
        scores["unknown"] = 1.0 - max(scores.values()) if scores else 1.0
        
        return predicted_intent, confidence, scores


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # For testing without a trained model, use rule-based classifier
    print("Testing Rule-Based Intent Classifier:")
    print("=" * 80)
    
    classifier = RuleBasedIntentClassifier()
    
    test_cases = [
        "what is in front of me",
        "read the text on the screen",
        "call mom",
        "remember this is john",
        "can you detect objects",
        "show me what you see"
    ]
    
    for text in test_cases:
        intent, confidence, all_probs = classifier.predict(text)
        print(f"\nText: {text}")
        print(f"Intent: {intent} (confidence: {confidence:.2f})")
        print(f"All probabilities: {all_probs}")
