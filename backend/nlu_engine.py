"""
Main NLU Engine - Integrates preprocessing, intent classification, and slot extraction

This module provides the unified interface for processing voice-transcribed commands
and converting them into structured intent and slot outputs.
"""

from typing import Dict, List, Tuple, Optional
import time
from pathlib import Path

from utils.preprocessor import TextPreprocessor
from models.intent_classifier import IntentClassifier, RuleBasedIntentClassifier
from models.slot_extractor import SlotExtractor
from schemas import (
    IntentType, CommandOutput, validate_slots,
    get_intent_description, get_required_slots
)


class NLUEngine:
    """
    Main Natural Language Understanding Engine.
    
    Orchestrates the full NLU pipeline:
    1. Text preprocessing and normalization
    2. Intent classification
    3. Slot extraction
    4. Validation and output formatting
    """
    
    def __init__(
        self,
        use_transformer_model: bool = False,
        model_path: Optional[str] = None,
        confidence_threshold: float = 0.7,
        device: Optional[str] = None
    ):
        """
        Initialize NLU engine.
        
        Args:
            use_transformer_model: Whether to use transformer-based models (requires training)
            model_path: Path to trained models
            confidence_threshold: Minimum confidence for valid predictions
            device: Device for model inference ('cuda', 'cpu', or None)
        """
        self.use_transformer_model = use_transformer_model
        self.confidence_threshold = confidence_threshold
        
        # Initialize preprocessor
        self.preprocessor = TextPreprocessor(
            remove_fillers=True,
            expand_contractions=True
        )
        
        # Initialize intent classifier
        if use_transformer_model and model_path:
            print("Initializing transformer-based intent classifier...")
            self.intent_classifier = IntentClassifier(
                model_path=model_path,
                device=device,
                confidence_threshold=confidence_threshold
            )
        else:
            print("Initializing rule-based intent classifier...")
            self.intent_classifier = RuleBasedIntentClassifier()
        
        # Initialize slot extractor
        self.slot_extractor = SlotExtractor(
            model_path=model_path,
            device=device
        )
        
        print("NLU Engine initialized successfully!")
    
    def process_command(self, raw_text: str) -> CommandOutput:
        """
        Process a single voice command through the full NLU pipeline.
        
        Args:
            raw_text: Raw voice-transcribed text
            
        Returns:
            CommandOutput with intent, slots, and metadata
        """
        start_time = time.time()
        
        # Step 1: Preprocess text
        normalized_text = self.preprocessor.preprocess(raw_text)
        
        # Handle empty input
        if not normalized_text:
            return CommandOutput(
                intent=IntentType.UNKNOWN,
                confidence=0.0,
                slots={},
                raw_text=raw_text,
                normalized_text=normalized_text,
                is_valid=False,
                error_message="Empty or invalid input after preprocessing"
            )
        
        # Step 2: Classify intent
        intent_str, confidence, all_probs = self.intent_classifier.predict(normalized_text)
        intent = IntentType(intent_str)
        
        # Step 3: Extract slots based on intent
        if intent != IntentType.UNKNOWN:
            raw_slots = self.slot_extractor.extract_slots(normalized_text, intent_str)
        else:
            raw_slots = {}
        
        # Step 4: Validate slots
        is_valid, error_message, validated_slots = validate_slots(intent, raw_slots)
        
        # Step 5: Check required slots
        if is_valid:
            required_slots = get_required_slots(intent)
            for slot_name in required_slots:
                if slot_name not in validated_slots or validated_slots[slot_name] is None:
                    is_valid = False
                    error_message = f"Missing required slot: {slot_name}"
                    break
        
        # Step 6: Apply confidence threshold
        if confidence < self.confidence_threshold and intent != IntentType.UNKNOWN:
            is_valid = False
            error_message = f"Low confidence ({confidence:.2f}) - below threshold ({self.confidence_threshold})"
        
        # Create output
        output = CommandOutput(
            intent=intent,
            confidence=confidence,
            slots=validated_slots,
            raw_text=raw_text,
            normalized_text=normalized_text,
            is_valid=is_valid,
            error_message=error_message
        )
        
        processing_time = time.time() - start_time
        
        return output
    
    def process_batch(self, raw_texts: List[str]) -> List[CommandOutput]:
        """
        Process a batch of voice commands.
        
        Args:
            raw_texts: List of raw voice-transcribed texts
            
        Returns:
            List of CommandOutput objects
        """
        return [self.process_command(text) for text in raw_texts]
    
    def get_intent_probabilities(self, raw_text: str) -> Dict[str, float]:
        """
        Get probability distribution over all intents for a command.
        
        Args:
            raw_text: Raw voice-transcribed text
            
        Returns:
            Dictionary mapping intent names to probabilities
        """
        normalized_text = self.preprocessor.preprocess(raw_text)
        _, _, all_probs = self.intent_classifier.predict(normalized_text)
        return all_probs
    
    def update_confidence_threshold(self, threshold: float):
        """
        Update confidence threshold for intent classification.
        
        Args:
            threshold: New confidence threshold (0.0 to 1.0)
        """
        self.confidence_threshold = threshold
        if hasattr(self.intent_classifier, 'update_confidence_threshold'):
            self.intent_classifier.update_confidence_threshold(threshold)
    
    def get_engine_info(self) -> Dict[str, any]:
        """
        Get information about the NLU engine configuration.
        
        Returns:
            Dictionary with engine configuration details
        """
        return {
            'use_transformer_model': self.use_transformer_model,
            'confidence_threshold': self.confidence_threshold,
            'preprocessor': {
                'remove_fillers': self.preprocessor.remove_fillers,
                'expand_contractions': self.preprocessor.expand_contractions
            },
            'supported_intents': [intent.value for intent in IntentType],
            'intent_descriptions': {
                intent.value: get_intent_description(intent)
                for intent in IntentType
            }
        }


# ============================================================================
# Convenience Functions
# ============================================================================

# Global NLU engine instance
_global_engine: Optional[NLUEngine] = None


def get_nlu_engine(
    use_transformer_model: bool = False,
    model_path: Optional[str] = None,
    confidence_threshold: float = 0.7,
    device: Optional[str] = None
) -> NLUEngine:
    """
    Get or create global NLU engine instance.
    
    Args:
        use_transformer_model: Whether to use transformer models
        model_path: Path to trained models
        confidence_threshold: Confidence threshold
        device: Device for inference
        
    Returns:
        NLU engine instance
    """
    global _global_engine
    
    if _global_engine is None:
        _global_engine = NLUEngine(
            use_transformer_model=use_transformer_model,
            model_path=model_path,
            confidence_threshold=confidence_threshold,
            device=device
        )
    
    return _global_engine


def process_command(raw_text: str) -> CommandOutput:
    """
    Process a command using the global NLU engine.
    
    Args:
        raw_text: Raw voice-transcribed text
        
    Returns:
        CommandOutput object
    """
    engine = get_nlu_engine()
    return engine.process_command(raw_text)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("Testing NLU Engine:")
    print("=" * 80)
    
    # Initialize engine with rule-based models
    engine = NLUEngine(use_transformer_model=False)
    
    # Test cases with various noise levels
    test_cases = [
        "Um, can you like, read what's on the screen?",
        "Hey, what's in front of me?",
        "Call mom please",
        "I mean, can you remember this is John?",
        "Detect objects on the left",
        "Read this document",
        "Phone Sarah on mobile",
        "Add this person as a friend",
        "gibberish nonsense text",  # Should return unknown
        "",  # Empty input
    ]
    
    print("\nProcessing test commands:\n")
    
    for i, text in enumerate(test_cases, 1):
        print(f"\n{i}. Raw input: '{text}'")
        print("-" * 80)
        
        result = engine.process_command(text)
        
        print(f"   Normalized: '{result.normalized_text}'")
        print(f"   Intent: {result.intent.value} (confidence: {result.confidence:.2f})")
        print(f"   Slots: {result.slots}")
        print(f"   Valid: {result.is_valid}")
        if result.error_message:
            print(f"   Error: {result.error_message}")
    
    # Test batch processing
    print("\n\n" + "=" * 80)
    print("Testing batch processing:")
    print("=" * 80)
    
    batch_texts = [
        "what do you see",
        "call john",
        "read the sign"
    ]
    
    results = engine.process_batch(batch_texts)
    
    for text, result in zip(batch_texts, results):
        print(f"\n'{text}' -> {result.intent.value} ({result.confidence:.2f})")
    
    # Engine info
    print("\n\n" + "=" * 80)
    print("Engine Information:")
    print("=" * 80)
    print(engine.get_engine_info())
