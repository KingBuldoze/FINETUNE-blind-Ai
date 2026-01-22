"""
Slot Extraction Model using Token Classification

This module implements slot extraction for each intent using token-level
classification with transformer models and rule-based extraction.
"""

import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from typing import List, Dict, Tuple, Optional
import re
from pathlib import Path
import json


class SlotExtractor:
    """
    Token-level slot extractor for voice commands.
    
    Uses transformer-based token classification to extract slot values
    from preprocessed text based on the detected intent.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        model_path: Optional[str] = None,
        device: Optional[str] = None
    ):
        """
        Initialize slot extractor.
        
        Args:
            model_name: Hugging Face model name for base model
            model_path: Path to fine-tuned model (if available)
            device: Device to run model on ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.model_path = model_path
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # BIO tagging scheme labels
        self.slot_labels = [
            "O",  # Outside any slot
            "B-object_type", "I-object_type",
            "B-direction", "I-direction",
            "B-text_source", "I-text_source",
            "B-language", "I-language",
            "B-contact_name", "I-contact_name",
            "B-contact_type", "I-contact_type",
            "B-person_name", "I-person_name",
            "B-relationship", "I-relationship"
        ]
        
        self.num_labels = len(self.slot_labels)
        self.label_to_id = {label: idx for idx, label in enumerate(self.slot_labels)}
        self.id_to_label = {idx: label for idx, label in enumerate(self.slot_labels)}
        
        # Rule-based extractor as fallback
        self.rule_based_extractor = RuleBasedSlotExtractor()
    
    def extract_slots(self, text: str, intent: str) -> Dict[str, any]:
        """
        Extract slots from text based on intent.
        
        Args:
            text: Preprocessed text input
            intent: Detected intent
            
        Returns:
            Dictionary of extracted slot values
        """
        # Use rule-based extraction (transformer model would be used after training)
        return self.rule_based_extractor.extract_slots(text, intent)
    
    def extract_slots_batch(self, texts: List[str], intents: List[str]) -> List[Dict[str, any]]:
        """
        Extract slots for a batch of texts.
        
        Args:
            texts: List of preprocessed texts
            intents: List of detected intents
            
        Returns:
            List of slot dictionaries
        """
        return [self.extract_slots(text, intent) for text, intent in zip(texts, intents)]


# ============================================================================
# Rule-Based Slot Extractor
# ============================================================================

class RuleBasedSlotExtractor:
    """
    Rule-based slot extraction using patterns and keywords.
    
    This serves as a fallback and baseline for slot extraction,
    and can be used when a trained model is not available.
    """
    
    def __init__(self):
        """Initialize rule-based slot extractor"""
        # Direction keywords
        self.direction_keywords = {
            "front": ["front", "ahead", "forward"],
            "left": ["left"],
            "right": ["right"],
            "above": ["above", "up", "top"],
            "below": ["below", "down", "bottom"],
            "behind": ["behind", "back"]
        }
        
        # Text source keywords
        self.text_source_keywords = {
            "screen": ["screen", "display", "monitor"],
            "document": ["document", "doc", "file", "paper"],
            "sign": ["sign", "signboard", "board"],
            "book": ["book"],
            "label": ["label", "tag"],
            "paper": ["paper", "page"]
        }
        
        # Contact type keywords
        self.contact_type_keywords = {
            "mobile": ["mobile", "cell", "cellphone"],
            "home": ["home"],
            "work": ["work", "office"]
        }
        
        # Relationship keywords
        self.relationship_keywords = {
            "friend": ["friend"],
            "family": ["family", "relative"],
            "colleague": ["colleague", "coworker"]
        }
    
    def extract_slots(self, text: str, intent: str) -> Dict[str, any]:
        """
        Extract slots based on intent and text patterns.
        
        Args:
            text: Preprocessed text
            intent: Detected intent
            
        Returns:
            Dictionary of extracted slots
        """
        if intent == "object_detect":
            return self._extract_object_detect_slots(text)
        elif intent == "read_text":
            return self._extract_read_text_slots(text)
        elif intent == "call_contact":
            return self._extract_call_contact_slots(text)
        elif intent == "add_face":
            return self._extract_add_face_slots(text)
        else:
            return {}
    
    def _extract_object_detect_slots(self, text: str) -> Dict[str, any]:
        """Extract slots for object_detect intent"""
        slots = {
            "object_type": None,
            "direction": None
        }
        
        # Extract direction
        for direction, keywords in self.direction_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    slots["direction"] = direction
                    break
            if slots["direction"]:
                break
        
        # Extract object type (words between "detect/see/find" and direction/end)
        object_patterns = [
            r"(?:detect|see|find|identify|locate|spot)\s+(?:a\s+|an\s+|the\s+)?(\w+)",
            r"what\s+(?:is\s+)?(?:the\s+)?(\w+)",
            r"(\w+)\s+in\s+front"
        ]
        
        for pattern in object_patterns:
            match = re.search(pattern, text)
            if match:
                potential_object = match.group(1)
                # Filter out common non-object words
                if potential_object not in ["is", "in", "front", "of", "me", "there", "this", "that"]:
                    slots["object_type"] = potential_object
                    break
        
        return slots
    
    def _extract_read_text_slots(self, text: str) -> Dict[str, any]:
        """Extract slots for read_text intent"""
        slots = {
            "text_source": "general",
            "language": None
        }
        
        # Extract text source
        for source, keywords in self.text_source_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    slots["text_source"] = source
                    break
            if slots["text_source"] != "general":
                break
        
        # Extract language (if mentioned)
        language_pattern = r"in\s+(\w+)"
        match = re.search(language_pattern, text)
        if match:
            potential_lang = match.group(1)
            # Common languages
            if potential_lang in ["english", "spanish", "french", "german", "chinese", "hindi"]:
                slots["language"] = potential_lang
        
        return slots
    
    def _extract_call_contact_slots(self, text: str) -> Dict[str, any]:
        """Extract slots for call_contact intent"""
        slots = {
            "contact_name": None,
            "contact_type": None
        }
        
        # Extract contact type
        for contact_type, keywords in self.contact_type_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    slots["contact_type"] = contact_type
                    break
            if slots["contact_type"]:
                break
        
        # Extract contact name (words after "call")
        # Common patterns:
        # - "call [name]"
        # - "call [name] on [type]"
        # - "phone [name]"
        
        name_patterns = [
            r"(?:call|phone|dial|ring)\s+(.+?)(?:\s+on\s+|\s+at\s+|$)",
            r"(?:call|phone|dial|ring)\s+(.+)"
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, text)
            if match:
                potential_name = match.group(1).strip()
                # Clean up the name
                potential_name = re.sub(r'\s+(please|now|immediately)$', '', potential_name)
                
                # Remove contact type from name if present
                for keywords in self.contact_type_keywords.values():
                    for keyword in keywords:
                        potential_name = potential_name.replace(keyword, '').strip()
                
                if potential_name and len(potential_name) > 0:
                    slots["contact_name"] = potential_name
                    break
        
        return slots
    
    def _extract_add_face_slots(self, text: str) -> Dict[str, any]:
        """Extract slots for add_face intent"""
        slots = {
            "person_name": None,
            "relationship": None
        }
        
        # Extract relationship
        for relationship, keywords in self.relationship_keywords.items():
            for keyword in keywords:
                if keyword in text:
                    slots["relationship"] = relationship
                    break
            if slots["relationship"]:
                break
        
        # Extract person name
        # Common patterns:
        # - "remember this is [name]"
        # - "add [name]"
        # - "save [name]"
        # - "this is [name]"
        
        name_patterns = [
            r"(?:remember|add|save)\s+(?:this\s+is\s+)?(.+?)(?:\s+as\s+|\s+to\s+|$)",
            r"this\s+is\s+(.+?)(?:\s+my\s+|\s+a\s+|$)",
            r"(?:meet|recognize)\s+(.+)"
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, text)
            if match:
                potential_name = match.group(1).strip()
                # Clean up the name
                potential_name = re.sub(r'\s+(please|now)$', '', potential_name)
                
                # Remove relationship from name if present
                for keywords in self.relationship_keywords.values():
                    for keyword in keywords:
                        potential_name = potential_name.replace(keyword, '').strip()
                
                # Remove common articles
                potential_name = re.sub(r'^(a|an|the)\s+', '', potential_name)
                
                if potential_name and len(potential_name) > 0:
                    slots["person_name"] = potential_name
                    break
        
        return slots


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    print("Testing Rule-Based Slot Extractor:")
    print("=" * 80)
    
    extractor = RuleBasedSlotExtractor()
    
    test_cases = [
        ("what is in front of me", "object_detect"),
        ("detect a chair on the left", "object_detect"),
        ("read the text on the screen", "read_text"),
        ("read this document in spanish", "read_text"),
        ("call mom", "call_contact"),
        ("phone john smith on mobile", "call_contact"),
        ("remember this is sarah", "add_face"),
        ("add john as a friend", "add_face"),
    ]
    
    for text, intent in test_cases:
        slots = extractor.extract_slots(text, intent)
        print(f"\nText: {text}")
        print(f"Intent: {intent}")
        print(f"Extracted slots: {slots}")
