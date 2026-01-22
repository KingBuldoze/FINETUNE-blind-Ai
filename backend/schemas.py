"""
Intent and Slot Schema Definitions for Voice Assistant Command Understanding

This module defines the strict JSON schemas for all supported intents and their slots.
Each intent has a specific schema that validates the extracted slot values.
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, validator
from enum import Enum


class IntentType(str, Enum):
    """Supported intent types"""
    OBJECT_DETECT = "object_detect"
    READ_TEXT = "read_text"
    CALL_CONTACT = "call_contact"
    ADD_FACE = "add_face"
    UNKNOWN = "unknown"


class TextSource(str, Enum):
    """Valid text sources for read_text intent"""
    DOCUMENT = "document"
    SCREEN = "screen"
    SIGN = "sign"
    PAPER = "paper"
    BOOK = "book"
    LABEL = "label"
    GENERAL = "general"


# ============================================================================
# Slot Schemas for Each Intent
# ============================================================================

class ObjectDetectSlots(BaseModel):
    """Slots for object_detect intent"""
    object_type: Optional[str] = Field(
        None,
        description="Specific object to detect (e.g., 'chair', 'person', 'door'). None means detect all objects."
    )
    direction: Optional[str] = Field(
        None,
        description="Direction to look (e.g., 'front', 'left', 'right', 'above', 'below')"
    )
    
    class Config:
        schema_extra = {
            "examples": [
                {"object_type": None, "direction": None},
                {"object_type": "chair", "direction": "front"},
                {"object_type": "person", "direction": None}
            ]
        }


class ReadTextSlots(BaseModel):
    """Slots for read_text intent"""
    text_source: str = Field(
        default="general",
        description="Source of text to read"
    )
    language: Optional[str] = Field(
        None,
        description="Language of the text (e.g., 'english', 'spanish')"
    )
    
    @validator('text_source')
    def validate_text_source(cls, v):
        """Normalize text source to standard values"""
        v_lower = v.lower()
        # Map common variations to standard values
        source_mapping = {
            'screen': 'screen',
            'display': 'screen',
            'monitor': 'screen',
            'document': 'document',
            'doc': 'document',
            'file': 'document',
            'paper': 'paper',
            'page': 'paper',
            'sign': 'sign',
            'signboard': 'sign',
            'book': 'book',
            'label': 'label',
            'tag': 'label',
        }
        return source_mapping.get(v_lower, 'general')
    
    class Config:
        schema_extra = {
            "examples": [
                {"text_source": "screen", "language": None},
                {"text_source": "document", "language": "english"},
                {"text_source": "sign", "language": None}
            ]
        }


class CallContactSlots(BaseModel):
    """Slots for call_contact intent"""
    contact_name: str = Field(
        ...,
        description="Name of the contact to call (required)"
    )
    contact_type: Optional[str] = Field(
        None,
        description="Type of contact (e.g., 'mobile', 'home', 'work')"
    )
    
    @validator('contact_name')
    def validate_contact_name(cls, v):
        """Ensure contact name is not empty"""
        if not v or not v.strip():
            raise ValueError("Contact name cannot be empty")
        return v.strip()
    
    class Config:
        schema_extra = {
            "examples": [
                {"contact_name": "mom", "contact_type": None},
                {"contact_name": "John Smith", "contact_type": "mobile"},
                {"contact_name": "Dr. Johnson", "contact_type": "work"}
            ]
        }


class AddFaceSlots(BaseModel):
    """Slots for add_face intent"""
    person_name: str = Field(
        ...,
        description="Name of the person to remember (required)"
    )
    relationship: Optional[str] = Field(
        None,
        description="Relationship to user (e.g., 'friend', 'family', 'colleague')"
    )
    
    @validator('person_name')
    def validate_person_name(cls, v):
        """Ensure person name is not empty"""
        if not v or not v.strip():
            raise ValueError("Person name cannot be empty")
        return v.strip()
    
    class Config:
        schema_extra = {
            "examples": [
                {"person_name": "John", "relationship": None},
                {"person_name": "Sarah", "relationship": "friend"},
                {"person_name": "Dr. Smith", "relationship": "colleague"}
            ]
        }


# ============================================================================
# Command Understanding Output Schema
# ============================================================================

class CommandOutput(BaseModel):
    """Standard output format for all processed commands"""
    intent: IntentType = Field(
        ...,
        description="Detected intent type"
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score for intent classification (0.0 to 1.0)"
    )
    slots: Dict[str, Any] = Field(
        default_factory=dict,
        description="Extracted slot values specific to the intent"
    )
    raw_text: str = Field(
        ...,
        description="Original input text"
    )
    normalized_text: str = Field(
        ...,
        description="Preprocessed and normalized text"
    )
    is_valid: bool = Field(
        default=True,
        description="Whether the command is valid and actionable"
    )
    error_message: Optional[str] = Field(
        None,
        description="Error message if command is invalid or ambiguous"
    )
    
    class Config:
        schema_extra = {
            "examples": [
                {
                    "intent": "call_contact",
                    "confidence": 0.95,
                    "slots": {"contact_name": "mom", "contact_type": None},
                    "raw_text": "call mom",
                    "normalized_text": "call mom",
                    "is_valid": True,
                    "error_message": None
                },
                {
                    "intent": "object_detect",
                    "confidence": 0.88,
                    "slots": {"object_type": None, "direction": "front"},
                    "raw_text": "what's in front of me",
                    "normalized_text": "what is in front of me",
                    "is_valid": True,
                    "error_message": None
                }
            ]
        }


# ============================================================================
# Schema Mapping and Validation
# ============================================================================

INTENT_SLOT_SCHEMAS = {
    IntentType.OBJECT_DETECT: ObjectDetectSlots,
    IntentType.READ_TEXT: ReadTextSlots,
    IntentType.CALL_CONTACT: CallContactSlots,
    IntentType.ADD_FACE: AddFaceSlots,
}


def validate_slots(intent: IntentType, slots: Dict[str, Any]) -> tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Validate slots against the schema for a given intent.
    
    Args:
        intent: The detected intent type
        slots: Raw slot dictionary to validate
        
    Returns:
        Tuple of (is_valid, error_message, validated_slots)
    """
    if intent == IntentType.UNKNOWN:
        return False, "Unknown intent cannot be validated", {}
    
    if intent not in INTENT_SLOT_SCHEMAS:
        return False, f"No schema defined for intent: {intent}", {}
    
    schema_class = INTENT_SLOT_SCHEMAS[intent]
    
    try:
        # Validate and parse slots using Pydantic
        validated = schema_class(**slots)
        return True, None, validated.dict()
    except Exception as e:
        return False, f"Slot validation error: {str(e)}", slots


def get_intent_description(intent: IntentType) -> str:
    """Get human-readable description of an intent"""
    descriptions = {
        IntentType.OBJECT_DETECT: "Detect objects in the environment using computer vision",
        IntentType.READ_TEXT: "Read and speak text from various sources using OCR",
        IntentType.CALL_CONTACT: "Initiate a phone call to a saved contact",
        IntentType.ADD_FACE: "Add a person's face to the recognition database",
        IntentType.UNKNOWN: "Intent could not be determined"
    }
    return descriptions.get(intent, "No description available")


def get_required_slots(intent: IntentType) -> List[str]:
    """Get list of required slot names for an intent"""
    required_slots = {
        IntentType.OBJECT_DETECT: [],
        IntentType.READ_TEXT: [],
        IntentType.CALL_CONTACT: ["contact_name"],
        IntentType.ADD_FACE: ["person_name"],
        IntentType.UNKNOWN: []
    }
    return required_slots.get(intent, [])
