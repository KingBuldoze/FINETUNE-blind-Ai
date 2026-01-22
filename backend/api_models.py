"""
Pydantic Models for API Request/Response Validation

This module defines the data models for API endpoints using Pydantic
for automatic validation and documentation.
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, Dict, Any, List
from datetime import datetime


# ============================================================================
# Request Models
# ============================================================================

class CommandRequest(BaseModel):
    """Request model for processing a voice command"""
    text: str = Field(
        ...,
        description="Raw voice-transcribed text to process",
        min_length=1,
        max_length=512,
        example="what's in front of me"
    )
    
    @validator('text')
    def text_not_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Text cannot be empty')
        return v.strip()
    
    class Config:
        schema_extra = {
            "example": {
                "text": "read the text on the screen"
            }
        }


class BatchCommandRequest(BaseModel):
    """Request model for processing multiple commands"""
    texts: List[str] = Field(
        ...,
        description="List of raw voice-transcribed texts",
        min_items=1,
        max_items=32
    )
    
    @validator('texts')
    def validate_texts(cls, v):
        if not v:
            raise ValueError('Texts list cannot be empty')
        # Filter out empty strings
        v = [text.strip() for text in v if text and text.strip()]
        if not v:
            raise ValueError('All texts are empty')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "texts": [
                    "what do you see",
                    "call mom",
                    "read this document"
                ]
            }
        }


class FeedbackRequest(BaseModel):
    """Request model for user feedback on command processing"""
    command_text: str = Field(..., description="Original command text")
    predicted_intent: str = Field(..., description="Intent predicted by system")
    correct_intent: str = Field(..., description="Correct intent according to user")
    predicted_slots: Dict[str, Any] = Field(default_factory=dict, description="Slots predicted by system")
    correct_slots: Dict[str, Any] = Field(default_factory=dict, description="Correct slots according to user")
    feedback_notes: Optional[str] = Field(None, description="Additional feedback notes")
    
    class Config:
        schema_extra = {
            "example": {
                "command_text": "call john",
                "predicted_intent": "call_contact",
                "correct_intent": "call_contact",
                "predicted_slots": {"contact_name": "john"},
                "correct_slots": {"contact_name": "john", "contact_type": "mobile"},
                "feedback_notes": "Should default to mobile"
            }
        }


# ============================================================================
# Response Models
# ============================================================================

class CommandResponse(BaseModel):
    """Response model for processed command"""
    intent: str = Field(..., description="Detected intent")
    confidence: float = Field(..., description="Confidence score (0.0 to 1.0)")
    slots: Dict[str, Any] = Field(default_factory=dict, description="Extracted slot values")
    raw_text: str = Field(..., description="Original input text")
    normalized_text: str = Field(..., description="Preprocessed text")
    is_valid: bool = Field(..., description="Whether command is valid and actionable")
    error_message: Optional[str] = Field(None, description="Error message if invalid")
    action_result: Optional[Dict[str, Any]] = Field(None, description="Result from action handler")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")
    
    class Config:
        schema_extra = {
            "example": {
                "intent": "call_contact",
                "confidence": 0.95,
                "slots": {"contact_name": "mom", "contact_type": "mobile"},
                "raw_text": "call mom",
                "normalized_text": "call mom",
                "is_valid": True,
                "error_message": None,
                "action_result": {
                    "status": "success",
                    "message": "Calling mom on mobile",
                    "phone_number": "+1-555-0101"
                },
                "processing_time": 0.123
            }
        }


class BatchCommandResponse(BaseModel):
    """Response model for batch command processing"""
    results: List[CommandResponse] = Field(..., description="List of command results")
    total_commands: int = Field(..., description="Total number of commands processed")
    successful_commands: int = Field(..., description="Number of successful commands")
    failed_commands: int = Field(..., description="Number of failed commands")
    total_processing_time: float = Field(..., description="Total processing time in seconds")


class IntentInfo(BaseModel):
    """Information about a supported intent"""
    name: str = Field(..., description="Intent name")
    description: str = Field(..., description="Intent description")
    required_slots: List[str] = Field(default_factory=list, description="Required slot names")
    optional_slots: List[str] = Field(default_factory=list, description="Optional slot names")
    example_commands: List[str] = Field(default_factory=list, description="Example commands")


class IntentsResponse(BaseModel):
    """Response model for listing all intents"""
    intents: List[IntentInfo] = Field(..., description="List of supported intents")
    total_intents: int = Field(..., description="Total number of intents")


class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str = Field(..., description="Service status")
    version: str = Field(..., description="API version")
    timestamp: str = Field(..., description="Current timestamp")
    nlu_engine_ready: bool = Field(..., description="Whether NLU engine is initialized")
    model_type: str = Field(..., description="Type of model being used")


class StatisticsResponse(BaseModel):
    """Response model for system statistics"""
    total_commands: int = Field(..., description="Total commands processed")
    by_intent: Dict[str, int] = Field(default_factory=dict, description="Commands by intent")
    by_status: Dict[str, int] = Field(default_factory=dict, description="Commands by status")
    average_execution_time: float = Field(..., description="Average execution time in seconds")
    success_rate: float = Field(..., description="Success rate percentage")
    uptime: Optional[str] = Field(None, description="System uptime")


class ErrorResponse(BaseModel):
    """Response model for errors"""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
    
    class Config:
        schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input text",
                "detail": "Text cannot be empty",
                "timestamp": "2026-01-22T22:50:00"
            }
        }


class FeedbackResponse(BaseModel):
    """Response model for feedback submission"""
    status: str = Field(..., description="Feedback submission status")
    message: str = Field(..., description="Confirmation message")
    feedback_id: str = Field(..., description="Unique feedback identifier")


# ============================================================================
# WebSocket Models
# ============================================================================

class WebSocketMessage(BaseModel):
    """Model for WebSocket messages"""
    type: str = Field(..., description="Message type (command, response, error)")
    data: Dict[str, Any] = Field(default_factory=dict, description="Message data")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())
