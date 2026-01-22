"""
FastAPI Main Application - Voice Assistant Command Understanding API

This module implements the REST API for processing voice commands,
with endpoints for command processing, intent listing, health checks, and feedback.
"""

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import time
from datetime import datetime
from typing import Dict, Any

from config import settings
from api_models import (
    CommandRequest, BatchCommandRequest, FeedbackRequest,
    CommandResponse, BatchCommandResponse, IntentsResponse,
    HealthResponse, StatisticsResponse, ErrorResponse,
    FeedbackResponse, IntentInfo
)
from nlu_engine import NLUEngine
from command_router import CommandRouter
from schemas import IntentType, get_intent_description, get_required_slots


# ============================================================================
# Application Lifecycle
# ============================================================================

# Global instances
nlu_engine: NLUEngine = None
command_router: CommandRouter = None
app_start_time: datetime = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global nlu_engine, command_router, app_start_time
    
    # Startup
    print("=" * 80)
    print(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    print("=" * 80)
    
    app_start_time = datetime.now()
    
    # Initialize NLU engine
    print("\nInitializing NLU Engine...")
    nlu_engine = NLUEngine(
        use_transformer_model=settings.USE_TRANSFORMER_MODEL,
        model_path=None,  # Will use rule-based for now
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        device=settings.DEVICE
    )
    
    # Initialize command router
    print("Initializing Command Router...")
    command_router = CommandRouter(enable_logging=settings.ENABLE_COMMAND_LOGGING)
    
    print("\n" + "=" * 80)
    print("Application started successfully!")
    print(f"API available at http://{settings.API_HOST}:{settings.API_PORT}")
    print(f"Documentation at http://{settings.API_HOST}:{settings.API_PORT}/docs")
    print("=" * 80 + "\n")
    
    yield
    
    # Shutdown
    print("\nShutting down application...")
    print("Goodbye!")


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title=settings.APP_NAME,
    description=settings.APP_DESCRIPTION,
    version=settings.APP_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================================
# API Endpoints
# ============================================================================

@app.get("/", tags=["General"])
async def root():
    """Root endpoint with API information"""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "description": settings.APP_DESCRIPTION,
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        timestamp=datetime.now().isoformat(),
        nlu_engine_ready=nlu_engine is not None,
        model_type="rule-based" if not settings.USE_TRANSFORMER_MODEL else "transformer"
    )


@app.post("/process_command", response_model=CommandResponse, tags=["Commands"])
async def process_command(request: CommandRequest):
    """
    Process a single voice command through the NLU pipeline.
    
    - **text**: Raw voice-transcribed text to process
    
    Returns the detected intent, extracted slots, and action result.
    """
    try:
        start_time = time.time()
        
        # Process command through NLU engine
        command_output = nlu_engine.process_command(request.text)
        
        # Route to action handler
        action_result = command_router.route_command(command_output)
        
        processing_time = time.time() - start_time
        
        # Build response
        response = CommandResponse(
            intent=command_output.intent.value,
            confidence=command_output.confidence,
            slots=command_output.slots,
            raw_text=command_output.raw_text,
            normalized_text=command_output.normalized_text,
            is_valid=command_output.is_valid,
            error_message=command_output.error_message,
            action_result=action_result.to_dict() if action_result else None,
            processing_time=processing_time
        )
        
        return response
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing command: {str(e)}"
        )


@app.post("/process_batch", response_model=BatchCommandResponse, tags=["Commands"])
async def process_batch(request: BatchCommandRequest):
    """
    Process multiple voice commands in batch.
    
    - **texts**: List of raw voice-transcribed texts (max 32)
    
    Returns results for all commands.
    """
    try:
        start_time = time.time()
        
        results = []
        successful = 0
        failed = 0
        
        for text in request.texts:
            # Process each command
            command_output = nlu_engine.process_command(text)
            action_result = command_router.route_command(command_output)
            
            if command_output.is_valid:
                successful += 1
            else:
                failed += 1
            
            # Build individual response
            cmd_response = CommandResponse(
                intent=command_output.intent.value,
                confidence=command_output.confidence,
                slots=command_output.slots,
                raw_text=command_output.raw_text,
                normalized_text=command_output.normalized_text,
                is_valid=command_output.is_valid,
                error_message=command_output.error_message,
                action_result=action_result.to_dict() if action_result else None,
                processing_time=None
            )
            results.append(cmd_response)
        
        total_time = time.time() - start_time
        
        return BatchCommandResponse(
            results=results,
            total_commands=len(request.texts),
            successful_commands=successful,
            failed_commands=failed,
            total_processing_time=total_time
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing batch: {str(e)}"
        )


@app.get("/intents", response_model=IntentsResponse, tags=["Intents"])
async def list_intents():
    """
    List all supported intents with descriptions and examples.
    """
    intent_examples = {
        IntentType.OBJECT_DETECT: [
            "what's in front of me",
            "detect objects on the left",
            "what do you see",
            "find a chair"
        ],
        IntentType.READ_TEXT: [
            "read the text on the screen",
            "read this document",
            "what does the sign say",
            "read the label"
        ],
        IntentType.CALL_CONTACT: [
            "call mom",
            "phone john on mobile",
            "dial sarah",
            "call dr. smith at work"
        ],
        IntentType.ADD_FACE: [
            "remember this is john",
            "add sarah to face database",
            "save this person as mike",
            "this is my friend alex"
        ]
    }
    
    intents = []
    for intent in IntentType:
        if intent == IntentType.UNKNOWN:
            continue
        
        required_slots = get_required_slots(intent)
        
        # Get all slots for this intent (required + optional)
        all_slots = {
            IntentType.OBJECT_DETECT: ["object_type", "direction"],
            IntentType.READ_TEXT: ["text_source", "language"],
            IntentType.CALL_CONTACT: ["contact_name", "contact_type"],
            IntentType.ADD_FACE: ["person_name", "relationship"]
        }
        
        optional_slots = [s for s in all_slots.get(intent, []) if s not in required_slots]
        
        intent_info = IntentInfo(
            name=intent.value,
            description=get_intent_description(intent),
            required_slots=required_slots,
            optional_slots=optional_slots,
            example_commands=intent_examples.get(intent, [])
        )
        intents.append(intent_info)
    
    return IntentsResponse(
        intents=intents,
        total_intents=len(intents)
    )


@app.get("/statistics", response_model=StatisticsResponse, tags=["Monitoring"])
async def get_statistics():
    """
    Get system statistics including command counts and performance metrics.
    """
    stats = command_router.get_statistics()
    
    # Calculate uptime
    uptime = datetime.now() - app_start_time
    uptime_str = str(uptime).split('.')[0]  # Remove microseconds
    
    return StatisticsResponse(
        total_commands=stats['total_commands'],
        by_intent=stats['by_intent'],
        by_status=stats['by_status'],
        average_execution_time=stats['average_execution_time'],
        success_rate=stats['success_rate'],
        uptime=uptime_str
    )


@app.get("/history", tags=["Monitoring"])
async def get_command_history(limit: int = 50):
    """
    Get command processing history.
    
    - **limit**: Maximum number of recent commands to return (default: 50)
    """
    history = command_router.get_command_history(limit=limit)
    return {
        "history": history,
        "count": len(history)
    }


@app.post("/feedback", response_model=FeedbackResponse, tags=["Feedback"])
async def submit_feedback(request: FeedbackRequest):
    """
    Submit feedback on command processing for model improvement.
    
    This endpoint collects user feedback to improve the NLU models.
    """
    import hashlib
    
    # Generate feedback ID
    feedback_id = hashlib.md5(
        f"{request.command_text}{datetime.now().isoformat()}".encode()
    ).hexdigest()[:12]
    
    # In production, save feedback to database
    # For now, just log it
    print(f"\nFeedback received (ID: {feedback_id}):")
    print(f"  Command: {request.command_text}")
    print(f"  Predicted: {request.predicted_intent}")
    print(f"  Correct: {request.correct_intent}")
    print(f"  Notes: {request.feedback_notes}")
    
    return FeedbackResponse(
        status="success",
        message="Feedback received successfully",
        feedback_id=feedback_id
    )


@app.delete("/history", tags=["Monitoring"])
async def clear_history():
    """Clear command history"""
    command_router.clear_history()
    return {"status": "success", "message": "Command history cleared"}


@app.get("/engine_info", tags=["General"])
async def get_engine_info():
    """Get NLU engine configuration information"""
    return nlu_engine.get_engine_info()


# ============================================================================
# Error Handlers
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="HTTPException",
            message=exc.detail,
            detail=str(exc)
        ).dict()
    )


@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    """Handle general exceptions"""
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error="InternalServerError",
            message="An unexpected error occurred",
            detail=str(exc) if settings.DEBUG else None
        ).dict()
    )


# ============================================================================
# Run Application
# ============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD
    )
