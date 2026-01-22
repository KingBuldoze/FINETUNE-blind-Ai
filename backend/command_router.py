"""
Command Router - Dispatches commands to appropriate action handlers

This module routes validated NLU outputs to the correct downstream modules
(object detection, OCR, contacts, face database) based on intent.
"""

from typing import Dict, Any, Optional, Callable
import logging
from datetime import datetime
from enum import Enum

from schemas import IntentType, CommandOutput


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ActionStatus(str, Enum):
    """Status of action execution"""
    SUCCESS = "success"
    FAILED = "failed"
    PENDING = "pending"
    INVALID_COMMAND = "invalid_command"


class ActionResult:
    """Result of executing an action"""
    
    def __init__(
        self,
        status: ActionStatus,
        intent: IntentType,
        data: Optional[Dict[str, Any]] = None,
        error_message: Optional[str] = None,
        execution_time: Optional[float] = None
    ):
        self.status = status
        self.intent = intent
        self.data = data or {}
        self.error_message = error_message
        self.execution_time = execution_time
        self.timestamp = datetime.now().isoformat()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'status': self.status.value,
            'intent': self.intent.value,
            'data': self.data,
            'error_message': self.error_message,
            'execution_time': self.execution_time,
            'timestamp': self.timestamp
        }


class CommandRouter:
    """
    Routes validated commands to appropriate action handlers.
    
    Maintains a registry of action handlers for each intent and
    dispatches commands with proper error handling and logging.
    """
    
    def __init__(self, enable_logging: bool = True):
        """
        Initialize command router.
        
        Args:
            enable_logging: Whether to log command routing
        """
        self.enable_logging = enable_logging
        self.action_handlers: Dict[IntentType, Callable] = {}
        self.command_history: list = []
        
        # Register default handlers (will be replaced with real implementations)
        self._register_default_handlers()
    
    def _register_default_handlers(self):
        """Register default mock action handlers"""
        from action_handlers import (
            handle_object_detect,
            handle_read_text,
            handle_call_contact,
            handle_add_face,
            handle_unknown
        )
        
        self.register_handler(IntentType.OBJECT_DETECT, handle_object_detect)
        self.register_handler(IntentType.READ_TEXT, handle_read_text)
        self.register_handler(IntentType.CALL_CONTACT, handle_call_contact)
        self.register_handler(IntentType.ADD_FACE, handle_add_face)
        self.register_handler(IntentType.UNKNOWN, handle_unknown)
    
    def register_handler(self, intent: IntentType, handler: Callable):
        """
        Register an action handler for an intent.
        
        Args:
            intent: Intent type
            handler: Callable that takes (slots: Dict) and returns ActionResult
        """
        self.action_handlers[intent] = handler
        if self.enable_logging:
            logger.info(f"Registered handler for intent: {intent.value}")
    
    def route_command(self, command_output: CommandOutput) -> ActionResult:
        """
        Route a command to its appropriate handler.
        
        Args:
            command_output: Validated command output from NLU engine
            
        Returns:
            ActionResult from executing the command
        """
        import time
        start_time = time.time()
        
        # Log command
        if self.enable_logging:
            logger.info(f"Routing command: intent={command_output.intent.value}, "
                       f"confidence={command_output.confidence:.2f}, "
                       f"valid={command_output.is_valid}")
        
        # Check if command is valid
        if not command_output.is_valid:
            result = ActionResult(
                status=ActionStatus.INVALID_COMMAND,
                intent=command_output.intent,
                error_message=command_output.error_message or "Invalid command"
            )
            self._log_command(command_output, result)
            return result
        
        # Get handler for intent
        handler = self.action_handlers.get(command_output.intent)
        
        if handler is None:
            error_msg = f"No handler registered for intent: {command_output.intent.value}"
            logger.error(error_msg)
            result = ActionResult(
                status=ActionStatus.FAILED,
                intent=command_output.intent,
                error_message=error_msg
            )
            self._log_command(command_output, result)
            return result
        
        # Execute handler
        try:
            result = handler(command_output.slots)
            result.execution_time = time.time() - start_time
            
            if self.enable_logging:
                logger.info(f"Command executed successfully: {command_output.intent.value} "
                           f"in {result.execution_time:.3f}s")
        
        except Exception as e:
            error_msg = f"Error executing handler: {str(e)}"
            logger.error(error_msg, exc_info=True)
            result = ActionResult(
                status=ActionStatus.FAILED,
                intent=command_output.intent,
                error_message=error_msg,
                execution_time=time.time() - start_time
            )
        
        # Log to history
        self._log_command(command_output, result)
        
        return result
    
    def _log_command(self, command_output: CommandOutput, result: ActionResult):
        """Log command to history"""
        self.command_history.append({
            'timestamp': result.timestamp,
            'raw_text': command_output.raw_text,
            'normalized_text': command_output.normalized_text,
            'intent': command_output.intent.value,
            'confidence': command_output.confidence,
            'slots': command_output.slots,
            'is_valid': command_output.is_valid,
            'status': result.status.value,
            'execution_time': result.execution_time,
            'error_message': result.error_message
        })
    
    def get_command_history(self, limit: Optional[int] = None) -> list:
        """
        Get command history.
        
        Args:
            limit: Maximum number of commands to return (most recent first)
            
        Returns:
            List of command history entries
        """
        if limit:
            return self.command_history[-limit:]
        return self.command_history
    
    def clear_history(self):
        """Clear command history"""
        self.command_history = []
        if self.enable_logging:
            logger.info("Command history cleared")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get routing statistics.
        
        Returns:
            Dictionary with routing statistics
        """
        if not self.command_history:
            return {
                'total_commands': 0,
                'by_intent': {},
                'by_status': {},
                'average_execution_time': 0.0,
                'success_rate': 0.0
            }
        
        total = len(self.command_history)
        
        # Count by intent
        by_intent = {}
        for cmd in self.command_history:
            intent = cmd['intent']
            by_intent[intent] = by_intent.get(intent, 0) + 1
        
        # Count by status
        by_status = {}
        for cmd in self.command_history:
            status = cmd['status']
            by_status[status] = by_status.get(status, 0) + 1
        
        # Average execution time
        exec_times = [cmd['execution_time'] for cmd in self.command_history 
                     if cmd['execution_time'] is not None]
        avg_exec_time = sum(exec_times) / len(exec_times) if exec_times else 0.0
        
        # Success rate
        successes = by_status.get('success', 0)
        success_rate = (successes / total) * 100 if total > 0 else 0.0
        
        return {
            'total_commands': total,
            'by_intent': by_intent,
            'by_status': by_status,
            'average_execution_time': avg_exec_time,
            'success_rate': success_rate
        }


# ============================================================================
# Global Router Instance
# ============================================================================

_global_router: Optional[CommandRouter] = None


def get_router() -> CommandRouter:
    """Get or create global command router instance"""
    global _global_router
    
    if _global_router is None:
        _global_router = CommandRouter()
    
    return _global_router


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    from nlu_engine import NLUEngine
    
    print("Testing Command Router:")
    print("=" * 80)
    
    # Initialize NLU engine and router
    nlu_engine = NLUEngine(use_transformer_model=False)
    router = CommandRouter()
    
    # Test commands
    test_commands = [
        "what's in front of me",
        "read the text on the screen",
        "call mom",
        "remember this is john",
        "detect a chair",
    ]
    
    print("\nProcessing and routing commands:\n")
    
    for i, text in enumerate(test_commands, 1):
        print(f"\n{i}. Command: '{text}'")
        print("-" * 80)
        
        # Process with NLU
        command_output = nlu_engine.process_command(text)
        
        # Route to handler
        result = router.route_command(command_output)
        
        print(f"   Intent: {result.intent.value}")
        print(f"   Status: {result.status.value}")
        print(f"   Data: {result.data}")
        if result.error_message:
            print(f"   Error: {result.error_message}")
        if result.execution_time:
            print(f"   Execution time: {result.execution_time:.3f}s")
    
    # Show statistics
    print("\n\n" + "=" * 80)
    print("Routing Statistics:")
    print("=" * 80)
    stats = router.get_statistics()
    print(f"Total commands: {stats['total_commands']}")
    print(f"Success rate: {stats['success_rate']:.1f}%")
    print(f"Average execution time: {stats['average_execution_time']:.3f}s")
    print(f"\nBy intent: {stats['by_intent']}")
    print(f"By status: {stats['by_status']}")
