"""
CallState dataclass for maintaining conversation state throughout the call.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Literal


@dataclass
class CallState:
    """Maintains state throughout the conversation."""

    # Customer Information
    first_name: str = ""
    customer_name: str = ""
    model: str = "Magnite"  # Default from JSON

    # Vehicle Details
    last_four_digits: str = ""
    registration_number: str = ""
    last_service_date: str = ""
    current_km_reading: str = ""

    # Concerns and Requests
    customer_concerns: list[str] = field(default_factory=list)

    # Service Selection
    selected_service_center: str = ""  # "Ram Mandir" or "Navi Mumbai"
    service_type: Literal["pickup", "visit", ""] = ""

    # Appointment Details
    pickup_datetime: Optional[datetime] = None
    visit_datetime: Optional[datetime] = None
    pickup_address: str = ""
    registered_address: str = ""

    # Language Management
    user_language: Literal["en", "hi"] = "hi"  # Default Hindi
    last_user_input: str = ""

    # Hook-back (Interruption) Management
    temp_task_memory: str = ""  # Store task to resume after interruption
    interruption_context: dict = field(default_factory=dict)

    # Conversation Flow Tracking
    current_node: str = "start"
    conversation_history: list[str] = field(default_factory=list)

    # Global Node Management
    current_task_id: str = ""  # Track which task is currently active
    call_ended: bool = False  # Flag to end call gracefully
    end_reason: str = ""  # Why the call ended
    invalid_response_count: int = 0  # Track consecutive invalid/unclear responses
    service_already_completed: bool = False  # Flag if user says service is done

    # Validation Flags
    identity_confirmed: bool = False
    details_verified: bool = False
    last_service_confirmed: bool = False
    km_reading_captured: bool = False

    # Metadata
    call_start_time: Optional[datetime] = None

    def add_concern(self, concern: str):
        """Add a customer concern to the list."""
        if concern and concern not in self.customer_concerns:
            self.customer_concerns.append(concern)

    def set_language(self, language: Literal["en", "hi"]):
        """Update user's preferred language."""
        self.user_language = language

    def mark_node_visited(self, node_name: str):
        """Track visited conversation nodes."""
        if node_name not in self.conversation_history:
            self.conversation_history.append(node_name)

    def store_interruption_context(self, task_name: str, context: dict):
        """Store context when user interrupts the flow."""
        self.temp_task_memory = task_name
        self.interruption_context = context

    def clear_interruption_context(self):
        """Clear interruption context after resuming."""
        self.temp_task_memory = ""
        self.interruption_context = {}
