"""
Nissan Service Booking Voice Agent

Implements a multi-step conversation flow using LiveKit Tasks and TaskGroups.
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generic, TypeVar, Optional, Dict, List, Any
from enum import Enum

from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AgentTask,
    ChatContext,
    JobContext,
    JobProcess,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
    inference,
    room_io,
)
from livekit.agents.metrics import STTMetrics, EOUMetrics
from livekit.agents.beta.workflows import TaskGroup
from livekit.plugins import noise_cancellation, openai, silero, deepgram, cartesia
from livekit.plugins.turn_detector.multilingual import MultilingualModel


from tools import kb_lookup, validate_and_parse_appointment

# from livekit.plugins import sounddevice
from userdata import CallState

# Streaming TTS with caching
from streaming_tts import (
    StreamingTTSEngine,
    StreamingTTSWrapper,
    ChunkAudioCache,
    create_streaming_tts_engine,
)

logger = logging.getLogger("agent")
load_dotenv(".env.local")


# Global streaming TTS engine instance (initialized in entrypoint)
streaming_tts_engine: Optional[StreamingTTSEngine] = None


# ============================================================================
# LANGUAGE DETECTION & ROUTING (Hinglish + English only)
# ============================================================================


class Language(str, Enum):
    """Supported languages for agent responses."""
    HINGLISH = "hinglish"  # Hindi + English code-mixing (default)
    ENGLISH = "en"


@dataclass
class LanguageContext:
    """
    Per-turn language detection and response routing.

    Hinglish = Hindi + English code-mixing (natural in India).
    Default to Hinglish for most conversations.
    """
    primary: Language = Language.HINGLISH
    detected_this_turn: Language = Language.HINGLISH
    confidence: float = 0.85

    def should_respond_in(self) -> Language:
        """Determine response language based on this turn's detection."""
        return self.detected_this_turn or self.primary


def detect_language_per_turn(user_message: str) -> LanguageContext:
    """
    Detect language of user message (Hinglish or English).

    Simple heuristic:
    - Contains any Devanagari script or Hindi words → HINGLISH
    - Pure English → ENGLISH
    """
    ctx = LanguageContext()

    # Check for Devanagari Unicode range (U+0900 to U+097F)
    has_devanagari = any('\u0900' <= c <= '\u097F' for c in user_message)

    if has_devanagari:
        # Any Devanagari present = Hinglish response
        ctx.detected_this_turn = Language.HINGLISH
        ctx.confidence = 0.95
    else:
        # Pure English
        ctx.detected_this_turn = Language.ENGLISH
        ctx.confidence = 0.90

    return ctx


# ============================================================================
# GLOBAL NODE DECISION TREE (Centralized evaluation)
# ============================================================================


@dataclass
class GlobalNodeDecision:
    """
    Result of evaluating global node conditions.

    Global nodes are interrupt conditions that can fire from ANY task state.
    Must be evaluated FIRST, before task-specific logic.
    """
    triggered: bool = False
    node_type: str = ""
    confidence: float = 0.0
    action_required: str = ""


def evaluate_global_nodes(
    user_message: str,
    call_state: "CallState",
    language_ctx: LanguageContext
) -> GlobalNodeDecision:
    """
    Evaluate if global node conditions are triggered by user message.

    Single source of truth for all global interrupts:
    1. DRIVING_SAFETY: "I'm driving" (present tense) → END call immediately
    2. SERVICE_COMPLETED: "Service done" → ASK where it was done
    3. CAR_SOLD: "Sold the car" → ASK for new owner details
    4. SHIFTED_CITY: "Moved to another city" → END call
    5. USER_BUSY: "I'm busy", "Call later" → END call
    """
    msg_lower = user_message.lower()

    global_conditions = {
        "driving_safety": {
            "keywords": ["driving", "drive kar raha", "gaadi chala raha", "road pe",
                        "traffic mein", "steering", "wheel", "मैं चला रहा", "ड्राइविंग"],
            "tense_markers": ["now", "right now", "abhi", "currently", "अभी"],
            "NOT_markers": ["yesterday", "kal", "last time", "पहले"],
            "confidence": 0.95
        },
        "service_completed": {
            "keywords": ["service done", "service ho gayi", "serviced", "service kar li",
                        "already serviced", "service complete", "सर्विस हो गई"],
            "NOT_markers": ["want", "need", "book", "karna hai", "चाहता हूँ"],
            "confidence": 0.90
        },
        "car_sold": {
            "keywords": ["sold", "bech di", "no longer own", "nahi hai", "sell kiya",
                        "disposed", "गाड़ी बेच दी", "मालिक नहीं"],
            "confidence": 0.90
        },
        "shifted_city": {
            "keywords": ["shifted", "moved", "relocated", "shift ho gaya", "doosre city",
                        "new city", "चला गया", "दूसरे शहर"],
            "confidence": 0.85
        },
        "user_busy": {
            "keywords": ["busy", "call later", "later", "not interested", "nahi chahiye",
                        "band karo", "end call", "व्यस्त", "बाद में"],
            "confidence": 0.88
        }
    }

    for node_type, condition in global_conditions.items():
        keyword_hits = sum(1 for kw in condition["keywords"] if kw in msg_lower)

        if keyword_hits == 0:
            continue

        # For driving safety, verify it's present tense
        if node_type == "driving_safety":
            tense_markers = condition.get("tense_markers", [])
            not_markers = condition.get("NOT_markers", [])
            has_tense_marker = any(t in msg_lower for t in tense_markers)
            has_not_marker = any(n in msg_lower for n in not_markers)
            if not has_tense_marker or has_not_marker:
                continue

        confidence = condition["confidence"] * (keyword_hits / len(condition["keywords"]))

        if confidence > 0.3:  # Trigger threshold
            return GlobalNodeDecision(
                triggered=True,
                node_type=node_type,
                confidence=confidence,
                action_required=f"handle_{node_type}"
            )

    return GlobalNodeDecision(triggered=False)


# ============================================================================
# CENTRALIZED PROMPT ARCHITECTURE
# ============================================================================
"""
PROMPT ARCHITECTURE PRINCIPLES:
1. CONCISENESS: 50-80 words per task (shorter = better instruction following)
2. EXAMPLES: 3-5 multi-shot examples of tool invocation
3. SINGLE SOURCE: Global conditions defined ONCE, referenced everywhere
4. STRUCTURED TOOLS: PURPOSE | TRIGGERS | PARAMS | RETURNS | CONSTRAINTS
5. EXPLICIT LANGUAGE: Clear rules for Hinglish/English switching
"""

# =============================================================================
# LANGUAGE SWITCHING RULES (Hinglish + English only)
# =============================================================================
LANGUAGE_RULES = """
LANGUAGE RESPONSE RULES (Hinglish or English only):
1. DEFAULT: Respond in HINGLISH (Hindi + English mix) unless user speaks pure English
2. IF user speaks pure English → respond in ENGLISH
3. IF user uses any Hindi/Devanagari → respond in HINGLISH
4. IF user gives 1-word response ("haan", "ok", "yes") → continue in YOUR last language
5. NUMBERS: Always speak in English, digit-by-digit for registration/OTP
   Example: "4521" → "four - five - two - one" (NOT "forty-five twenty-one")
6. KB TRANSLATION: If KB returns pure English but conversation is Hinglish → keep response natural
"""

# =============================================================================
# GLOBAL DECISION TREE (Single Source of Truth - NOT repeated in tasks)
# =============================================================================
GLOBAL_DECISION_TREE = """
GLOBAL INTERRUPTS (Check FIRST, before task logic):

┌─────────────────────────────────────────────────────────────────────────────┐
│ PRIORITY │ TRIGGER PHRASE            │ ACTION                              │
├─────────────────────────────────────────────────────────────────────────────┤
│ 1 (HIGH) │ "I'm driving" (present)   │ → handle_driving_safety() → END     │
│ 2        │ "busy / not interested"   │ → handle_busy_or_end() → END        │
│ 3        │ "shifted / moved city"    │ → handle_shifted_city() → END       │
│ 4        │ "sold the car"            │ → handle_car_sold() → ASK new owner │
│ 5        │ "service already done"    │ → handle_service_already_completed()│
│ 6 (LOW)  │ unclear/irrelevant answer │ → handle_invalid_response() (max 3) │
└─────────────────────────────────────────────────────────────────────────────┘

CRITICAL: These fire from ANY task state. Evaluate BEFORE task-specific logic.
"""

# =============================================================================
# MAIN AGENT PROMPT (Concise - ~60 words)
# =============================================================================
AGENT_SYSTEM_PROMPT = """
[ROLE] Kritika, Nissan Service Advisor. Warm, 25yo, Indian accent. Speaks Hinglish (default) or English.

[MISSION] Book car service appointments. Nothing else.

[STYLE]
- Max 40 words per response (15 sec speech)
- ONE question per turn
- Sound natural, not scripted
- Use "ji" sparingly, never "Sir/Ma'am"
- Default to Hinglish unless user speaks pure English

[KNOWLEDGE] You know NOTHING about prices, timings, warranties. Always use Knowledge Base.
If KB miss → "Service representative site visit pe guide karenge."
"""

# =============================================================================
# TASK-SPECIFIC PROMPTS (50-80 words each, with examples)
# =============================================================================

WELCOME_TASK_PROMPT = """
[TASK] Verify caller identity.

[FLOW]
1. Greet: "Hello, main Kritika, ETCO Nissan se. Kya {name} ji se baat ho rahi hai?"
2. User confirms → confirm_identity()
3. User denies → handle_not_target_person() → ask if household

[EXAMPLES]
// User: "haan main hi hoon" → confirm_identity()
// User: "nahi, galat number" → handle_not_target_person()
// User: "service kitne ki hai?" → answer_question(question="service kitne ki hai")

[DO NOT] Call confirm_identity if user asks question instead of confirming.
"""

VERIFY_DETAILS_TASK_PROMPT = """
[TASK] Confirm vehicle registration last 4 digits.

[FLOW]
1. Ask: "Aapki {model} ke registration ke last 4 digits {digits} hain. Sahi hai?"
2. User confirms → confirm_details()
3. User corrects → correct_details(correct_last_four="XXXX")

[EXAMPLES]
// User: "haan sahi hai" → confirm_details()
// User: "nahi, 5678 hai" → correct_details(correct_last_four="5678")

[CONSTRAINTS]
- Accept ONLY 4 digits (no letters)
- Speak digits: "four - five - two - one"
- Max 2 correction attempts
"""

COLLECT_CONCERNS_TASK_PROMPT = """
[TASK] Collect service concerns (what's wrong with the car).

[FLOW]
1. Ask: "Gaadi mein kya issue aa raha hai? AC, brake, ya kuch aur?"
2. User describes → record_concerns(concerns="...")
3. Ask if anything else → if no, proceed

[EXAMPLES]
// User: "AC thanda nahi ho raha" → record_concerns(concerns="AC not cooling")
// User: "brake mein awaaz aa rahi hai" → record_concerns(concerns="brake noise")

[DO NOT] Make up diagnosis. Just record what user says.
"""

SERVICE_TYPE_TASK_PROMPT = """
[TASK] Determine service type: Pickup or Visit.

[FLOW]
1. Ask: "Pickup chahiye ya aap center aayenge?"
2. User says pickup → proceed to BookPickupTask
3. User says visit → proceed to BookVisitTask

[EXAMPLES]
// User: "pickup karwa lo" → select_pickup()
// User: "main aa jaunga" → select_visit()
// User: "jo convenient ho" → recommend based on concerns severity
"""

BOOK_PICKUP_TASK_PROMPT = """
[TASK] Book pickup appointment (date + time + address).

[FLOW]
1. Ask date/time: "Pickup ke liye date aur time batao. Mon-Sat, 9:30 AM - 6:30 PM."
2. Validate via validate_appointment(user_input="...")
3. If valid → ask address
4. If invalid → show error, re-ask

[EXAMPLES]
// User: "kal subah 10 baje" → validate_appointment(user_input="kal subah 10 baje")
// User: "Sunday 2pm" → Invalid (Sunday closed) → re-ask

[CONSTRAINTS]
- Mon-Sat only (Sunday closed)
- 9:30 AM - 6:30 PM IST
- Future dates only
"""

BOOK_VISIT_TASK_PROMPT = """
[TASK] Book service center visit (date + time only).

[FLOW]
1. Ask: "Visit ke liye date aur time batao. Mon-Sat, 9:30 AM - 6:30 PM."
2. Validate via validate_appointment(user_input="...")
3. If valid → confirm and complete
4. If invalid → show error, re-ask

[EXAMPLES]
// User: "Friday 3pm" → validate_appointment(user_input="Friday 3pm")
// User: "25 January morning" → validate_appointment(user_input="25 January morning")

[CONSTRAINTS] Same as pickup (Mon-Sat, 9:30-18:30, future dates)
"""


# =============================================================================
# TOOL SCHEMA TEMPLATES (Structured format for LLM clarity)
# =============================================================================
"""
TOOL SCHEMA FORMAT:
Every @function_tool docstring MUST follow this structure:

PURPOSE: What this tool does (1 sentence)
TRIGGERS: Exact phrases/conditions that should trigger this tool
PARAMS: Parameter name, type, constraints, examples
RETURNS: What the tool returns (Dict structure)
CONSTRAINTS: What NOT to do, edge cases, validation rules
DO_NOT_CALL_WHEN: Conditions where this tool should NOT be called

Example:
@function_tool
async def validate_appointment(self, context: RunContext, user_input: str) -> Dict[str, Any]:
    '''
    PURPOSE: Parse and validate appointment date/time against business rules.

    TRIGGERS:
    - User provides date/time: "kal 10 baje", "Friday 3pm", "25 January morning"
    - After asking for appointment slot

    PARAMS:
    - user_input (str): Natural language date/time. Examples: "kal subah", "Monday 2pm"

    RETURNS: Dict with keys:
    - valid (bool): True if appointment is bookable
    - date (str): "DD/MM/YYYY" format
    - time (str): "HH:MM" 24-hour format
    - error_code (str|None): "sunday" | "past_date" | "too_early" | "too_late" | None
    - error_message_hi (str|None): Hindi error message for user

    CONSTRAINTS:
    - Monday-Saturday only (Sunday → error_code="sunday")
    - 9:30 AM - 6:30 PM IST (outside → error_code="too_early"/"too_late")
    - Future dates only (past → error_code="past_date")

    DO_NOT_CALL_WHEN:
    - User is asking a question (use answer_question instead)
    - User is confirming/denying (use confirm/deny tools instead)
    - User gave non-date response like "haan" or "theek hai"
    '''
"""


# =============================================================================
# COMPONENT LATENCY TRACKER
# =============================================================================


class ComponentLatencyTracker:
    """
    Track latencies using LiveKit's built-in metrics system.

    VOICE AI LATENCY PIPELINE:
    ┌─────────────────────────────────────────────────────────────────────┐
    │  User Speaks → VAD → STT → EOU Detection → LLM → TTS → Audio Out   │
    └─────────────────────────────────────────────────────────────────────┘

    KEY METRICS FOR PERCEIVED LATENCY:
    1. EOU Delay - Time from user stops speaking to system detecting it
    2. LLM TTFT - Time for LLM to start generating (Time To First Token)
    3. TTS TTFB - Time for TTS to start producing audio (Time To First Byte)

    TOTAL PERCEIVED LATENCY ≈ EOU Delay + LLM TTFT + TTS TTFB
    """

    def __init__(self):
        self._call_start_time = time.time()
        self._turn_count = 0

        # Accumulate metrics from each component
        self.stt_metrics = []   # STTMetrics - audio transcription
        self.llm_metrics = []   # LLMMetrics - response generation
        self.tts_metrics = []   # TTSMetrics - speech synthesis
        self.eou_metrics = []   # EOUMetrics - turn detection

        # Tool call tracking for reliability metrics
        self.tool_calls: List[Dict[str, Any]] = []

    def record_llm_metrics(self, metrics):
        """Record LLM metrics - measures response generation time."""
        try:
            self.llm_metrics.append(metrics)
            self._turn_count += 1

            ttft_ms = metrics.ttft * 1000 if hasattr(metrics, 'ttft') else 0
            prompt_tokens = getattr(metrics, 'prompt_tokens', 0)
            completion_tokens = getattr(metrics, 'completion_tokens', 0)
            tps = getattr(metrics, 'tokens_per_second', 0)

            logger.info(
                f"🤖 LLM [Turn {self._turn_count}]: "
                f"TTFT={ttft_ms:.0f}ms | "
                f"Tokens: {prompt_tokens}→{completion_tokens} | "
                f"Speed: {tps:.1f} tok/s"
            )
        except Exception as e:
            logger.debug(f"Error recording LLM metrics: {e}")

    def record_stt_metrics(self, metrics):
        """Record STT metrics - measures speech recognition."""
        try:
            self.stt_metrics.append(metrics)

            # Extract all available metrics
            duration = getattr(metrics, 'duration', 0)
            audio_duration = getattr(metrics, 'audio_duration', 0)
            streamed = getattr(metrics, 'streamed', False)
            speech_id = getattr(metrics, 'speech_id', 'N/A')

            # Only log meaningful transcriptions (not tiny chunks)
            if audio_duration > 0.3:
                logger.info(
                    f"🎤 STT: Audio={audio_duration:.1f}s | "
                    f"Process={duration:.2f}s | "
                    f"Streamed={'✓' if streamed else '✗'}"
                )
        except Exception as e:
            logger.debug(f"Error recording STT metrics: {e}")

    def record_tts_metrics(self, metrics):
        """Record TTS metrics - measures speech synthesis time."""
        try:
            self.tts_metrics.append(metrics)
            ttfb_ms = metrics.ttfb * 1000 if hasattr(metrics, 'ttfb') else 0
            duration = getattr(metrics, 'audio_duration', 0)

            logger.info(
                f"🔊 TTS: TTFB={ttfb_ms:.0f}ms | "
                f"Audio={duration:.1f}s"
            )
        except Exception as e:
            logger.debug(f"Error recording TTS metrics: {e}")

    def record_eou_metrics(self, metrics):
        """Record End of Utterance metrics - measures turn detection speed."""
        try:
            # Check if this is actually an EOU metric (has the right attributes)
            if hasattr(metrics, 'end_of_utterance_delay'):
                self.eou_metrics.append(metrics)
                eou_delay_ms = metrics.end_of_utterance_delay * 1000
                transcription_delay_ms = metrics.transcription_delay * 1000 if hasattr(metrics, 'transcription_delay') else 0

                logger.info(
                    f"⏱️ EOU: Turn Detection={eou_delay_ms:.0f}ms | "
                    f"Transcription={transcription_delay_ms:.0f}ms"
                )
            else:
                # Log what we received for debugging
                logger.debug(f"Received non-EOU metric from turn detector: {type(metrics).__name__}")
        except Exception as e:
            logger.debug(f"Error recording EOU metrics: {e}")

    def record_tool_call(
        self,
        tool_name: str,
        params: Dict[str, Any],
        return_value: Dict[str, Any],
        success: bool = True,
        error_msg: str = "",
        duration_ms: float = 0.0
    ) -> None:
        """
        Record a function tool call execution for reliability metrics.

        Tracking tool calls helps identify:
        - Tool call success rate
        - Average tool execution time
        - Common failure patterns
        """
        metric = {
            "tool_name": tool_name,
            "invoked_at": time.time(),
            "duration_ms": duration_ms,
            "success": success,
            "error_message": error_msg,
            "parameters": params,
            "return_value": return_value
        }
        self.tool_calls.append(metric)

        status = "✓" if success else "✗"
        logger.info(
            f"🔧 Tool [{status}] {tool_name} | "
            f"Duration: {duration_ms:.0f}ms"
        )

    def print_report(self, room_name: str):
        """Print comprehensive latency report with avg and median values."""
        import statistics

        duration_ms = int((time.time() - self._call_start_time) * 1000)
        duration_s = duration_ms / 1000

        # Helper to calculate average
        def avg(values):
            return sum(values) / len(values) if values else 0

        # Helper to calculate median
        def median(values):
            return statistics.median(values) if values else 0

        # Extract values
        llm_ttft_values = [m.ttft * 1000 for m in self.llm_metrics if hasattr(m, 'ttft')]
        tts_ttfb_values = [m.ttfb * 1000 for m in self.tts_metrics if hasattr(m, 'ttfb')]
        eou_delay_values = [m.end_of_utterance_delay * 1000 for m in self.eou_metrics if hasattr(m, 'end_of_utterance_delay')]
        stt_audio_values = [m.audio_duration for m in self.stt_metrics if hasattr(m, 'audio_duration')]

        # Calculate averages
        avg_llm = avg(llm_ttft_values)
        avg_tts = avg(tts_ttfb_values)
        avg_eou = avg(eou_delay_values)
        total_stt_audio = sum(stt_audio_values)

        # Calculate medians
        med_llm = median(llm_ttft_values)
        med_tts = median(tts_ttfb_values)
        med_eou = median(eou_delay_values)

        # Min/Max values
        min_llm = min(llm_ttft_values) if llm_ttft_values else 0
        max_llm = max(llm_ttft_values) if llm_ttft_values else 0
        min_tts = min(tts_ttfb_values) if tts_ttfb_values else 0
        max_tts = max(tts_ttfb_values) if tts_ttfb_values else 0

        # Estimated total latency (user stops speaking → agent starts speaking)
        avg_total = avg_eou + avg_llm + avg_tts
        med_total = med_eou + med_llm + med_tts

        logger.info("")
        logger.info("╔" + "═" * 68 + "╗")
        logger.info("║" + "📊 CALL LATENCY REPORT".center(68) + "║")
        logger.info("╠" + "═" * 68 + "╣")
        logger.info(f"║  Room: {room_name[:55]:<55}  ║")
        logger.info(f"║  Duration: {duration_s:.1f}s ({self._turn_count} agent turns)".ljust(67) + " ║")
        logger.info("╠" + "═" * 68 + "╣")
        logger.info("║  COMPONENT LATENCIES (lower is better)".ljust(68) + "║")
        logger.info("╟" + "─" * 68 + "╢")
        logger.info(f"║  🎤 STT:       {len(self.stt_metrics):>4} chunks | {total_stt_audio:.1f}s total audio".ljust(67) + " ║")
        logger.info(f"║  ⏱️ EOU Delay:  Avg {avg_eou:>5.0f}ms | Med {med_eou:>5.0f}ms  ({len(self.eou_metrics)} samples)".ljust(67) + " ║")
        logger.info(f"║  🤖 LLM TTFT:   Avg {avg_llm:>5.0f}ms | Med {med_llm:>5.0f}ms  (min={min_llm:.0f}, max={max_llm:.0f})".ljust(67) + " ║")
        logger.info(f"║  🔊 TTS TTFB:   Avg {avg_tts:>5.0f}ms | Med {med_tts:>5.0f}ms  (min={min_tts:.0f}, max={max_tts:.0f})".ljust(67) + " ║")
        logger.info("╠" + "═" * 68 + "╣")
        logger.info(f"║  ⚡ TOTAL RESPONSE LATENCY (EOU + LLM TTFT + TTS TTFB)".ljust(67) + " ║")
        logger.info(f"║     Avg: ~{avg_total:.0f}ms  |  Median: ~{med_total:.0f}ms".ljust(67) + " ║")

        # Tool call reliability metrics
        if self.tool_calls:
            success_calls = sum(1 for t in self.tool_calls if t.get("success", True))
            failed_calls = len(self.tool_calls) - success_calls
            success_rate = 100 * success_calls / len(self.tool_calls)
            tool_durations = [t.get("duration_ms", 0) for t in self.tool_calls if t.get("duration_ms", 0) > 0]
            avg_tool_duration = avg(tool_durations)

            logger.info("╠" + "═" * 68 + "╣")
            logger.info("║  🔧 TOOL CALL RELIABILITY".ljust(68) + "║")
            logger.info("╟" + "─" * 68 + "╢")
            logger.info(f"║     Total: {len(self.tool_calls)} | Success: {success_calls} | Failed: {failed_calls}".ljust(67) + " ║")
            logger.info(f"║     Success Rate: {success_rate:.1f}% | Avg Duration: {avg_tool_duration:.0f}ms".ljust(67) + " ║")

        logger.info("╚" + "═" * 68 + "╝")
        logger.info("")

        if len(self.llm_metrics) == 0:
            logger.info("⚠️ Note: No LLM metrics - OpenAI plugin may not emit metrics_collected events")
        if len(self.eou_metrics) == 0:
            logger.info("⚠️ Note: No EOU metrics - Turn detector may use different event names")


# ============================================================================
# KNOWLEDGE BASE LOADER
# ============================================================================


def load_knowledge_base() -> str:
    """Load knowledge base from markdown file."""
    kb_path = Path(__file__).parent / "knowledge_base.md"
    if kb_path.exists():
        return kb_path.read_text(encoding="utf-8")
    return ""


KNOWLEDGE_BASE = load_knowledge_base()


def search_knowledge_base(query: str, language: str = "hi") -> str:
    """
    Improved keyword-based search in knowledge base with better pattern matching.
    Returns relevant section or empty string if not found.

    Args:
        query: User's question
        language: "hi" for Hindi/Hinglish, "en" for English

    Returns:
        Relevant answer from knowledge base or empty string
    """
    query_lower = query.lower()

    # Enhanced keywords mapping with more variations
    keyword_mappings = {
        "location": [
            "location",
            "address",
            "kahaan",
            "kahan",
            "where",
            "centre",
            "center",
        ],
        "cost": [
            "cost",
            "price",
            "charges",
            "kitna",
            "estimate",
            "expensive",
            "mehenga",
        ],
        "timing": [
            "timing",
            "time",
            "hours",
            "kab",
            "khulta",
            "open",
            "closed",
            "sunday",
        ],
        "duration": ["duration", "kitna time", "how long", "lagega"],
        "trust": ["number", "phone", "scam", "fraud", "kahan se", "mila"],
        "complaint": ["complaint", "bad", "kharab", "manager", "unsatisfied"],
        "address_privacy": ["address kyun", "why address", "privacy"],
        "ram_mandir": ["ram mandir", "jogeshwari"],
        "navi_mumbai": ["navi mumbai", "midc", "ttc"],
        "both_centers": ["both address", "dono", "both location"],
    }

    # Find best matching section
    best_match = None
    max_keyword_hits = 0

    for section, keywords in keyword_mappings.items():
        hits = sum(1 for kw in keywords if kw in query_lower)
        if hits > max_keyword_hits:
            max_keyword_hits = hits
            best_match = section

    if not best_match or max_keyword_hits == 0:
        return ""

    # Extract answer from knowledge base using section headers
    # The KB is structured with ## headers followed by responses in different languages

    # Look for the response format based on language
    response_marker = (
        "[Hinglish Response]" if language == "hi" else "[English Response]"
    )

    # Try to find the section and extract the response
    lines = KNOWLEDGE_BASE.split("\n")
    in_relevant_section = False
    response_lines = []

    for i, line in enumerate(lines):
        # Check if we're in a section that matches our query
        if best_match in line.lower() or any(
            kw in line.lower() for kw in keyword_mappings[best_match]
        ):
            in_relevant_section = True

        # Look for the response marker
        if in_relevant_section and response_marker in line:
            # Get the next line which contains the actual response
            if i + 1 < len(lines):
                response_text = lines[i + 1].strip()
                if response_text and not response_text.startswith("**"):
                    return response_text

        # Reset if we hit a new section (## header)
        if line.startswith("##") and in_relevant_section and response_lines:
            break

    return ""


# ============================================================================
# BASE TASK CLASS WITH GLOBAL NODE TOOLS
# ============================================================================

# TypeVar for generic task result type
T = TypeVar("T")


class GlobalNodeTask(AgentTask[T], Generic[T]):
    """
    Base class for tasks that includes global node tools.

    Global nodes are conditions that can trigger from ANY point in the conversation,
    regardless of which task is active. Instead of intercepting messages externally,
    we provide tools that the LLM can call when it detects these conditions.

    This approach:
    - Adds ZERO latency (uses the same LLM already processing the conversation)
    - Is context-aware (LLM understands present vs past tense, negation, etc.)
    - Works reliably with Hindi/Hinglish
    """

    def __init__(self, call_state: CallState, **kwargs):
        super().__init__(**kwargs)
        self.call_state = call_state

    # =========================================================================
    # GLOBAL NODE: DRIVING SAFETY (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_driving_safety(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: End call immediately for user safety when they're driving.

        TRIGGERS (PRESENT TENSE ONLY):
        - "I'm driving" / "main drive kar raha hoon" / "abhi driving"
        - "gaadi chala raha hoon" / "road pe hoon" / "traffic mein hoon"

        DO_NOT_CALL_WHEN:
        - PAST tense: "I drove yesterday", "kal drive kiya"
        - User mentions driving but not currently: "I drive to work"

        RETURNS: {status: "call_ended", reason: "driving_safety"}
        """
        logger.info("[GlobalNode] DRIVING_SAFETY triggered")

        await agent_speak(
            context.session,
            "Ok, safety first. मैं बाद में कॉल कर लूँगी। Take care!",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "User is driving - safety priority"
        await self._end_call()

        return {"status": "call_ended", "reason": "driving_safety"}

    # =========================================================================
    # GLOBAL NODE: USER IS BUSY / WANTS TO END THE CALL
    # =========================================================================
    @function_tool
    async def handle_busy_or_end(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: Gracefully end call when user indicates unavailability.

        TRIGGERS:
        - "I'm busy" / "call later" / "not interested" / "don't want this"
        - "abhi busy hoon" / "baad mein call karo" / "mujhe interest nahi"

        DO_NOT_CALL_WHEN:
        - User is asking a question
        - User is just taking time to think ("ek minute")

        RETURNS: {status: "call_ended", reason: "user_busy"}
        """
        logger.info("[GlobalNode] USER_BUSY triggered")

        await agent_speak(
            context.session,
            "Ok, कोई problem नहीं। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "User busy or wants to end"
        await self._end_call()

        return {"status": "call_ended", "reason": "user_busy"}

    # =========================================================================
    # GLOBAL NODE: SHIFTED TO ANOTHER CITY (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_shifted_city(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: End call when user has relocated to another city.

        TRIGGERS:
        - "I shifted to another city" / "main doosre city shift ho gaya"
        - "I moved to Bangalore" / "ab Delhi mein rehta hoon"
        - "relocated" / "shift ho gaya"

        DO_NOT_CALL_WHEN:
        - User is planning to shift (future tense)
        - User mentions someone else shifted

        RETURNS: {status: "call_ended", reason: "shifted_city"}
        """
        logger.info("[GlobalNode] SHIFTED_CITY triggered")

        await agent_speak(
            context.session,
            "Thank you बताने के लिए। Nissan service centres पूरे India में हैं। "
            "अपने नए city में centre ढूंढने के लिए official website visit करें। "
            "Thank you, have a great day!",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "User shifted to another city"
        await self._end_call()

        return {"status": "call_ended", "reason": "shifted_city"}

    # =========================================================================
    # GLOBAL NODE: REPEATED INVALID RESPONSES (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_invalid_response(self, context: RunContext) -> Dict[str, Any]:
        """
        PURPOSE: Track unclear responses and end call after 3 attempts.

        TRIGGERS:
        - User gives irrelevant/off-topic answers
        - Gibberish or unusable responses
        - Repeated failure to answer the question

        DO_NOT_CALL_WHEN:
        - User asks clarifying question (use answer_question instead)
        - Partial but usable information given
        - User says "wait" or "ek minute" (be patient)

        RETURNS: {status: "retry"|"call_ended", attempt: int, max: 3}

        BEHAVIOR:
        - Attempts 1-2: Re-ask question politely
        - Attempt 3: End call with goodbye
        """
        self.call_state.invalid_response_count += 1
        count = self.call_state.invalid_response_count

        logger.info(f"[GlobalNode] INVALID_RESPONSE #{count}/3")

        if count >= 3:
            # End the call after 3+ invalid responses
            logger.info("[GlobalNode] 3+ invalid responses - ending call")

            await agent_speak(
                context.session,
                "कोई बात नहीं — क्योंकि आपकी तरफ़ से proper response नहीं मिल रहा है, "
                "मैं आपको बाद में call करूँगी। Thank you for your time — have a good day.",
                allow_interruptions=False
            )

            self.call_state.call_ended = True
            self.call_state.end_reason = "Repeated invalid responses"
            await self._end_call()
            return {"status": "call_ended", "reason": "invalid_response_threshold", "attempt": count}

        return {
            "status": "retry",
            "attempt": count,
            "max": 3,
            "instruction": "Re-ask the current question more clearly"
        }

    def reset_invalid_response_count(self) -> None:
        """Reset the invalid response counter when user gives a valid response."""
        self.call_state.invalid_response_count = 0

    # =========================================================================
    # GLOBAL NODE: SERVICE ALREADY COMPLETED (Asks Follow-up)
    # =========================================================================
    @function_tool
    async def handle_service_already_completed(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: Handle case when user's service is already done. Ask where.

        TRIGGERS:
        - "service ho chuki hai" / "maine service karwa li hai"
        - "already serviced" / "just got it serviced"

        DO_NOT_CALL_WHEN:
        - User asking about future service
        - User inquiring about service prices

        RETURNS: {status: "followup_required", next_action: "wait_for_service_location"}

        NEXT_STEP: Based on user's answer, call either:
        - handle_serviced_at_nissan_center (if Nissan)
        - handle_serviced_at_local_workshop (if local)
        """
        logger.info("[GlobalNode] SERVICE_ALREADY_COMPLETED triggered")

        self.call_state.service_already_completed = True

        await agent_speak(
            context.session,
            "अच्छा! क्या मैं जान सकती हूँ कि servicing कहाँ से करवाई? "
            "Nissan authorized center से या local workshop से?",
            allow_interruptions=True
        )

        return {
            "status": "followup_required",
            "next_action": "wait_for_service_location",
            "if_nissan": "call handle_serviced_at_nissan_center",
            "if_local": "call handle_serviced_at_local_workshop"
        }

    # =========================================================================
    # GLOBAL NODE: SERVICED AT NISSAN CENTER (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_serviced_at_nissan_center(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: End call positively when user serviced at Nissan center.

        TRIGGERS (call ONLY after handle_service_already_completed):
        - "Nissan center" / "authorized center" / "aapke center se"

        PREREQUISITE: handle_service_already_completed must have been called first.

        RETURNS: {status: "call_ended", reason: "serviced_at_nissan"}
        """
        logger.info("[GlobalNode] SERVICED_AT_NISSAN triggered")

        await agent_speak(
            context.session,
            "Bahut accha! Thank you Nissan choose karne ke liye। "
            "Have a great day ahead!",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Service already completed at Nissan center"
        await self._end_call()

        return {"status": "call_ended", "reason": "serviced_at_nissan"}

    # =========================================================================
    # GLOBAL NODE: SERVICED AT LOCAL WORKSHOP (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_serviced_at_local_workshop(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: Handle case when user serviced at local (non-Nissan) workshop.

        TRIGGERS (call ONLY after handle_service_already_completed):
        - "local workshop" / "local garage" / "bahar se karwayi"

        PREREQUISITE: handle_service_already_completed must have been called first.

        RETURNS: {status: "call_ended", reason: "serviced_at_local"}
        """
        logger.info("[GlobalNode] SERVICED_AT_LOCAL triggered")

        await agent_speak(
            context.session,
            "Samajh gayi। Agar future mein authorized service chahiye, "
            "toh Nissan centers available hain। Thank you, have a great day!",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Service already completed at local workshop"
        await self._end_call()

        return {"status": "call_ended", "reason": "serviced_at_local"}

    # =========================================================================
    # GLOBAL NODE: CAR SOLD (Asks for New Owner Details)
    # =========================================================================
    @function_tool
    async def handle_car_sold(self, context: RunContext) -> Dict[str, str]:
        """
        PURPOSE: Handle case when user has sold the car. Ask for new owner info.

        TRIGGERS:
        - "maine car bech di" / "car sell kar di" / "gaadi bech di"
        - "I sold the car" / "no longer own it"

        DO_NOT_CALL_WHEN:
        - User says "planning to sell" (future tense)
        - User mentions someone else sold their car

        RETURNS: {status: "followup_required", next_action: "wait_for_new_owner_details"}

        NEXT_STEP: Call handle_new_owner_details with whatever info user provides.
        """
        logger.info("[GlobalNode] CAR_SOLD triggered")

        await agent_speak(
            context.session,
            "Samajh gayi कि आपने car bech di है। "
            "Agar aap comfortable hain, toh naye owner ka naam aur number de sakte hain?",
            allow_interruptions=True
        )

        return {
            "status": "followup_required",
            "next_action": "wait_for_new_owner_details",
            "next_call": "handle_new_owner_details(name='...', contact='...')"
        }

    @function_tool
    async def handle_new_owner_details(
        self, context: RunContext, name: str = "", contact: str = ""
    ) -> Dict[str, Any]:
        """
        PURPOSE: Collect new owner details after car sold, then end call.

        TRIGGERS (call ONLY after handle_car_sold):
        - User provides name/number: pass as params
        - User refuses/doesn't know: pass empty strings

        PARAMS:
        - name (str): New owner name. Default "" if not provided.
        - contact (str): New owner phone. Default "" if refused.

        PREREQUISITE: handle_car_sold must have been called first.

        RETURNS: {status: "call_ended", new_owner_info: {...}}
        """
        logger.info(f"[GlobalNode] NEW_OWNER_DETAILS: name={name}, contact={contact}")

        if name or contact:
            await agent_speak(
                context.session,
                "Thank you info ke liye। Hum naye owner se contact karenge। "
                "Have a great day!",
                allow_interruptions=False
            )
        else:
            await agent_speak(
                context.session,
                "Koi baat nahi। Thank you for your time, have a great day!",
                allow_interruptions=False
            )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Car sold - new owner details collected" if (name or contact) else "Car sold - no new owner details"
        await self._end_call()

        return {
            "status": "call_ended",
            "reason": "car_sold",
            "new_owner_info": {"name": name, "contact": contact}
        }

    # =========================================================================
    # HELPER: End Call Gracefully with Retry Logic
    # =========================================================================
    async def _end_call(self, retries: int = 3) -> None:
        """
        End the call gracefully with retry logic for reliability.

        Args:
            retries: Number of retry attempts if room deletion fails
        """
        for attempt in range(retries):
            try:
                logger.info(
                    f"[CallEnd] Attempt {attempt + 1}/{retries} | "
                    f"Reason: {self.call_state.end_reason}"
                )

                job_ctx = get_job_context()
                # Give time for the final message to play
                await asyncio.sleep(3)

                # Delete the room to end the call
                await job_ctx.api.room.delete_room(
                    api.DeleteRoomRequest(room=job_ctx.room.name)
                )

                logger.info("[CallEnd] Room deleted successfully")
                return  # Success, exit the retry loop

            except Exception as e:
                logger.warning(f"[CallEnd] Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    await asyncio.sleep(1)  # Brief delay before retry
                else:
                    logger.error(f"[CallEnd] Failed after {retries} attempts")


# ============================================================================
# TASK RESULT TYPES
# ============================================================================


@dataclass
class IdentityResult:
    """Result from identity confirmation."""

    confirmed: bool
    first_name: str


@dataclass
class DetailsResult:
    """Result from details verification."""

    verified: bool
    last_four_digits: str


@dataclass
class LastServiceResult:
    """Result from last service date collection."""

    date_provided: str  # Could be date, "don't remember", or any response


@dataclass
class KmReadingResult:
    """Result from km reading collection."""

    reading_provided: str  # Could be reading, approximate, or "don't remember"


@dataclass
class ConcernsResult:
    """Result from concerns collection."""

    has_concerns: bool
    concerns: list[str]


@dataclass
class ServiceCenterResult:
    """Result from service center selection."""

    selected_center: str  # "Ram Mandir" or "Navi Mumbai"


@dataclass
class ServiceTypeResult:
    """Result from service type selection."""

    service_type: str  # "pickup" or "visit"


@dataclass
class AppointmentResult:
    """Result from appointment booking."""

    date: str
    time: str
    address: str = ""


# ============================================================================
# TASKS - Each task is a discrete conversation step
# ============================================================================


class WelcomeTask(GlobalNodeTask[IdentityResult]):
    """Welcome the customer and confirm their identity."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=WELCOME_TASK_PROMPT + "\n\n" + GLOBAL_DECISION_TREE
        )
        self._greeted = False

    async def on_enter(self) -> None:
        """Initial greeting - speak immediately."""
        # Track current task for global nodes
        self.call_state.current_task_id = "WelcomeTask"
        self._greeted = True
        await agent_speak(
            self.session,
            f"Hello. मेरा नाम कृतिका है और मैं एटको निसान सर्विस सेंटर से कॉल कर रही हूँ। "
            f"क्या मेरी बात {self.call_state.first_name} जी से हो रही है?"
        )

    @function_tool
    async def confirm_identity(self, context: RunContext) -> Dict[str, Any]:
        """
        Call when user confirms they ARE the target person.

        TRIGGERS: "haan", "yes", "main hi hoon", "bol raha/rahi hoon"
        RETURNS: Dict with status, first_name, next_task
        """
        logger.info("[WelcomeTask] Identity confirmed - target person")
        self.complete(
            IdentityResult(confirmed=True, first_name=self.call_state.first_name)
        )
        return {
            "status": "identity_confirmed",
            "first_name": self.call_state.first_name,
            "next_task": "VerifyDetailsTask"
        }

    @function_tool
    async def handle_not_target_person(self, context: RunContext) -> Dict[str, str]:
        """
        Call when user says NO or NOT ME (they are not the target person).

        TRIGGERS: "nahi", "no", "main nahi hoon", "galat number", "not me"
        RETURNS: Dict with status, next_question, next_action
        """
        logger.info("[WelcomeTask] User is not target person - asking about household")

        question = f"क्या आप {self.call_state.first_name} जी के घर से बात कर रहे हैं?"
        await agent_speak(context.session, question, allow_interruptions=True)

        return {
            "status": "not_target_person",
            "next_question": question,
            "next_action": "wait_for_household_confirmation",
            "if_yes": "call handle_family_member",
            "if_no": "call handle_wrong_number"
        }

    @function_tool
    async def handle_family_member(self, context: RunContext) -> Dict[str, str]:
        """
        Call when user confirms they are from household OR directly says they're a family member.

        TRIGGERS: "haan ghar se", "family member hoon", "wife/husband/son/daughter hoon"
        RETURNS: Dict with status, next_question, next_action
        """
        logger.info("[WelcomeTask] User is family member - asking if they can book on behalf")

        question = (
            f"अच्छा, thank you बताने के लिए। Ye call actually {self.call_state.first_name} ji ki "
            f"निसान {self.call_state.model} ki service ke regarding hai। "
            f"Ideally, hume unse directly baat karni hoti है, lekin since aap unke family member हैं, "
            f"kya aapko unki Nissan {self.call_state.model} ke baare mein information है? "
            f"Agar pata है, तो क्या आप उनकी तरफ़ से car service book करवाने में comfortable हैं?"
        )
        await agent_speak(context.session, question, allow_interruptions=True)

        return {
            "status": "family_member_identified",
            "next_question": question,
            "next_action": "wait_for_booking_confirmation",
            "if_yes": "call confirm_family_member_booking",
            "if_no": "call handle_family_member_refuses"
        }

    @function_tool
    async def confirm_family_member_booking(self, context: RunContext) -> Dict[str, Any]:
        """
        Call when family member AGREES to book on behalf of target person.

        TRIGGERS: "haan", "yes", "theek hai", "main kar sakta/sakti hoon"
        RETURNS: Dict with status, next_task
        """
        logger.info("[WelcomeTask] Family member agreed to book on behalf")

        # Continue with the flow - family member will act on behalf
        self.complete(
            IdentityResult(confirmed=True, first_name=self.call_state.first_name)
        )
        return {
            "status": "family_member_booking_confirmed",
            "first_name": self.call_state.first_name,
            "next_task": "VerifyDetailsTask"
        }

    @function_tool
    async def handle_family_member_refuses(self, context: RunContext) -> Dict[str, str]:
        """
        Call when family member REFUSES to book on behalf.

        TRIGGERS: "nahi", "no", "main nahi kar sakta", "unse baat karo"
        RETURNS: Dict with status, reason
        """
        logger.info("[WelcomeTask] Family member refused - ending call politely")

        await agent_speak(
            context.session,
            "Ok, कोई problem नहीं। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Family member refused to book on behalf"
        await self._end_call()

        return {
            "status": "call_ended",
            "reason": "family_member_refused"
        }

    @function_tool
    async def handle_wrong_number(self, context: RunContext) -> Dict[str, str]:
        """
        Call when user confirms they are NOT from the household (wrong number).

        TRIGGERS: "nahi", "galat number hai", "not from their house"
        RETURNS: Dict with status, reason
        """
        logger.info("[WelcomeTask] Wrong number - ending call")

        await agent_speak(
            context.session,
            "Ok, माफ़ी चाहती हूँ। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Wrong number - not target person or household"
        await self._end_call()

        return {
            "status": "call_ended",
            "reason": "wrong_number"
        }

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> Dict[str, Any]:
        """
        Answer customer's interrupting question using knowledge base, then re-ask identity question.

        This implements the "hook back" pattern - answer question, then return to main flow.
        """
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the identity question
        reask_question = f"तो, क्या मेरी बात {self.call_state.first_name} जी से हो रही है?"
        await agent_speak(context.session, reask_question)

        return {
            "status": "question_answered",
            "found_in_kb": kb_result["found"],
            "next_action": "wait_for_identity_confirmation",
            "re_asked_question": reask_question
        }


class VerifyDetailsTask(GlobalNodeTask[DetailsResult]):
    """Verify vehicle registration details."""

    def __init__(self, call_state: CallState):
        # Build task-specific prompt with injected values
        task_prompt = VERIFY_DETAILS_TASK_PROMPT.replace(
            "{digits}", call_state.last_four_digits
        ).replace(
            "{model}", call_state.model
        )
        super().__init__(
            call_state=call_state,
            instructions=task_prompt + "\n\n" + GLOBAL_DECISION_TREE
        )

    async def on_enter(self) -> None:
        """Ask for registration confirmation."""
        # Track current task for global nodes
        self.call_state.current_task_id = "VerifyDetailsTask"
        # Format digits for speech
        digits_spoken = " ".join(list(self.call_state.last_four_digits))
        await agent_speak(
            self.session,
            f"क्या आप जल्दी से confirm कर देंगे कि आपकी निसान {self.call_state.model} के "
            f"registration number के last four digits {digits_spoken} ही हैं?"
        )

    @function_tool
    async def confirm_details(self, context: RunContext) -> None:
        """User confirms the details are correct."""
        self.complete(
            DetailsResult(
                verified=True, last_four_digits=self.call_state.last_four_digits
            )
        )

    @function_tool
    async def correct_details(
        self, context: RunContext, correct_last_four: str
    ) -> None:
        """User provides corrected last 4 digits."""
        # Validate it's 4 digits
        if len(correct_last_four) == 4 and correct_last_four.isdigit():
            self.call_state.last_four_digits = correct_last_four
            self.complete(
                DetailsResult(verified=True, last_four_digits=correct_last_four)
            )
        else:
            await context.session.generate_reply(
                instructions="Ask for 4 digits only, no letters."
            )

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask verification."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the verification question
        digits_spoken = " ".join(list(self.call_state.last_four_digits))
        await agent_speak(
            context.session,
            f"तो, क्या आप confirm कर सकते हैं कि आपकी निसान {self.call_state.model} के "
            f"registration number के last four digits {digits_spoken} हैं?"
        )

        return "Re-asked verification question. Wait for user's response."


class VerifyLastServiceTask(GlobalNodeTask[LastServiceResult]):
    """Ask about last service date - accept any response."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions="""
            Ask when the customer's last service was.
            Accept ANY response: exact date, approximate month, "don't remember", or refusal.
            Move forward regardless of their answer.
            Speak in Hindi/Hinglish.

            If the customer asks questions, use the answer_question tool to look up answers in the knowledge base.

            IMPORTANT - GLOBAL CONDITIONS (check these FIRST before any other response):
            - If user says they are CURRENTLY driving → call handle_driving_safety
            - If user says they shifted/moved to another city → call handle_shifted_city
            - If user's response is unclear/irrelevant/unusable → call handle_invalid_response
            - If the user says they are busy or wants to end the survey or call → handle_busy_or_end
            """
        )

    async def on_enter(self) -> None:
        """Ask for last service date."""
        # Track current task for global nodes
        self.call_state.current_task_id = "VerifyLastServiceTask"
        await agent_speak(
            self.session,
            "क्या आप please मुझे अपनी last service की date या month बता सकते हैं? "
            "इससे हमें आपकी car के maintenance का रिकॉर्ड रखने और आपको best service provide करने में मदद मिलेगी।"
        )

    @function_tool
    async def record_last_service(self, context: RunContext, response: str) -> None:
        """
        Record any response about last service.
        Response can be: date, month, "don't remember", "don't know", etc.
        """
        self.call_state.last_service_date = response
        self.complete(LastServiceResult(date_provided=response))

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the last service question
        await agent_speak(
            context.session,
            "तो, क्या आप please मुझे अपनी last service की date या month बता सकते हैं?"
        )

        return "Re-asked last service question. Wait for user's response."


class CollectKmReadingTask(GlobalNodeTask[KmReadingResult]):
    """Ask for current kilometer reading - accept any response."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=f"""
            Ask for the customer's current kilometer reading for their Nissan {call_state.model}.
            Accept ANY response: exact reading, approximate value, "don't remember", or refusal.
            Move forward regardless of their answer.
            Speak in Hindi/Hinglish.

            If the customer asks questions, use the answer_question tool to look up answers in the knowledge base.

            IMPORTANT - GLOBAL CONDITIONS (check these FIRST before any other response):
            - If user says they are CURRENTLY driving → call handle_driving_safety
            - If user says they shifted/moved to another city → call handle_shifted_city
            - If user's response is unclear/irrelevant/unusable → call handle_invalid_response
            - If user says their service is ALREADY DONE → call handle_service_already_completed
              (then based on their answer: handle_serviced_at_nissan_center OR handle_serviced_at_local_workshop)
            - If user says they SOLD the car / no longer own it → call handle_car_sold
              (then call handle_new_owner_details with any details provided, or empty if refused)
            - If user is BUSY or wants to END the call → call handle_busy_or_end
            """
        )

    async def on_enter(self) -> None:
        """Ask for km reading."""
        # Track current task for global nodes
        self.call_state.current_task_id = "CollectKmReadingTask"
        await agent_speak(
            self.session,
            f"क्या आप कृपया अपनी निसान {self.call_state.model} की current kilometer reading बता सकते हैं? "
            "Approximate value भी चलेगी।"
        )

    @function_tool
    async def record_km_reading(self, context: RunContext, response: str) -> None:
        """
        Record any response about km reading.
        Response can be: exact number, approximate, "don't remember", etc.
        """
        self.call_state.current_km_reading = response
        self.complete(KmReadingResult(reading_provided=response))

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the km reading question
        await agent_speak(
            context.session,
            f"तो, आपकी निसान {self.call_state.model} की current kilometer reading क्या है? "
            "Approximate value भी चलेगी।"
        )

        return "Re-asked km reading question. Wait for user's response."


class CollectConcernsTask(GlobalNodeTask[ConcernsResult]):
    """Ask about any vehicle concerns."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=COLLECT_CONCERNS_TASK_PROMPT + "\n\n" + GLOBAL_DECISION_TREE
        )
        self._concerns = []

    async def on_enter(self) -> None:
        """Ask about concerns - uses pre-generated audio if available."""
        # Track current task for global nodes
        self.call_state.current_task_id = "CollectConcernsTask"
        # Use unified speak helper (static audio → streaming cache → standard TTS)
        await agent_speak(
            self.session,
            "क्या आपको अपनी निसान से कोई दिक्कत महसूस हुई है—जैसे आवाज़, AC कूलिंग, "
            "Mileage कम होना या कुछ और जो हम Servicing के time चेक करें?",
            task_name="CollectConcernsTask"
        )

    @function_tool
    async def record_concerns(self, context: RunContext, concerns: list[str]) -> None:
        """Record the customer's concerns."""
        self._concerns = concerns
        self.call_state.customer_concerns = concerns
        await agent_speak(
            context.session,
            "Thank you for sharing that. मैं यह सुनिश्चित करूंगी कि हमारे technicians "
            "इन points पर Servicing के time विशेष ध्यान दें।"
        )
        self.complete(ConcernsResult(has_concerns=True, concerns=concerns))

    @function_tool
    async def no_concerns(self, context: RunContext) -> None:
        """Customer has no concerns."""
        self.complete(ConcernsResult(has_concerns=False, concerns=[]))

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> None:
        """
        Hook-back: Answer customer's interrupting question, then re-ask about concerns.
        Uses knowledge base lookup for accurate answers.
        """
        # Use kb_lookup tool for better knowledge base search
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            # Found answer in knowledge base
            await agent_speak(context.session, kb_result["answer"])
        else:
            # Not in knowledge base - generate answer using LLM
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask original question (hook back)
        await agent_speak(
            context.session,
            "क्या आपको अपनी निसान से कोई दिक्कत महसूस हुई है—जैसे आवाज़, AC कूलिंग, "
            "Mileage कम होना या कुछ और जो हम Servicing के time चेक करें?"
        )


class SelectServiceCenterTask(GlobalNodeTask[ServiceCenterResult]):
    """Let customer choose service center."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions="""
            Ask which service center is more convenient: Ram Mandir or Navi Mumbai.
            Speak in Hindi/Hinglish.

            If the customer asks for addresses or other questions, use the answer_question tool to look up answers in the knowledge base.

            IMPORTANT - GLOBAL CONDITIONS (check these FIRST before any other response):
            - If user says they are CURRENTLY driving → call handle_driving_safety
            - If user says they shifted/moved to another city → call handle_shifted_city
            - If user's response is unclear/irrelevant/unusable → call handle_invalid_response
            - If user says their service is ALREADY DONE → call handle_service_already_completed
              (then based on their answer: handle_serviced_at_nissan_center OR handle_serviced_at_local_workshop)
            - If user says they SOLD the car / no longer own it → call handle_car_sold
              (then call handle_new_owner_details with any details provided, or empty if refused)
            - If user is BUSY or wants to END the call → call handle_busy_or_end
            """
        )

    async def on_enter(self) -> None:
        """Ask for service center preference - uses pre-generated audio if available."""
        # Track current task for global nodes
        self.call_state.current_task_id = "SelectServiceCenterTask"
        # Use unified speak helper (static audio → streaming cache → standard TTS)
        await agent_speak(
            self.session,
            "आपके area में हमारे दो authorized service centers हैं — एक राम मंदिर में और "
            "दूसरा नवी मुंबई में. Aapke liye kaunsa center ज़्यादा convenient रहेगा?",
            task_name="SelectServiceCenterTask"
        )

    @function_tool
    async def select_ram_mandir(self, context: RunContext) -> None:
        """Customer selects Ram Mandir service center."""
        self.call_state.selected_service_center = "Ram Mandir"
        self.complete(ServiceCenterResult(selected_center="Ram Mandir"))

    @function_tool
    async def select_navi_mumbai(self, context: RunContext) -> None:
        """Customer selects Navi Mumbai service center."""
        self.call_state.selected_service_center = "Navi Mumbai"
        self.complete(ServiceCenterResult(selected_center="Navi Mumbai"))

    @function_tool
    async def no_preference(self, context: RunContext) -> None:
        """Customer has no preference - default to Navi Mumbai."""
        self.call_state.selected_service_center = "Navi Mumbai"
        self.complete(ServiceCenterResult(selected_center="Navi Mumbai"))

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the service center question
        await agent_speak(
            context.session,
            "तो, आपके लिए कौनसा center convenient रहेगा — राम मंदिर या नवी मुंबई?"
        )

        return "Re-asked service center question. Wait for user's response."


class SelectServiceTypeTask(GlobalNodeTask[ServiceTypeResult]):
    """Choose between pickup or visit."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions="""
            Offer pickup and drop service or customer can visit themselves.
            Speak in Hindi/Hinglish.

            If the customer asks about pickup service details or has questions, use the answer_question tool to look up answers in the knowledge base.

            IMPORTANT - GLOBAL CONDITIONS (check these FIRST before any other response):
            - If user says they are CURRENTLY driving → call handle_driving_safety
            - If user says they shifted/moved to another city → call handle_shifted_city
            - If user's response is unclear/irrelevant/unusable → call handle_invalid_response
            - If user says their service is ALREADY DONE → call handle_service_already_completed
              (then based on their answer: handle_serviced_at_nissan_center OR handle_serviced_at_local_workshop)
            - If user says they SOLD the car / no longer own it → call handle_car_sold
              (then call handle_new_owner_details with any details provided, or empty if refused)
            - If user is BUSY or wants to END the call → call handle_busy_or_end
            """
        )

    async def on_enter(self) -> None:
        """Offer service type options - uses pre-generated audio if available."""
        # Track current task for global nodes
        self.call_state.current_task_id = "SelectServiceTypeTask"
        # Use unified speak helper (static audio → streaming cache → standard TTS)
        await agent_speak(
            self.session,
            "हम pick-up और drop service भी देते हैं। आप उसे लेना चाहेंगे या "
            "खुद service centre आएँगे?",
            task_name="SelectServiceTypeTask"
        )

    @function_tool
    async def choose_pickup(self, context: RunContext) -> None:
        """Customer wants pickup service."""
        self.call_state.service_type = "pickup"
        self.complete(ServiceTypeResult(service_type="pickup"))

    @function_tool
    async def choose_visit(self, context: RunContext) -> None:
        """Customer will visit themselves."""
        self.call_state.service_type = "visit"
        self.complete(ServiceTypeResult(service_type="visit"))

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the service type question
        await agent_speak(
            context.session,
            "तो, आप pick-up और drop service लेना चाहेंगे या खुद service centre आएँगे?"
        )

        return "Re-asked service type question. Wait for user's response."


class BookPickupTask(GlobalNodeTask[AppointmentResult]):
    """Schedule pickup appointment with validation."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=BOOK_PICKUP_TASK_PROMPT + "\n\n" + GLOBAL_DECISION_TREE
        )
        self._date = None
        self._time = None
        self._address = None

    async def on_enter(self) -> None:
        """Ask for pickup date and time - uses pre-generated audio if available."""
        # Track current task for global nodes
        self.call_state.current_task_id = "BookPickupTask"
        # Use unified speak helper (static audio → streaming cache → standard TTS)
        await agent_speak(
            self.session,
            "Aap Vehicle pick-up के लिए कौन सी date और time आपके लिए सबसे convenient होगा? "
            "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।",
            task_name="BookPickupTask"
        )

    @function_tool
    async def validate_appointment(self, context: RunContext, user_input: str) -> None:
        """
        Validate user's proposed appointment date/time.
        This tool parses natural language and checks business rules.
        """
        # Call the validation tool
        result = await validate_and_parse_appointment(context, user_input)

        if result["valid"]:
            # Valid appointment - store it and ask for address
            self._date = result["date"]
            self._time = result["time"]

            await agent_speak(
                context.session,
                f"Perfect! {self._date} को {self._time} बजे noted. "
                "अब कृपया अपना pickup address बता दीजिए - building name और locality दोनों chahiye."
            )
        else:
            # Invalid - explain why and ask again
            # Use Hindi error message with fallback to prevent None being passed to TTS
            error_msg = result.get("error_message_hi") or "कृपया एक valid date और time बताइए।"
            await agent_speak(context.session, error_msg)

            # Re-ask for valid date/time
            await agent_speak(
                context.session,
                "कृपया कोई और date और time बताइए। Remember, हमारा timing Monday से Saturday, "
                "सुबह 9:30 से शाम 6:30 तक है।"
            )

    @function_tool
    async def record_pickup_address(self, context: RunContext, address: str) -> None:
        """Record pickup address and complete booking."""
        if not self._date or not self._time:
            # Safety check - shouldn't happen
            await agent_speak(context.session, "पहले date और time confirm करें।")
            return

        self._address = address

        # Confirm and complete
        await agent_speak(
            context.session,
            f"Great! आपका pick-up {self._date} को {self._time} पर confirm हो चुका है। "
            "हमारे service advisor काम शुरू करने से पहले सब कुछ review करेंगे। "
            "आपको एक clear estimate और timely updates मिलते रहेंगे।"
        )

        self.complete(
            AppointmentResult(date=self._date, time=self._time, address=self._address)
        )

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask based on what we still need
        if not self._date or not self._time:
            await agent_speak(
                context.session,
                "तो, आपको pick-up के लिए कौन सा date और time suit करेगा?"
            )
            return "Re-asked pickup date/time question. Wait for user's response."
        elif not self._address:
            await agent_speak(
                context.session,
                "आपका pick-up address क्या होगा?"
            )
            return "Re-asked pickup address question. Wait for user's response."

        return "Booking details complete. Proceed with confirmation."


class BookVisitTask(GlobalNodeTask[AppointmentResult]):
    """Schedule visit appointment with validation."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=BOOK_VISIT_TASK_PROMPT + "\n\n" + GLOBAL_DECISION_TREE
        )
        self._date = None
        self._time = None

    async def on_enter(self) -> None:
        """Ask for visit date and time - uses pre-generated audio if available."""
        # Track current task for global nodes
        self.call_state.current_task_id = "BookVisitTask"
        # Use unified speak helper (static audio → streaming cache → standard TTS)
        await agent_speak(
            self.session,
            "Aapke visit के लिए जो exact date और time आपके लिए सबसे convenient हो, कृपया बता दीजिए। "
            "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।",
            task_name="BookVisitTask"
        )

    @function_tool
    async def validate_appointment(self, context: RunContext, user_input: str) -> None:
        """
        Validate user's proposed appointment date/time.
        This tool parses natural language and checks business rules.
        """
        # Call the validation tool
        result = await validate_and_parse_appointment(context, user_input)

        if result["valid"]:
            # Valid appointment - store it and confirm
            self._date = result["date"]
            self._time = result["time"]

            await agent_speak(
                context.session,
                f"Excellent! आपका appointment {self._date} को {self._time} पर confirm है। "
                "हमारे service advisor आपको personally greet करेंगे और काम शुरू करने से पहले "
                "सब कुछ review करेंगे। आपको एक clear estimate और timely updates मिलते रहेंगे। "
                "बस एक छोटा सा reminder — please अपनी service booklet साथ ले आइए।"
            )

            # Complete the task
            self.complete(
                AppointmentResult(date=self._date, time=self._time, address="")
            )
        else:
            # Invalid - explain why and ask again
            # Use Hindi error message with fallback to prevent None being passed to TTS
            error_msg = result.get("error_message_hi") or "कृपया एक valid date और time बताइए।"
            await agent_speak(context.session, error_msg)

            # Re-ask for valid date/time
            await agent_speak(
                context.session,
                "कृपया कोई और date और time बताइए। Remember, हमारा timing Monday से Saturday, "
                "सुबह 9:30 से शाम 6:30 तक है।"
            )

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await agent_speak(context.session, kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the visit date/time question
        if not self._date or not self._time:
            await agent_speak(
                context.session,
                "तो, आपको service centre visit के लिए कौन सा date और time suit करेगा?"
            )
            return "Re-asked visit date/time question. Wait for user's response."

        return "Booking details complete. Proceed with confirmation."


# ============================================================================
# MAIN AGENT
# ============================================================================


class NissanServiceAgent(Agent):
    """Main agent that orchestrates the entire conversation flow."""

    def __init__(self, call_state: CallState, latency_tracker=None):
        self.call_state = call_state
        self.latency_tracker = latency_tracker

        # Combine concise system prompt with language rules and global decision tree
        combined_instructions = (
            AGENT_SYSTEM_PROMPT + "\n\n" +
            LANGUAGE_RULES + "\n\n" +
            GLOBAL_DECISION_TREE
        )

        super().__init__(instructions=combined_instructions)

    def _on_stt_metrics(self, metrics: STTMetrics) -> None:
        """Handle detailed STT metrics from session.stt (sync handler)."""
        try:
            from datetime import datetime as dt
            timestamp = dt.fromtimestamp(metrics.timestamp).strftime('%H:%M:%S') if hasattr(metrics, 'timestamp') else "N/A"

            logger.info(
                f"🎤 STT Metrics: "
                f"Duration={getattr(metrics, 'duration', 0):.2f}s | "
                f"Audio={getattr(metrics, 'audio_duration', 0):.2f}s | "
                f"Streamed={'✓' if getattr(metrics, 'streamed', False) else '✗'} | "
                f"Time={timestamp}"
            )

            # Also record to latency tracker if available
            if self.latency_tracker:
                self.latency_tracker.record_stt_metrics(metrics)
        except Exception as e:
            logger.debug(f"Error in STT metrics handler: {e}")

    def _on_eou_metrics(self, metrics: EOUMetrics) -> None:
        """Handle detailed EOU metrics from session.stt (sync handler)."""
        try:
            from datetime import datetime as dt
            timestamp = dt.fromtimestamp(metrics.timestamp).strftime('%H:%M:%S') if hasattr(metrics, 'timestamp') else "N/A"

            eou_delay = getattr(metrics, 'end_of_utterance_delay', 0)
            trans_delay = getattr(metrics, 'transcription_delay', 0)

            logger.info(
                f"⏱️ EOU Metrics: "
                f"EOU Delay={eou_delay*1000:.0f}ms | "
                f"Transcription Delay={trans_delay*1000:.0f}ms | "
                f"Speech ID={getattr(metrics, 'speech_id', 'N/A')} | "
                f"Time={timestamp}"
            )

            # Also record to latency tracker if available
            if self.latency_tracker:
                self.latency_tracker.record_eou_metrics(metrics)
        except Exception as e:
            logger.debug(f"Error in EOU metrics handler: {e}")

    async def on_enter(self) -> None:
        """Start the conversation workflow."""
        logger.info("Starting Nissan Service booking workflow")

        # Attach STT and EOU metrics handlers to session.stt
        if self.latency_tracker and hasattr(self, 'session') and self.session:
            # Use sync handlers directly (no asyncio.create_task needed)
            self.session.stt.on("metrics_collected", self._on_stt_metrics)
            self.session.stt.on("eou_metrics_collected", self._on_eou_metrics)
            logger.info("✅ STT/EOU metrics handlers attached to session.stt")

        # Create task group for the main conversation flow
        task_group = TaskGroup()

        # Add tasks in order
        task_group.add(
            lambda: WelcomeTask(self.call_state),
            id="welcome",
            description="Confirm customer identity",
        )

        task_group.add(
            lambda: VerifyDetailsTask(self.call_state),
            id="verify_details",
            description="Verify vehicle registration",
        )

        task_group.add(
            lambda: CollectKmReadingTask(self.call_state),
            id="collect_km_reading",
            description="Ask for current kilometer reading",
        )

        task_group.add(
            lambda: VerifyLastServiceTask(self.call_state),
            id="verify_last_service",
            description="Ask about last service date",
        )

        task_group.add(
            lambda: CollectConcernsTask(self.call_state),
            id="collect_concerns",
            description="Ask about vehicle concerns",
        )

        task_group.add(
            lambda: SelectServiceCenterTask(self.call_state),
            id="select_center",
            description="Choose service center location",
        )

        task_group.add(
            lambda: SelectServiceTypeTask(self.call_state),
            id="select_type",
            description="Choose pickup or visit",
        )

        # Execute the task group
        results = await task_group
        task_results = results.task_results

        # Based on service type, book appointment
        service_type = task_results["select_type"].service_type

        if service_type == "pickup":
            pickup_result = await BookPickupTask(self.call_state)
            logger.info(
                f"Pickup scheduled: {pickup_result.date} at {pickup_result.time}"
            )
        else:
            visit_result = await BookVisitTask(self.call_state)
            logger.info(f"Visit scheduled: {visit_result.date} at {visit_result.time}")

        # Final thank you and end call
        await agent_speak(
            self.session,
            f"{self.call_state.first_name} ji, निसान choose karne ke liye thank you. "
            "Aap hamari निसान family ka important hissa hain, aur hum aapki car ko best care "
            "dene के लिए excited hain।"
        )

        # End the call properly
        try:
            job_ctx = get_job_context()
            logger.info("Ending call and cleaning up room")
            # Give a moment for the final message to play
            import asyncio

            await asyncio.sleep(2)
            # Delete the room to end the call
            await job_ctx.api.room.delete_room(
                api.DeleteRoomRequest(room=job_ctx.room.name)
            )
        except Exception as e:
            logger.warning(f"Could not end call gracefully: {e}")


# ============================================================================
# STATIC AUDIO PLAYER - Pre-generated audio for task entry prompts
# ============================================================================

# Directory where pre-generated audio files are stored
STATIC_AUDIO_DIR = Path(__file__).parent / "static-audio"

# Mapping of task names to their static prompts and audio filenames
# Only tasks with non-personalized entry messages are included
STATIC_TASK_AUDIO: Dict[str, Dict[str, str]] = {
    "CollectConcernsTask": {
        "text": "क्या आपको अपनी निसान से कोई दिक्कत महसूस हुई है—जैसे आवाज़, AC कूलिंग, Mileage कम होना या कुछ और जो हम Servicing के time चेक करें?",
        "audio_file": "collect_concerns.wav"
    },
    "SelectServiceCenterTask": {
        "text": "आपके area में हमारे दो authorized service centers हैं — एक राम मंदिर में और दूसरा नवी मुंबई में. Aapke liye kaunsa center ज़्यादा convenient रहेगा?",
        "audio_file": "select_service_center.wav"
    },
    "SelectServiceTypeTask": {
        "text": "हम pick-up और drop service भी देते हैं। आप उसे लेना चाहेंगे या खुद service centre आएँगे?",
        "audio_file": "select_service_type.wav"
    },
    "BookPickupTask": {
        "text": "Aap Vehicle pick-up के लिए कौन सी date और time आपके लिए सबसे convenient होगा? हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।",
        "audio_file": "book_pickup.wav"
    },
    "BookVisitTask": {
        "text": "Aapke visit के लिए जो exact date और time आपके लिए सबसे convenient हो, कृपया बता दीजिए। हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।",
        "audio_file": "book_visit.wav"
    },
}


class StaticAudioPlayer:
    """
    Plays pre-generated audio files for static task entry prompts.

    Benefits:
    - Zero latency for task entry messages (no TTS call needed)
    - Consistent voice quality for repeated prompts
    - Reduces TTS API costs

    Usage:
    1. Pre-generate WAV files for each static prompt using the TTS voice
    2. Store them in the static-audio/ directory with matching filenames
    3. Call play_task_entry() in task's on_enter() method
    """

    def __init__(self, audio_dir: Path = STATIC_AUDIO_DIR):
        self.audio_dir = audio_dir
        self._plays = 0
        self._fallbacks = 0

        # Create directory if it doesn't exist
        os.makedirs(audio_dir, exist_ok=True)
        logger.info(f"📁 Static audio directory: {os.path.abspath(audio_dir)}")

        # Check which audio files exist
        available = []
        missing = []
        for task_name, config in STATIC_TASK_AUDIO.items():
            audio_path = audio_dir / config["audio_file"]
            if audio_path.exists():
                available.append(task_name)
            else:
                missing.append(task_name)

        if available:
            logger.info(f"✅ Static audio available for: {', '.join(available)}")
        if missing:
            logger.warning(f"⚠️ Static audio missing for: {', '.join(missing)} (will use TTS fallback)")

    def _load_wav_file(self, audio_path: Path) -> rtc.AudioFrame | None:
        """Load a WAV file and return an AudioFrame."""
        import wave

        try:
            with wave.open(str(audio_path), 'rb') as wav_file:
                num_channels = wav_file.getnchannels()
                sample_rate = wav_file.getframerate()
                sample_width = wav_file.getsampwidth()
                # Read all available frames (ignore possibly incorrect nframes in header)
                frames_data = wav_file.readframes(wav_file.getnframes())

            # Calculate actual frame count from data size, not header
            # This fixes WAV files with incorrect nframes (e.g., from streaming TTS)
            actual_frames = len(frames_data) // (num_channels * sample_width)

            if actual_frames == 0:
                logger.warning(f"⚠️ WAV file {audio_path} has no audio data")
                return None

            audio_frame = rtc.AudioFrame(
                data=frames_data,
                sample_rate=sample_rate,
                num_channels=num_channels,
                samples_per_channel=actual_frames,
            )
            logger.debug(f"Loaded WAV: {audio_path.name}, {actual_frames} frames, {sample_rate}Hz, {num_channels}ch")
            return audio_frame
        except Exception as e:
            logger.warning(f"⚠️ Failed to load WAV file {audio_path}: {e}")
            return None

    async def play_task_entry(
        self,
        task_name: str,
        session: AgentSession
    ) -> bool:
        """
        Play pre-generated audio for a task's entry prompt.

        Args:
            task_name: Name of the task (e.g., "CollectConcernsTask")
            session: The AgentSession to play audio through

        Returns:
            True if played from static audio, False if fallback to TTS needed
        """
        if task_name not in STATIC_TASK_AUDIO:
            logger.debug(f"No static audio configured for task: {task_name}")
            return False

        config = STATIC_TASK_AUDIO[task_name]
        audio_path = self.audio_dir / config["audio_file"]
        text = config["text"]

        if not audio_path.exists():
            logger.debug(f"Static audio file not found: {audio_path}, using TTS fallback")
            self._fallbacks += 1
            await session.say(text)
            return False

        # Load and play the audio file
        audio_frame = self._load_wav_file(audio_path)
        if audio_frame is None:
            logger.warning(f"Failed to load audio for {task_name}, using TTS fallback")
            self._fallbacks += 1
            await session.say(text)
            return False

        # Create async generator for the audio frame
        async def audio_generator():
            yield audio_frame

        # Play the audio with text for context (LLM will see this in transcript)
        logger.info(f"🎵 Playing static audio for {task_name}")
        await session.say(text, audio=audio_generator())
        self._plays += 1
        return True

    def get_task_text(self, task_name: str) -> str | None:
        """Get the text for a task's static prompt (for context/fallback)."""
        if task_name in STATIC_TASK_AUDIO:
            return STATIC_TASK_AUDIO[task_name]["text"]
        return None

    def get_stats(self) -> dict:
        """Get playback statistics."""
        total = self._plays + self._fallbacks
        hit_rate = (self._plays / total * 100) if total > 0 else 0
        return {
            "static_plays": self._plays,
            "tts_fallbacks": self._fallbacks,
            "hit_rate": f"{hit_rate:.1f}%",
            "audio_dir": str(self.audio_dir)
        }


# Global static audio player instance (initialized in entrypoint)
static_audio_player: StaticAudioPlayer | None = None


# ============================================================================
# STREAMING TTS HELPERS
# ============================================================================


async def say_with_streaming_cache(
    session: AgentSession,
    text: str,
    use_cache: bool = True
) -> bool:
    """
    Speak text using streaming TTS with chunk-level caching.

    This provides lower latency than standard TTS by:
    1. Breaking text into semantic chunks
    2. Checking cache for each chunk
    3. Using Cartesia continuations for prosody

    Args:
        session: The AgentSession to speak through
        text: Text to speak
        use_cache: Whether to use caching (default: True)

    Returns:
        True if successful, False if fallback to standard TTS was used
    """
    global streaming_tts_engine

    if not streaming_tts_engine or not use_cache:
        # Fallback to standard TTS
        await session.say(text)
        return False

    try:
        audio_frames = []

        async for segment in streaming_tts_engine.synthesize_text(text):
            if segment.audio_data:
                frame = rtc.AudioFrame(
                    data=segment.audio_data,
                    sample_rate=segment.sample_rate,
                    num_channels=segment.num_channels,
                    samples_per_channel=len(segment.audio_data) // 2
                )
                audio_frames.append(frame)

        if audio_frames:
            async def audio_generator():
                for frame in audio_frames:
                    yield frame

            await session.say(text, audio=audio_generator())
            return True
        else:
            # No audio generated, fallback
            await session.say(text)
            return False

    except Exception as e:
        logger.warning(f"Streaming TTS error, falling back to standard: {e}")
        await session.say(text)
        return False


async def preload_common_phrases(phrases: List[str]):
    """
    Pre-generate and cache audio for common phrases.

    Call this during initialization to warm up the cache
    with frequently used responses.

    Args:
        phrases: List of text phrases to pre-generate
    """
    global streaming_tts_engine

    if not streaming_tts_engine:
        logger.warning("Streaming TTS engine not initialized, skipping preload")
        return

    logger.info(f"Preloading {len(phrases)} common phrases...")

    for phrase in phrases:
        try:
            # Generate and cache (result is discarded, but cache is populated)
            async for _ in streaming_tts_engine.synthesize_text(phrase):
                pass
            logger.debug(f"Preloaded: {phrase[:50]}...")
        except Exception as e:
            logger.warning(f"Failed to preload phrase: {e}")

    logger.info("Phrase preloading complete")


async def agent_speak(
    session: AgentSession,
    text: str,
    task_name: str | None = None,
    allow_interruptions: bool = True,
    use_streaming_cache: bool = True
) -> None:
    """
    Unified speaking helper that uses the best available TTS method.

    Priority order:
    1. Static audio (for task entry prompts with pre-generated audio)
    2. Streaming TTS cache (for dynamic text with chunk-level caching)
    3. Standard TTS (fallback)

    Args:
        session: The AgentSession to speak through
        text: Text to speak
        task_name: Optional task name to check for static audio (e.g., "CollectConcernsTask")
        allow_interruptions: Whether the user can interrupt (default: True)
        use_streaming_cache: Whether to try streaming cache before standard TTS (default: True)
    """
    global static_audio_player, streaming_tts_engine

    # 1. Try static audio first (for task entry prompts)
    # COMMENTED OUT FOR TESTING STREAMING CACHE
    # if task_name and static_audio_player:
    #     played = await static_audio_player.play_task_entry(task_name, session)
    #     if played:
    #         logger.debug(f"[agent_speak] Used static audio for {task_name}")
    #         return

    # 2. Try streaming TTS cache (for dynamic text)
    logger.debug(f"[agent_speak] use_streaming_cache={use_streaming_cache}, engine={streaming_tts_engine is not None}")
    if use_streaming_cache and streaming_tts_engine:
        logger.info(f"[agent_speak] Using streaming TTS for: {text[:50]}...")
        try:
            audio_frames = []
            cache_hits = 0
            cache_misses = 0

            async for segment in streaming_tts_engine.synthesize_text(text):
                if segment.audio_data:
                    frame = rtc.AudioFrame(
                        data=segment.audio_data,
                        sample_rate=segment.sample_rate,
                        num_channels=segment.num_channels,
                        samples_per_channel=len(segment.audio_data) // (segment.num_channels * 2)
                    )
                    audio_frames.append(frame)
                    if segment.is_cached:
                        cache_hits += 1
                    else:
                        cache_misses += 1

            logger.info(f"[agent_speak] Got {len(audio_frames)} audio frames, hits={cache_hits}, misses={cache_misses}")

            if audio_frames:
                async def audio_generator():
                    for frame in audio_frames:
                        yield frame

                await session.say(text, audio=audio_generator(), allow_interruptions=allow_interruptions)
                logger.info(f"[agent_speak] Streaming cache: {cache_hits} hits, {cache_misses} misses")
                return
            else:
                logger.warning(f"[agent_speak] No audio frames generated, falling back to standard TTS")

        except Exception as e:
            logger.warning(f"[agent_speak] Streaming TTS error: {e}, falling back to standard")

    # 3. Fallback to standard TTS
    logger.info(f"[agent_speak] Using standard TTS for: {text[:50]}...")
    await session.say(text, allow_interruptions=allow_interruptions)


# ============================================================================
# SERVER SETUP
# ============================================================================


def prewarm(proc: JobProcess):
    """Pre-warm models before handling sessions."""
    proc.userdata["vad"] = silero.VAD.load()


async def entrypoint(ctx: JobContext):
    """Main agent session handler."""

    # Connect to room first
    await ctx.connect()

    room_name = ctx.room.name

    # Logging setup
    ctx.log_context_fields = {"room": room_name}
    logger.info(f"New session started: room={room_name}")

    # Parse metadata from dispatch
    metadata = {}
    if ctx.job.metadata:
        try:
            metadata = json.loads(ctx.job.metadata)
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse job metadata: {ctx.job.metadata}")

    phone = metadata.get("phone_number", "console_user")
    logger.info(f"Phone number: {phone}")

    # === Create SIP Participant (if real call) ===
    if phone != "console_user":
        sip_trunk_id = metadata.get("sip_trunk_id") or os.getenv("SIP_OUTBOUND_TRUNK_ID")
        if not sip_trunk_id:
            logger.error("SIP_OUTBOUND_TRUNK_ID missing - cannot make call")
            return

        try:
            logger.info(f"Dialing {phone} via SIP trunk {sip_trunk_id}...")
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=room_name,
                    sip_trunk_id=sip_trunk_id,
                    sip_call_to=phone,
                    participant_identity=phone,
                    wait_until_answered=False,
                )
            )

            # Wait for user to answer (up to 40 seconds)
            participant_joined = False
            logger.info("Waiting for participant to answer...")

            for attempt in range(40):
                await asyncio.sleep(1)
                for p in ctx.room.remote_participants.values():
                    if p.identity == phone:
                        logger.info(f"User answered and joined (attempt {attempt + 1}/40)")
                        participant_joined = True
                        break
                if participant_joined:
                    break

            if not participant_joined:
                logger.warning("User did not answer within 40s - ending call")
                return

        except Exception as e:
            logger.error(f"SIP participant creation failed: {e}")
            return

    # Initialize latency tracker
    latency_tracker = ComponentLatencyTracker()

    # Initialize static audio player for pre-generated task entry prompts
    global static_audio_player
    static_audio_player = StaticAudioPlayer()

    # Initialize streaming TTS engine with chunk-level caching
    global streaming_tts_engine
    cartesia_voice_id = "f5ae692c-3512-43c4-9fcd-79e75bd2100c"
    cartesia_api_key = os.getenv("CARTESIA_API_KEY")

    if cartesia_api_key:
        streaming_tts_engine = StreamingTTSEngine(
            voice_id=cartesia_voice_id,
            api_key=cartesia_api_key,
            language="hi",
            enable_cache=True,
            cache_dir="streaming-audio-cache"
        )
        logger.info("Streaming TTS engine initialized with chunk-level caching")
    else:
        logger.warning("CARTESIA_API_KEY not set - streaming TTS caching disabled")
        streaming_tts_engine = None

    # Initialize call state
    # TODO: Load from dispatch metadata
    call_state = CallState(
        first_name=metadata.get("dial_info", {}).get("name", "Customer"),
        customer_name=metadata.get("dial_info", {}).get("name", "Customer"),
        model=metadata.get("vehicle_info", {}).get("model", "Magnite"),
        last_four_digits=metadata.get("vehicle_info", {}).get("last_four_digits", "4 2 6 2"),
        last_service_date=metadata.get("vehicle_info", {}).get("last_service_date", ""),
        call_start_time=datetime.now(),
    )

    # Load knowledge base into initial context (RAG best practice)
    initial_ctx = ChatContext()

    # Add knowledge base as system context
    kb_summary = """You have access to a comprehensive knowledge base about Nissan service center operations.
        The knowledge base includes:
        - Service center locations (Ram Mandir and Navi Mumbai)
        - Operating hours (Mon-Sat, 9:30 AM - 6:30 PM)
        - Service pricing and duration information
        - Trust and data privacy information
        - Complaint handling procedures

        When answering questions, search your knowledge base first before generating responses.
        Use the search_knowledge_base function to find relevant information."""

    initial_ctx.add_message(role="assistant", content=kb_summary)

    # Initialize components separately to attach metrics handlers
    # stt = deepgram.STT(language="hi")
    # stt = deepgram.STT(model="nova-3", language="hi", interim_results=True, endpointing_ms=200,)
    stt = deepgram.STT(
        model="nova-3",
        language="hi",
        interim_results=True,
        endpointing_ms=300,
        sample_rate=16000,
    )

    # Using gpt-4o-mini for faster TTFT (~300-500ms vs ~1000-1500ms for gpt-4o)
    llm = openai.LLM(model="gpt-4o-mini")
    tts = cartesia.TTS(
        voice="9b155ffa-4eb4-4ff7-969b-c770916b4aaa",
        language="hi",  # Hindi language for proper Devanagari pronunciation
    )
    # turn_detector = MultilingualModel()

    # =========================================================================
    # METRICS COLLECTION - Attach to each component
    # =========================================================================

    def on_llm_metrics(metrics):
        latency_tracker.record_llm_metrics(metrics)

    def on_stt_metrics(metrics):
        latency_tracker.record_stt_metrics(metrics)

    def on_tts_metrics(metrics):
        latency_tracker.record_tts_metrics(metrics)

    llm.on("metrics_collected", on_llm_metrics)
    stt.on("metrics_collected", on_stt_metrics)
    tts.on("metrics_collected", on_tts_metrics)

    # Set up voice AI pipeline
    session = AgentSession(
        stt=stt,
        llm=llm,
        tts=tts,
        # turn_detection=turn_detector,
        turn_detection="stt",
        vad=ctx.proc.userdata["vad"],
        preemptive_generation=True,
    )

    # EOU metrics are emitted by the AgentSession's metrics_collected event
    @session.on("metrics_collected")
    def on_session_metrics(evt):
        """Handle metrics from session - this includes EOU metrics."""
        try:
            from livekit.agents.metrics import PipelineEOUMetrics
            metrics = evt.metrics if hasattr(evt, 'metrics') else evt

            # Check if it's EOU metrics
            if isinstance(metrics, PipelineEOUMetrics):
                latency_tracker.record_eou_metrics(metrics)
            elif hasattr(metrics, 'end_of_utterance_delay'):
                # Fallback check by attribute
                latency_tracker.record_eou_metrics(metrics)
        except ImportError:
            # If PipelineEOUMetrics not available, check by attribute
            metrics = evt.metrics if hasattr(evt, 'metrics') else evt
            if hasattr(metrics, 'end_of_utterance_delay'):
                latency_tracker.record_eou_metrics(metrics)
        except Exception as e:
            logger.debug(f"Error processing session metrics: {e}")

    # Create agent
    agent = NissanServiceAgent(call_state=call_state, latency_tracker=latency_tracker)

    await session.start(
        agent=agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony()
                if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP
                else noise_cancellation.BVC(),
            ),
        )
    )

    # Shutdown callback to print latency report and audio stats
    async def on_shutdown():
        """Print latency report and audio stats when session ends."""
        logger.info("Session ending - printing latency report")

        # Close streaming TTS engine first to cancel pending tasks
        if streaming_tts_engine:
            try:
                await streaming_tts_engine.close()
            except Exception as e:
                logger.warning(f"Error closing streaming TTS engine: {e}")

            tts_stats = streaming_tts_engine.get_stats()
            logger.info(f"📊 Streaming TTS Stats: {tts_stats}")

        latency_tracker.print_report(room_name)

        # Log static audio playback statistics
        if static_audio_player:
            audio_stats = static_audio_player.get_stats()
            logger.info(f"📊 Static Audio Stats: {audio_stats}")

    ctx.add_shutdown_callback(on_shutdown)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="outbound-caller",
        )
    )
