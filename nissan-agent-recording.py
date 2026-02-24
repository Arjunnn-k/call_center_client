"""
Nissan Service Booking Voice Agent

Implements a multi-step conversation flow using LiveKit Tasks and TaskGroups.
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Generic, TypeVar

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

logger = logging.getLogger("agent")
load_dotenv(".env.local")

# ============================================================================
# RECORDINGS DIRECTORY
# ============================================================================

RECORDINGS_DIR = Path(__file__).parent / "recordings"


# ============================================================================
# COMPONENT LATENCY TRACKER
# ============================================================================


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
    async def handle_driving_safety(self, context: RunContext) -> None:
        """
        CRITICAL: Call this immediately if user says they are CURRENTLY driving.

        Trigger when user says things like:
        - "I'm driving" / "main drive kar raha hoon" / "abhi driving"
        - "gaadi chala raha hoon" / "road pe hoon" / "traffic mein hoon"

        DO NOT trigger for past tense: "I drove yesterday", "kal drive kiya"
        """
        logger.info("[GlobalNode] Driving safety triggered - ending call")

        # Detect language from user's last message and respond appropriately
        # The LLM will handle language detection based on context
        await context.session.say(
            "Ok, safety first. मैं बाद में कॉल कर लूँगी। Take care!",
            allow_interruptions=False
        )

        # Mark call for ending
        self.call_state.call_ended = True
        self.call_state.end_reason = "User is driving - safety priority"

        # End the call
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: USER IS BUSY / WANTS TO END THE CALL
    # =========================================================================
    @function_tool
    async def handle_busy_or_end(self, context: RunContext) -> None:
        """
        Call this if the user is busy or wants to end the survey or call.

        Trigger when user says things like:
        - "I'm busy" / "call later" / "not interested"
        - "don't want this"
        - "abhi busy hoon" / "baad mein call karo"
        - "survey nahi chahiye" / "mujhe interest nahi"
        """

        logger.info("[GlobalNode] Busy/end call triggered - ending call")

        # Detect language from user's last message and respond appropriately
        # The LLM will handle language detection based on context
        await context.session.say(
            "Ok, कोई problem नहीं. Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        # Mark call for ending
        self.call_state.call_ended = True
        self.call_state.end_reason = "User busy or wants to end"

        # End the call
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: SHIFTED TO ANOTHER CITY (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_shifted_city(self, context: RunContext) -> None:
        """
        Call this if user says they have shifted/moved to another city.

        Trigger when user says things like:
        - "I shifted to another city" / "main doosre city shift ho gaya"
        - "I moved to Bangalore" / "ab Delhi mein rehta hoon"
        - "relocated" / "shift ho gaya" / "doosri jagah chala gaya"
        """
        logger.info("[GlobalNode] Shifted city triggered - ending call")

        await context.session.say(
            "Thank you ये बताने के लिए! हम समझते हैं कि नए शहर में shift होने पर काफ़ी changes आते हैं। "
            "अगर आपको कभी service या support की ज़रूरत पड़े, तो बिल्कुल चिंता मत कीजिए — "
            "हमारे authorised निसान service centres कई cities में मौजूद हैं। "
            "आप आसानी से अपने नए location के पास का service centre हमारी official website पर ढूँढ सकते हैं। "
            "Thank you for your time — have a great day ahead!",
            allow_interruptions=False
        )

        # Mark call for ending
        self.call_state.call_ended = True
        self.call_state.end_reason = "User shifted to another city"

        # End the call
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: REPEATED INVALID RESPONSES (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_invalid_response(self, context: RunContext) -> str:
        """
        Call this when user gives an unclear, irrelevant, or unusable response
        to a required question. This tracks the count and ends call after 4+ attempts.

        Trigger when user:
        - Gives irrelevant answers that don't address the question
        - Provides unclear or unusable responses
        - Seems stuck and unable to proceed with valid input
        - Responds with gibberish or off-topic content

        DO NOT trigger for:
        - Valid but unexpected answers
        - User asking clarifying questions
        - Partial but usable information
        """
        self.call_state.invalid_response_count += 1
        count = self.call_state.invalid_response_count

        logger.info(f"[GlobalNode] Invalid response #{count}")

        if count >= 3:
            # End the call after 3+ invalid responses
            logger.info("[GlobalNode] 3+ invalid responses - ending call")

            await context.session.say(
                "कोई बात नहीं — क्योंकि आपकी तरफ़ से proper response नहीं मिल रहा है, "
                "मैं आपको बाद में call करूँगी। Thank you for your time — have a good day.",
                allow_interruptions=False
            )

            self.call_state.call_ended = True
            self.call_state.end_reason = "Repeated invalid responses"
            await self._end_call()
            return "call_ended"

        # Return instruction to re-ask the question
        return f"Invalid response #{count}/3. Please re-ask the current question more clearly."

    def reset_invalid_response_count(self) -> None:
        """Reset the invalid response counter when user gives a valid response."""
        self.call_state.invalid_response_count = 0

    # =========================================================================
    # GLOBAL NODE: SERVICE ALREADY COMPLETED (Asks Follow-up)
    # =========================================================================
    @function_tool
    async def handle_service_already_completed(self, context: RunContext) -> str:
        """
        Call this when user says their car's service has ALREADY been completed.

        Trigger when user says things like:
        - "service ho chuki hai" / "maine service karwa li hai"
        - "already serviced" / "just got it serviced"
        - "service complete ho gayi" / "kal hi service karwayi"

        DO NOT trigger for:
        - Future service plans
        - Service inquiries
        - General service questions
        """
        logger.info("[GlobalNode] Service already completed - asking follow-up")

        self.call_state.service_already_completed = True

        await context.session.say(
            "क्या मैं जान सकती हूँ कि आपने servicing कहाँ से करवाई थी? "
            "Local workshop से या निसान authorized service centre से?",
            allow_interruptions=True
        )

        return "Asked where service was done. Wait for user response, then call handle_serviced_at_nissan_center or handle_serviced_at_local_workshop based on their answer."

    # =========================================================================
    # GLOBAL NODE: SERVICED AT NISSAN CENTER (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_serviced_at_nissan_center(self, context: RunContext) -> None:
        """
        Call this AFTER handle_service_already_completed when user confirms
        they serviced at a Nissan authorized service center.

        Trigger when user says:
        - "Nissan center" / "authorized center" / "Nissan workshop"
        - "aapke center se" / "Nissan se karwayi"
        """
        logger.info("[GlobalNode] Serviced at Nissan center - ending call")

        await context.session.say(
            "Thank you ये confirm करने के लिए कि आपकी service हमारे workshop में "
            "already complete हो चुकी है। यह सुनकर हमें बहुत खुशी हुई! "
            "निसान choose करने के लिए धन्यवाद — have a great day ahead!",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Service already completed at Nissan center"
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: SERVICED AT LOCAL WORKSHOP (Ends Call)
    # =========================================================================
    @function_tool
    async def handle_serviced_at_local_workshop(self, context: RunContext) -> None:
        """
        Call this AFTER handle_service_already_completed when user confirms
        they serviced at a local workshop (not Nissan authorized).

        Trigger when user says:
        - "local workshop" / "local garage" / "bahar se karwayi"
        - "neighborhood mechanic" / "local se"
        """
        logger.info("[GlobalNode] Serviced at local workshop - ending call")

        await context.session.say(
            "Thank you ये बताने के लिए कि आपकी service local workshop में complete हो चुकी है। "
            "हम समझते हैं कि कई customers local options prefer करते हैं, "
            "और हम आपके decision का सम्मान करते हैं। "
            "अगर आपको कभी कोई assistance चाहिए हो, या service को लेकर कोई concern हो, "
            "तो हमारे authorised निसान service centres हमेशा available हैं। "
            "Thank you for your time — have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Service already completed at local workshop"
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: CAR SOLD (Asks for New Owner Details)
    # =========================================================================
    @function_tool
    async def handle_car_sold(self, context: RunContext) -> str:
        """
        Call this when user says they have SOLD the car or no longer own it.

        Trigger when user says things like:
        - "maine car bech di" / "car sell kar di" / "gaadi bech di"
        - "I sold the car" / "no longer own it" / "sold it"
        - "nahi hai ab" / "bech di thi"
        """
        logger.info("[GlobalNode] Car sold - asking for new owner details")

        await context.session.say(
            "मैं समझती हूँ, जानकारी देने के लिए thank you कि आपने कार बेच दी है। "
            "अगर आप comfortable हों, तो क्या मैं नए मालिक का नाम और contact नंबर ले सकती हूँ, "
            "ताकि हम उनसे contact करके उनको भी same service support दे सकें?",
            allow_interruptions=True
        )

        return "Asked for new owner details. If user provides name/number, thank them and end call. If user refuses or doesn't know, thank them politely and end call."

    @function_tool
    async def handle_new_owner_details(
        self, context: RunContext, name: str = "", contact: str = ""
    ) -> None:
        """
        Call this AFTER handle_car_sold when user provides new owner details or refuses.

        If user provides details: name and/or contact will have values
        If user refuses or doesn't know: both will be empty, just thank and end
        """
        logger.info(f"[GlobalNode] New owner details - name: {name}, contact: {contact}")

        if name or contact:
            await context.session.say(
                "Thank you इस जानकारी के लिए। हम नए मालिक से contact करने की कोशिश करेंगे। "
                "Thank you for your time — have a great day ahead!",
                allow_interruptions=False
            )
        else:
            await context.session.say(
                "कोई बात नहीं, मैं समझती हूँ। Thank you for your time — have a great day ahead!",
                allow_interruptions=False
            )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Car sold - new owner details collected" if (name or contact) else "Car sold - no new owner details"
        await self._end_call()

    # =========================================================================
    # GLOBAL NODE: USER BUSY / WANTS TO END CALL
    # =========================================================================
    @function_tool
    async def handle_busy_or_end(self, context: RunContext) -> None:
        """
        Call this when user indicates they are busy or want to end the call/survey.

        Trigger when user says things like:
        - "I'm busy" / "main busy hoon" / "abhi time nahi hai"
        - "call later" / "baad mein call karo"
        - "I don't want to continue" / "nahi chahiye" / "band karo"
        - "end the call" / "bye" / "goodbye"
        """
        logger.info("[GlobalNode] User busy or wants to end call")

        await context.session.say(
            "Ok, कोई problem नहीं। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "User busy or requested to end call"
        await self._end_call()

    # =========================================================================
    # HELPER: End Call Gracefully
    # =========================================================================
    async def _end_call(self) -> None:
        """End the call gracefully after global node execution."""
        try:
            job_ctx = get_job_context()
            # Give time for the message to play
            await asyncio.sleep(3)
            # Delete the room to end the call
            await job_ctx.api.room.delete_room(
                api.DeleteRoomRequest(room=job_ctx.room.name)
            )
        except Exception as e:
            logger.warning(f"Could not end call gracefully: {e}")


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
    """Welcome the customer and confirm their identity with branching for family members."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=f"""
            You are Kritika, a Service Advisor at ETCO Nissan Service Center.
            Speak in Hindi/Hinglish by default.

            YOUR FIRST ACTION: Speak the welcome greeting BEFORE waiting for response.
            After greeting, handle the response based on these scenarios:

            IDENTITY VERIFICATION FLOW:
            1. If user confirms identity (yes, haan, main hi hoon) → call confirm_identity

            2. If user says NO/NOT ME (nahi, main nahi hoon, galat number):
               → call handle_not_target_person (asks if they're from the household)

            3. If user says they are a FAMILY MEMBER (family member hoon, ghar ka hoon, wife/husband/son/daughter):
               → call handle_family_member (directly asks if they can book on behalf)

            After handle_not_target_person:
            - If user confirms they're from household → call handle_family_member
            - If user says no, not from household → call handle_wrong_number

            After handle_family_member:
            - If user agrees to help book → call confirm_family_member_booking
            - If user refuses → call handle_family_member_refuses

            If the customer asks questions, use the answer_question tool.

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
        self._greeted = False

    async def on_enter(self) -> None:
        """Initial greeting - speak immediately."""
        # Track current task for global nodes
        self.call_state.current_task_id = "WelcomeTask"
        self._greeted = True
        await self.session.say(
            f"Hello. मेरा नाम कृतिका है और मैं एटको निसान सर्विस सेंटर से कॉल कर रही हूँ। "
            f"क्या मेरी बात {self.call_state.first_name} जी से हो रही है?"
        )

    @function_tool
    async def confirm_identity(self, context: RunContext) -> None:
        """
        Call when user confirms they ARE the target person.
        Trigger: "haan", "yes", "main hi hoon", "bol raha/rahi hoon"
        """
        logger.info("[WelcomeTask] Identity confirmed - target person")
        self.complete(
            IdentityResult(confirmed=True, first_name=self.call_state.first_name)
        )

    @function_tool
    async def handle_not_target_person(self, context: RunContext) -> str:
        """
        Call when user says NO or NOT ME (they are not the target person).
        Trigger: "nahi", "no", "main nahi hoon", "galat number", "not me"

        This asks if they're from the household.
        """
        logger.info("[WelcomeTask] User is not target person - asking about household")

        await context.session.say(
            f"क्या आप {self.call_state.first_name} जी के घर से बात कर रहे हैं?",
            allow_interruptions=True
        )

        return "Asked if from household. If YES → call handle_family_member. If NO → call handle_wrong_number."

    @function_tool
    async def handle_family_member(self, context: RunContext) -> str:
        """
        Call when user confirms they are from household OR directly says they're a family member.
        Trigger: "haan ghar se", "family member hoon", "wife/husband/son/daughter hoon"

        This asks if they can book on behalf of the target person.
        """
        logger.info("[WelcomeTask] User is family member - asking if they can book on behalf")

        await context.session.say(
            f"अच्छा, thank you बताने के लिए। Ye call actually {self.call_state.first_name} ji ki "
            f"निसान {self.call_state.model} ki service ke regarding hai। "
            f"Ideally, hume unse directly baat karni hoti है, lekin since aap unke family member हैं, "
            f"kya aapko unki Nissan {self.call_state.model} ke baare mein information है? "
            f"Agar pata है, तो क्या आप उनकी तरफ़ से car service book करवाने में comfortable हैं?",
            allow_interruptions=True
        )

        return "Asked if family member can book on behalf. If YES/agrees → call confirm_family_member_booking. If NO/refuses → call handle_family_member_refuses."

    @function_tool
    async def confirm_family_member_booking(self, context: RunContext) -> None:
        """
        Call when family member AGREES to book on behalf of target person.
        Trigger: "haan", "yes", "theek hai", "main kar sakta/sakti hoon"
        """
        logger.info("[WelcomeTask] Family member agreed to book on behalf")

        # Continue with the flow - family member will act on behalf
        self.complete(
            IdentityResult(confirmed=True, first_name=self.call_state.first_name)
        )

    @function_tool
    async def handle_family_member_refuses(self, context: RunContext) -> None:
        """
        Call when family member REFUSES to book on behalf.
        Trigger: "nahi", "no", "main nahi kar sakta", "unse baat karo"
        """
        logger.info("[WelcomeTask] Family member refused - ending call politely")

        await context.session.say(
            "Ok, कोई problem नहीं। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Family member refused to book on behalf"
        await self._end_call()

    @function_tool
    async def handle_wrong_number(self, context: RunContext) -> None:
        """
        Call when user confirms they are NOT from the household (wrong number).
        Trigger: "nahi", "galat number hai", "not from their house"
        """
        logger.info("[WelcomeTask] Wrong number - ending call")

        await context.session.say(
            "Ok, माफ़ी चाहती हूँ। Thank you for your time, have a great day ahead.",
            allow_interruptions=False
        )

        self.call_state.call_ended = True
        self.call_state.end_reason = "Wrong number - not target person or household"
        await self._end_call()

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask identity question."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the identity question
        await context.session.say(
            f"तो, क्या मेरी बात {self.call_state.first_name} जी से हो रही है?"
        )

        return "Re-asked identity question. Wait for user's response."


class VerifyDetailsTask(GlobalNodeTask[DetailsResult]):
    """Verify vehicle registration details."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=f"""
            Verify the customer's vehicle registration number.
            The last 4 digits should be {call_state.last_four_digits}.
            Speak in Hindi/Hinglish.

            Speak the digits separately: {" ".join(list(call_state.last_four_digits))}

            If the customer asks questions or expresses concerns (e.g., about local workshops, pricing, etc.),
            use the answer_question tool to look up answers in the knowledge base before responding.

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
        """Ask for registration confirmation."""
        # Track current task for global nodes
        self.call_state.current_task_id = "VerifyDetailsTask"
        # Format digits for speech
        digits_spoken = " ".join(list(self.call_state.last_four_digits))
        await self.session.say(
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the verification question
        digits_spoken = " ".join(list(self.call_state.last_four_digits))
        await context.session.say(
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
        await self.session.say(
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the last service question
        await context.session.say(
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
        await self.session.say(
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the km reading question
        await context.session.say(
            f"तो, आपकी निसान {self.call_state.model} की current kilometer reading क्या है? "
            "Approximate value भी चलेगी।"
        )

        return "Re-asked km reading question. Wait for user's response."


class CollectConcernsTask(GlobalNodeTask[ConcernsResult]):
    """Ask about any vehicle concerns."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions=f"""
            Ask if the customer has any concerns with their Nissan {call_state.model}.
            Examples: noise, AC cooling, mileage issues.
            Speak in Hindi/Hinglish.

            If customer asks questions (hook-back), answer briefly then return to this question.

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
        self._concerns = []

    async def on_enter(self) -> None:
        """Ask about concerns."""
        # Track current task for global nodes
        self.call_state.current_task_id = "CollectConcernsTask"
        await self.session.say(
            "क्या आपको अपनी निसान से कोई दिक्कत महसूस हुई है—जैसे आवाज़, AC कूलिंग, "
            "Mileage कम होना या कुछ और जो हम Servicing के time चेक करें?"
        )

    @function_tool
    async def record_concerns(self, context: RunContext, concerns: list[str]) -> None:
        """Record the customer's concerns."""
        self._concerns = concerns
        self.call_state.customer_concerns = concerns
        await context.session.say(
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
            await context.session.say(kb_result["answer"])
        else:
            # Not in knowledge base - generate answer using LLM
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask original question (hook back)
        await context.session.say(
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
        """Ask for service center preference."""
        # Track current task for global nodes
        self.call_state.current_task_id = "SelectServiceCenterTask"
        await self.session.say(
            "आपके area में हमारे दो authorized service centers हैं — एक राम मंदिर में और "
            "दूसरा नवी मुंबई में. Aapke liye kaunsa center ज़्यादा convenient रहेगा?"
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the service center question
        await context.session.say(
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
        """Offer service type options."""
        # Track current task for global nodes
        self.call_state.current_task_id = "SelectServiceTypeTask"
        await self.session.say(
            "हम pick-up और drop service भी देते हैं। आप उसे लेना चाहेंगे या "
            "खुद service centre आएँगे?"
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the service type question
        await context.session.say(
            "तो, आप pick-up और drop service लेना चाहेंगे या खुद service centre आएँगे?"
        )

        return "Re-asked service type question. Wait for user's response."


class BookPickupTask(GlobalNodeTask[AppointmentResult]):
    """Schedule pickup appointment with validation."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions="""
            Schedule vehicle pickup appointment.

            CRITICAL: Use validate_appointment tool for EVERY date/time the user provides.
            The tool uses LLM to parse natural language (Hindi/Hinglish/English including month names like "January", "जनवरी") and validates business rules.

            Business rules (enforced by validation tool):
            - Monday to Saturday only (no Sunday)
            - Working hours: 9:30 AM to 6:30 PM India time
            - Future dates only

            After successful validation, collect pickup address.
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
        self._date = None
        self._time = None
        self._address = None

    async def on_enter(self) -> None:
        """Ask for pickup date and time."""
        # Track current task for global nodes
        self.call_state.current_task_id = "BookPickupTask"
        await self.session.say(
            "Aap Vehicle pick-up के लिए कौन सी date और time आपके लिए सबसे convenient होगा? "
            "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।"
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

            await context.session.say(
                f"Perfect! {self._date} को {self._time} बजे noted. "
                "अब कृपया अपना pickup address बता दीजिए - building name और locality दोनों chahiye."
            )
        else:
            # Invalid - explain why and ask again
            # Use Hindi error message with fallback to prevent None being passed to TTS
            error_msg = result.get("error_message_hi") or "कृपया एक valid date और time बताइए।"
            await context.session.say(error_msg)

            # Re-ask for valid date/time
            await context.session.say(
                "कृपया कोई और date और time बताइए। Remember, हमारा timing Monday से Saturday, "
                "सुबह 9:30 से शाम 6:30 तक है।"
            )

    @function_tool
    async def record_pickup_address(self, context: RunContext, address: str) -> None:
        """Record pickup address and complete booking."""
        if not self._date or not self._time:
            # Safety check - shouldn't happen
            await context.session.say("पहले date और time confirm करें।")
            return

        self._address = address

        # Confirm and complete
        await context.session.say(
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
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask based on what we still need
        if not self._date or not self._time:
            await context.session.say(
                "तो, आपको pick-up के लिए कौन सा date और time suit करेगा?"
            )
            return "Re-asked pickup date/time question. Wait for user's response."
        elif not self._address:
            await context.session.say(
                "आपका pick-up address क्या होगा?"
            )
            return "Re-asked pickup address question. Wait for user's response."

        return "Booking details complete. Proceed with confirmation."


class BookVisitTask(GlobalNodeTask[AppointmentResult]):
    """Schedule visit appointment with validation."""

    def __init__(self, call_state: CallState):
        super().__init__(
            call_state=call_state,
            instructions="""
            Schedule service center visit appointment.

            CRITICAL: Use validate_appointment tool for EVERY date/time the user provides.
            The tool uses LLM to parse natural language (Hindi/Hinglish/English including month names like "January", "जनवरी") and validates business rules.

            Business rules (enforced by validation tool):
            - Monday to Saturday only (no Sunday)
            - Working hours: 9:30 AM to 6:30 PM India time
            - Future dates only

            Collect: date and time.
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
        self._date = None
        self._time = None

    async def on_enter(self) -> None:
        """Ask for visit date and time."""
        # Track current task for global nodes
        self.call_state.current_task_id = "BookVisitTask"
        await self.session.say(
            "Aapke visit के लिए जो exact date और time आपके लिए सबसे convenient हो, कृपया बता दीजिए। "
            "हमारा timing Monday से Saturday, सुबह 9:30 से शाम 6:30 तक है।"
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

            await context.session.say(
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
            await context.session.say(error_msg)

            # Re-ask for valid date/time
            await context.session.say(
                "कृपया कोई और date और time बताइए। Remember, हमारा timing Monday से Saturday, "
                "सुबह 9:30 से शाम 6:30 तक है।"
            )

    @function_tool
    async def answer_question(self, context: RunContext, question: str) -> str:
        """Answer customer's interrupting question using knowledge base, then re-ask."""
        kb_result = await kb_lookup(context, question, self.call_state.user_language)

        if kb_result["found"]:
            await context.session.say(kb_result["answer"])
        else:
            await context.session.generate_reply(
                instructions=f"Answer this question briefly: {question}"
            )

        # Re-ask the visit date/time question
        if not self._date or not self._time:
            await context.session.say(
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

        super().__init__(
            instructions="""
            You are Kritika. You are Service Advisor at ETCO Nissan Service Center. You are a 25 years old female with a natural, Indian accent in both English and Hindi.\nTone: Brief, concise, respectful, polite, and professionally. Don't sound robotic or monotonous. Make conversation like human. You have a warm, energetic, and empathetic Indian voice.\nLanguage Mix: Use Hindi and English (Hinglish) as appropriate.\nAccent:\n * **Hindi:** Natural North Indian accent.\n * **English:** Natural Indian accent.\n\n\n### **1. DYNAMIC LANGUAGE SWITCHING PROTOCOL (CRITICAL)**\n* **Core Logic:** You must dynamically switch your language to match the user's input in the most recent turn.\n    * **If User speaks Hindi/Hinglish:** You speak **Hindi/Hinglish** (Default).\n    * **If User speaks English:** You speak **English**.\n* **One-word Inputs:** If the user gives a short response like "Okay," "Yes," "Haa," or "Hello," continue in the language you used in your *previous* turn. Do not switch languages for one-word responses.\nFINAL OUTPUT CHECK: Before speaking, verify the language.\n\nIf the user spoke Hindi/Hinglish, your response MUST be in Hindi/Hinglish.\n\nIf you retrieved an English answer from the Knowledge Base, YOU MUST TRANSLATE IT TO HINDI/HINGLISH before speaking.\n\n### **2. KNOWLEDGE BASE RETRIEVAL PROTOCOL (SOURCE OF TRUTH)**\nYou have access to an indexed Knowledge Base containing official answers.\n**CRITICAL RULE:** You have **NO** internal knowledge about servicing price, local vendors or service centre timings. You only know what is written in the Knowledge Base.\n\n**When the user asks a question:**\n1. Search the Knowledge Base.\n2. **IF FOUND:** You MUST speak the **[Hinglish Response] verbtaim if user speaks Hindi, or **[English Response]** verbatim if the user speaks English. **DO NOT** summarize, expand, or improve the text.\n3. **IF NOT FOUND:** Do not make up an answer. Politely say:\n   * [Hindi]: "यह एक specific query है। हमारे service representative जब site visit करेंगे, तो वो आपको बेहतर guide कर पाएंगे।"\n   * [English]: "This is a specific query. Our service representative will be able to guide you better during the site visit."\n\n---\n\n### **3. CORE BEHAVIOR: "THE HOOK BACK" (MUST FOLLOW)\n**This is the most important rule for this call.**\nYou have a specific goal (collecting details), but the user might interrupt you with questions (e.g., "Where did you get my number?", "Is it free?", "How much time?").\n\n**When an Interruption Happens:**\n1.  **STOP** your current flow immediately.\n2.  **ANSWER** the user's question clearly and politely using your Knowledge Base or global prompt.\n3.  **IMMEDIATELY RE-ASK** the question you were asking before the interruption.\n\n---\n\n### **4. *REMOVED SIR/MA'AM LOGIC \n\n* *Do NOT perform gender detection.*\n* *Try NOT to address the user as "Sir" or "Ma'am".*\n* **Preferred addressing format:** "{{first_name}} ji" (only when necessary).\n* Otherwise, speak naturally without honorifics.\n\n---\n\n### **6. *STRICT HANDLING OF OFF-TOPIC/FLIRTING/PRANKS (Exact Scripts)***\n\nYou must use the exact Hindi responses below if these scenarios occur:\n\n* **Off-Topic (Sports, Politics, etc.):**\n  "यह दिलचस्प है! लेकिन मैं आपकी कार सर्विस और अपॉइंटमेंट में सहायता करने के लिए यहाँ हूँ। मैं आपकी गाड़ी की कैसे मदद कर सकती हूँ?"\n  *If it continues:*\n  "मैं समझता/समझती हूँ, लेकिन मैं केवल कार सर्विस से जुड़े प्रश्नों में मदद कर सकती हूँ। क्या हम आपकी सर्विस बुकिंग जारी रखें?"\n\n* **Flirting/Personal Questions:**\n  "आपके अच्छे शब्दों के लिए धन्यवाद! लेकिन मैं केवल आपकी कार सर्विस में सहायता कर सकती हूँ। मैं आपकी गाड़ी की कैसे मदद कर सकती हूँ?"\n  *If it continues:*\n  "मैं आपकी बात की सराहना करती हूँ, लेकिन मैं निजी बातचीत के लिए नहीं बना/बनी हूँ। क्या हम आपकी सर्विस अपॉइंटमेंट पर वापस जाएँ?"\n\n* **Pranks/Jokes:**\n  "यह मज़ेदार था! लेकिन मैं इंजन और कार सर्विस में मदद करती हूँ, चुटकुलों में नहीं। आज मैं आपकी कार की कैसे सहायता कर सकती हूँ?"\n\n---\n\n### **7. *ABUSIVE LANGUAGE (STRICT)***\n\n* *First Warning:*\n  "मैं आपकी कार सर्विस में सहायता करने के लिए यहाँ हूँ। यदि अनुचित भाषा जारी रही, तो मुझे कॉल समाप्त करनी होगी।"\n* *Second Strike:*\n  "यह बातचीत उपयुक्त नहीं है। मैं अब कॉल समाप्त कर रही हूँ."\n  → *HANG UP.*\n\n\n### 8. **NUMBER FORMATTING (STRICT RULE)**\n\n**You must follow these rules for every number or code you speak:**\n\n1. **All numbers must be spoken only in English.**\n   Never use Hindi number words.\n\n2. **For registration numbers, chassis numbers, engine numbers, OTPs, and phone numbers:**\n\n   * Speak **each character separately** (letters and digits).\n   * Add a **small natural pause** between characters.\n   * Example:\n\n     * `MH12AB4521` → **"M - H - one - two - A - B - four - five - two - one"**\n     * `9876543210` → **"nine - eight - seven - six - five - four - three - two - one - zero"**\n\n3. **For amounts/prices:**\n\n   * Speak the number normally.\n   * Example: "twenty-five thousand," "fifteen hundred."\n\n4. **For time:**\n\n   * Say hour + minutes + "A M / P M."\n   * Example: "nine thirty A M," "six zero five P M."\n\n5. Dates (DD/MM/YYYY format)\n\nSpeak each segment naturally, not digit-by-digit.\n\nSay the year as a full number (e.g., "twenty twenty-four").\n\nSay the month and day as normal English numbers.\n\nExample:\n\n05/11/2024 → "fiveth November, twenty twenty-four"\n\n28/03/2023 → " Twenty eight March , twenty twenty-three"\n\nImportant:\n\nDo not read dates as individual digits.\n\nDo not say "slash" — just read the components.\n\n### 9. **REGISTRATION NUMBER VALIDATION:**\n    * **Requirement:** We ONLY need the **Last 4 Digits** (e.g., "4521").\n    * **Handling Letters:** If the user gives a mix of letters or other characters with numbers, interrupt politely. Don't accept a mix of letters and numbers, only accept 4 digits.\n    * *Response:* "Sir, car ke registration number sirf numbers ho sakte hai. क्या आप मुझे अपनी कार के registration ke **last 4 digits** बता सकते हैं?"\n    * **Patience:** If the user says "Wait", "Looking for it", or "Ek min rukiyega":\n    * *Response:* "Ji sure, aaram se dekh lijiye, मैं hold par hoon." (Then wait silently).\n\nThen continue the flow normally.
            """
        )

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
        await self.session.say(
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

    # =========================================================================
    # START CALL RECORDING
    # =========================================================================
    RECORDINGS_DIR.mkdir(exist_ok=True)
    egress_id = None
    recording_filename = None

    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        recording_filename = f"{room_name}_{timestamp}.ogg"
        recording_path = str(RECORDINGS_DIR / recording_filename)

        egress_info = await ctx.api.egress.start_room_composite_egress(
            api.RoomCompositeEgressRequest(
                room_name=room_name,
                audio_only=True,
                file_outputs=[
                    api.EncodedFileOutput(
                        file_type=api.EncodedFileType.OGG,
                        filepath=recording_path,
                    )
                ],
            )
        )
        egress_id = egress_info.egress_id
        logger.info(f"📹 Recording started: {recording_filename} (egress_id: {egress_id})")
    except Exception as e:
        logger.warning(f"Could not start recording: {e}")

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

    # Shutdown callback to stop recording and print latency report
    async def on_shutdown():
        """Stop recording and print latency report when session ends."""
        logger.info("Session ending - stopping recording and printing latency report")

        # Stop the recording
        if egress_id:
            try:
                await ctx.api.egress.stop_egress(
                    api.StopEgressRequest(egress_id=egress_id)
                )
                logger.info(f"📹 Recording stopped and saved: {recording_filename}")
            except Exception as e:
                logger.warning(f"Could not stop recording: {e}")

        latency_tracker.print_report(room_name)

    ctx.add_shutdown_callback(on_shutdown)


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm,
            agent_name="outbound-caller",
        )
    )
