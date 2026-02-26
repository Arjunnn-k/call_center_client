# --- SSL/Certifi Patch: Ensures the correct CA bundle is used for HTTPS requests ---
# This is a workaround for environments with outdated or misconfigured SSL certificates.
# It should be placed at the very top of the script, BEFORE any network libraries are imported.
import ssl
import certifi
import os

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", certifi.where())

# Create a default SSL context using the certifi CA bundle
_ssl_ctx = ssl.create_default_context(cafile=certifi.where())

# (Optional) Monkey-patch aiohttp if it's used and SSL issues persist
if os.getenv("PATCH_AIOHTTP") == "1":
    import aiohttp

    _orig_init = aiohttp.TCPConnector.__init__

    def _patched_init(self, *args, **kwargs):
        if "ssl" not in kwargs or kwargs["ssl"] is None:
            kwargs["ssl"] = _ssl_ctx
        return _orig_init(self, *args, **kwargs)

    aiohttp.TCPConnector.__init__ = _patched_init
# --- End of SSL Patch ---

# At top of your agent file, add:
import gc
import os
import psutil
import threading

# Add this function somewhere
def log_memory():
    process = psutil.Process(os.getpid())
    logger.info(f"Memory usage: {process.memory_info().rss / 1024 / 1024:.1f} MB")

# Call it periodically
def memory_watcher():
    while True:
        time.sleep(30)
        log_memory()
        gc.collect()

threading.Thread(target=memory_watcher, daemon=True).start()

import os
import sys
import time
import asyncio
import json
import logging
import aiohttp
import re
from datetime import datetime
from typing import Any, Dict, Optional, AsyncIterable
from dotenv import load_dotenv
from livekit.plugins import google, deepgram
# from openai.types.beta.realtime.session import TurnDetection, InputAudioTranscription
from livekit.plugins import elevenlabs
from livekit import rtc, api
# from livekit.plugins import speechmatics
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    JobProcess,
    RunContext,
    WorkerOptions,
    RoomInputOptions,
    RoomOutputOptions,
    cli,
    function_tool,
    get_job_context,
    metrics,
    MetricsCollectedEvent,
)
from livekit.plugins import openai, cartesia
# from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import silero
# Load environment variables from .env.local for local development
load_dotenv(dotenv_path=".env.local")

logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")


class ConversationManager:
    """Manages conversation data, loading from local conversation files with metadata fallback support."""

    # Mapping of conversation_id to conversation file names
    CONVERSATION_FILES = {
        0: "conversation_0.json",  # Default: Honda sales pitch (outbound inquiry call)
        1: "conversation_1.json",  # Honda post-purchase customer survey
        # Add more conversation types here in the future:
        # 2: "conversation_2.json",
        # 3: "conversation_3.json",
    }

    def __init__(self):
        self.conversation_data = None
        self.conversation_source = None
        self.conversation_id = None

    async def get_conversation_data(
        self, metadata: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Loads conversation data from local conversation file based on conversation_id.
        Extracts conversation_id from metadata (defaults to 0 if not provided).
        """
        # Extract conversation_id from metadata (default to 0 for Honda sales)
        self.conversation_id = metadata.get("conversation_id", 0) if metadata else 0
        logger.info(f"Using conversation_id: {self.conversation_id}")

        # Load directly from conversation file based on conversation_id
        file_data = self._load_from_file(conversation_id=self.conversation_id)
        if file_data:
            self.conversation_data = file_data
            self.conversation_source = "file"
            conversation_file = self.CONVERSATION_FILES.get(self.conversation_id, f"conversation_{self.conversation_id}.json")
            logger.info(f"Loaded conversation data from {conversation_file} (conversation_id: {self.conversation_id})")

            # Optionally merge metadata overrides
            if metadata:
                metadata_data = self._load_from_metadata(metadata)
                if metadata_data:
                    self.conversation_data = self._merge_conversation_data(
                        file_data, metadata_data
                    )
                    self.conversation_source = "file+metadata"
                    logger.info(
                        "Loaded conversation from file and merged overrides from metadata"
                    )

            return self.conversation_data

        # Fallback to metadata only if file fails
        if metadata:
            metadata_data = self._load_from_metadata(metadata)
            if metadata_data:
                self.conversation_data = metadata_data
                self.conversation_source = "metadata"
                logger.warning("File failed, loaded conversation from metadata only")
                return self.conversation_data

        # If all methods fail
        logger.critical(
            "Could not load conversation data from file or metadata. The agent cannot run."
        )
        self.conversation_data = None
        return None

    def _load_from_metadata(self, metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if "conversation_data" in metadata:
            return metadata.get("conversation_data")
        # Check if the metadata itself contains the conversation structure
        if any(
            key in metadata
            for key in ["agent_info", "dial_info", "conversation_scenarios"]
        ):
            return metadata
        return None

    def _load_from_file(self, file_path: str = None, conversation_id: int = None) -> Optional[Dict[str, Any]]:
        # Priority order:
        # 1. Explicit file_path parameter
        # 2. CONVERSATION_FILE environment variable
        # 3. Conversation file based on conversation_id from CONVERSATION_FILES mapping
        # 4. Fallback to conversation_flexible.json (legacy)

        if file_path:
            # Explicit path provided
            paths_to_try = [file_path]
        elif os.getenv("CONVERSATION_FILE"):
            # Environment variable set
            paths_to_try = [os.getenv("CONVERSATION_FILE")]
        elif conversation_id is not None and conversation_id in self.CONVERSATION_FILES:
            # Use conversation_id to determine file
            paths_to_try = [self.CONVERSATION_FILES[conversation_id]]
        elif conversation_id is not None:
            # conversation_id provided but not in mapping, try convention-based name
            paths_to_try = [f"conversation_{conversation_id}.json"]
        else:
            # Fallback: try conversation_0.json first (default), then conversation_flexible.json (legacy)
            paths_to_try = ["conversation_0.json", "conversation_flexible.json"]

        for path in paths_to_try:
            try:
                with open(path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    logger.info(f"✅ Successfully loaded conversation data from {path}")

                    # Log which format was detected
                    if "intent_responses" in data:
                        logger.info(f"📊 Detected FLEXIBLE conversation format (intent-based)")
                    elif "conversation_scenarios" in data:
                        logger.info(f"📜 Detected LEGACY conversation format (scenario-based)")

                    return data
            except FileNotFoundError:
                logger.debug(f"File not found: {path}, trying next option...")
                continue
            except json.JSONDecodeError as e:
                logger.error(f"Error decoding JSON from {path}: {e}")
                continue
            except Exception as e:
                logger.error(f"Unexpected error reading {path}: {e}")
                continue

        # If we get here, none of the files worked
        logger.error(f"❌ Could not load conversation data from any of: {paths_to_try}")
        return None

    def _merge_conversation_data(
        self, base_data: Dict[str, Any], override_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merges two dictionaries, with override_data taking precedence."""
        merged = base_data.copy()
        for key, value in override_data.items():
            if (
                isinstance(value, dict)
                and key in merged
                and isinstance(merged[key], dict)
            ):
                merged[key].update(value)
            else:
                merged[key] = value
        return merged

    def get_agent_script(
        self, script_id: str, language: str = "hi-en", variables: Dict[str, str] = None
    ) -> str:
        """Gets a specific agent script, substituting variables."""
        scripts = self.conversation_data.get("agent_scripts", {})
        
        # Get the script directly (no language nesting in new structure)
        message = scripts.get(script_id, f"Script '{script_id}' not found")

        if variables:
            for var_name, var_value in variables.items():
                message = message.replace(f"{{{var_name}}}", str(var_value))
        return message

    def find_scenario_by_intent(self, intent: str) -> Optional[Dict[str, Any]]:
        """Finds a conversation scenario that contains a specific customer intent."""
        scenarios = self.conversation_data.get("conversation_scenarios", [])
        for scenario in scenarios:
            for step in scenario.get("conversation_flow", []):
                if step.get("intent") == intent:
                    return scenario
        return None


# Global conversation manager instance
conversation_manager = ConversationManager()


class CallTrackingAPI:
    """Handles API communication with the call tracking backend."""

    def __init__(self):
        self.api_base_url = os.getenv(
            "API_BASE_URL", "http://localhost:6011/api"
        )
        self.api_timeout = 10  # seconds
        self.session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self):
        """Get or create HTTP session."""
        if self.session is None or self.session.closed:
            # For localhost connections, we don't need SSL
            # Use a simple connector without SSL verification
            connector = aiohttp.TCPConnector(
                limit=10, 
                force_close=False,  # Don't force close to prevent premature closure
                keepalive_timeout=30,
                enable_cleanup_closed=True
            )
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=self.api_timeout),
                headers={"Content-Type": "application/json"},
            )
            logger.info(
                f"Created new HTTP session for API calls to {self.api_base_url}"
            )
        return self.session

    async def send_call_status(
        self,
        room_name: str,
        phone_number: str,
        status: str,
        participant_id: str = None,
        duration: int = None,
        error_message: str = None,
        metadata: dict = None,
        s3_url: str = None,
    ):
        """Send call status update to the backend."""
        url = f"{self.api_base_url}/call-tracking/status"
        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "status": status,
                "timestamp": str(int(time.time() * 1000)),  # milliseconds as string
                "participantId": participant_id,
                "duration": duration,
                "errorMessage": error_message,
                "metadata": metadata,
                "s3Url": s3_url,
            }

            # Remove None values
            payload = {k: v for k, v in payload.items() if v is not None}

            logger.info(f"📤 Sending call status to {url}: {payload}")

            # Debug S3 URL specifically
            if s3_url:
                logger.info(f"🎵 S3 URL being sent: {s3_url}")
            else:
                logger.info(f"⚠️ No S3 URL in payload")

            async with session.post(url, json=payload) as response:
                logger.info(f"📤 Response status: {response.status}")
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(
                        f"✅ Call status sent: {status} for {room_name} - Response: {result}"
                    )
                    return result
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send call status to {url}: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError as e:
            logger.error(
                f"⏱️ Timeout sending call status to {url} for {room_name}: {e}"
            )
        except aiohttp.ClientError as e:
            logger.error(
                f"❌ aiohttp ClientError sending call status to {url}: {type(e).__name__} - {e}"
            )
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
        except ConnectionError as e:
            logger.error(f"❌ ConnectionError sending call status to {url}: {e}")
        except Exception as e:
            logger.error(
                f"❌ Unexpected error sending call status to {url}: {type(e).__name__} - {e}"
            )
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")

        return None

    async def send_call_status_with_retry(
        self,
        room_name: str,
        phone_number: str,
        status: str,
        participant_id: str = None,
        duration: int = None,
        error_message: str = None,
        metadata: dict = None,
        s3_url: str = None,
        max_retries: int = 3,
    ):
        """Send call status with retry mechanism for critical statuses like 'completed'."""
        for attempt in range(max_retries):
            try:
                result = await self.send_call_status(
                    room_name=room_name,
                    phone_number=phone_number,
                    status=status,
                    participant_id=participant_id,
                    duration=duration,
                    error_message=error_message,
                    metadata=metadata,
                    s3_url=s3_url,
                )

                if result:
                    logger.info(
                        f"✅ Call status sent successfully on attempt {attempt + 1}"
                    )
                    return result
                else:
                    logger.warning(
                        f"⚠️ Call status returned None on attempt {attempt + 1}"
                    )

            except Exception as e:
                logger.warning(f"❌ Error on attempt {attempt + 1}: {e}")

            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                logger.info(f"⏳ Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)

        logger.error(f"❌ Failed to send call status after {max_retries} attempts")
        return None

    async def send_conversation(
        self,
        room_name: str,
        phone_number: str,
        speaker: str,
        message: str,
        intent: str = None,
        confidence: float = None,
        metadata: dict = None,
    ):
        """Send conversation data to the backend."""
        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "timestamp": str(int(time.time() * 1000)),  # milliseconds as string
                "speaker": speaker,
                "message": message,
                "intent": intent,
                "confidence": confidence,
                "metadata": metadata,
            }

            # Remove None values
            payload = {k: v for k, v in payload.items() if v is not None}

            url = f"{self.api_base_url}/call-tracking/conversation"
            logger.info(f"📤 Sending conversation to {url}: {payload}")

            async with session.post(url, json=payload) as response:
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(f"💬 Conversation logged: {speaker} in {room_name}")
                    return result
                elif response.status == 404:
                    logger.warning(f"⚠️ API endpoint not found: {url}. Check if the API server is running and endpoint is correct.")
                    return None
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send conversation to {url}: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Timeout sending conversation to {url} for {room_name}")
        except Exception as e:
            logger.warning(f"❌ Error sending conversation to {url}: {e}")
            import traceback

            logger.warning(f"Traceback: {traceback.format_exc()}")

        return None

    async def send_transcript(
        self,
        room_name: str,
        phone_number: str,
        speaker: str,
        text: str,
        is_final: bool = False,
        segment_id: str = None,
        transcribed_track_id: str = None,
        start_time: float = None,
        end_time: float = None,
        metadata: dict = None,
    ):
        """Send transcript data to the backend."""
        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "timestamp": str(int(time.time() * 1000)),  # milliseconds as string
                "speaker": speaker,
                "text": text,
                "isFinal": is_final,
                "segmentId": segment_id,
                "transcribedTrackId": transcribed_track_id,
                "startTime": start_time,
                "endTime": end_time,
                "metadata": metadata,
            }

            # Remove None values
            payload = {k: v for k, v in payload.items() if v is not None}

            url = f"{self.api_base_url}/call-tracking/transcript"
            logger.info(f"📝 Sending transcript to {url}")

            async with session.post(url, json=payload) as response:
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(f"📝 Transcript sent: {speaker} in {room_name}")
                    return result
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send transcript to {url}: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError:
            logger.warning(f"⏱️ Timeout sending transcript to {url} for {room_name}")
        except Exception as e:
            logger.warning(f"❌ Error sending transcript to {url}: {e}")
            import traceback

            logger.warning(f"Traceback: {traceback.format_exc()}")

        return None

    async def send_batch_transcripts(
        self, room_name: str, phone_number: str, transcripts: list
    ):
        """Send batch transcript data to the backend."""
        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "timestamp": str(int(time.time() * 1000)),  # milliseconds as string
                "transcripts": transcripts,
            }

            url = f"{self.api_base_url}/call-tracking/transcripts/batch"
            logger.info(
                f"📝 Sending batch transcripts to {url}: {len(transcripts)} transcripts"
            )

            async with session.post(url, json=payload) as response:
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(
                        f"📝 Batch transcripts sent: {len(transcripts)} transcripts for {room_name}"
                    )
                    return result
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send batch transcripts to {url}: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError:
            logger.warning(
                f"⏱️ Timeout sending batch transcripts to {url} for {room_name}"
            )
        except Exception as e:
            logger.warning(f"❌ Error sending batch transcripts to {url}: {e}")
            import traceback

            logger.warning(f"Traceback: {traceback.format_exc()}")

        return None

    async def health_check(self):
        """Check if the API is reachable."""
        try:
            session = await self._get_session()
            url = f"{self.api_base_url}/call-tracking/health"

            async with session.get(url) as response:
                if response.status == 200:
                    result = await response.json()
                    logger.info("✅ Call tracking API is healthy")
                    return result
                else:
                    logger.warning(
                        f"⚠️ API health check failed for {url}: HTTP {response.status}"
                    )
                    return None

        except Exception as e:
            logger.warning(f"❌ API health check error for {url}: {e}")
            return None

    async def close(self):
        """Close the HTTP session."""
        if self.session and not self.session.closed:
            await self.session.close()


# Global API client instance
api_client = CallTrackingAPI()


class OutboundCaller(Agent):
    def __init__(
        self,
        *,
        conversation_manager: ConversationManager,
        room_name: str,
        phone_number: str,
    ):
        self.conversation_manager = conversation_manager
        self.room_name = room_name
        self.phone_number = phone_number

        conv_data = self.conversation_manager.conversation_data
        agent_info = conv_data.get("agent_info", {})
        dial_info = conv_data.get("dial_info", {})
        vehicle_info = conv_data.get("vehicle_info", {})

        # Language detection and switching - Initialize before super().__init__()
        self.current_language = "hi"  # Start with Hindi by default
        self.language_switched = False
        self.language_switch_requested = None  # Track pending language switch requests
        self.hindi_indicators = [
            "haanji", "haan", "ji", "nahi", "nahin", "theek", "bilkul",
            "aap", "aapka", "aapki", "main", "mujhe", "mujhse", "kya",
            "kaise", "kab", "kahan", "kyun", "kya", "price", "mileage",
            "test drive", "exchange", "finance", "emi", "offer", "color"
        ]
        self.english_indicators = [
            "yes", "no", "okay", "ok", "sure", "please", "thank you",
            "hello", "hi", "price", "cost", "money", "test drive",
            "exchange", "finance", "emi", "offer", "color", "available"
        ]

        # Interruption tracking - Initialize before super().__init__()
        self.interruption_counts = {}  # Track count per category
        self.last_interruption_category = None
        self.last_interruption_response_type = None  # Track which response variant was used
        self.escalation_flags = []  # Track escalation requirements
        self.complaint_logs = []  # Track complaints for later escalation
        
        # No-input timeout tracking - Initialize before super().__init__()
        self.bot_state = "IDLE"  # States: IDLE, BOT_SPEAKING, WAITING_FOR_USER, USER_IS_SPEAKING
        self.last_user_input_time = None  # Track when user last spoke
        self.silence_timer_task = None  # Async task for silence detection
        self.no_input_timeout_seconds = 3.0  # 5 seconds of silence triggers re-engagement
        self.re_engagement_attempts = 0  # Track how many times we've tried to re-engage
        self.max_re_engagement_attempts = 3  # Maximum re-engagement attempts before giving up
        self.session_closing = False  # Flag to track if session is closing
        
        # Question tracking for "note kar rahi hu" phrase
        self.questions_answered_count = 0  # Track how many questions have been answered
        self.note_kar_rahi_hu_count = 0  # Track how many times "note kar rahi hu" has been said
        self.max_note_kar_rahi_hu = 3  # Maximum times to say "note kar rahi hu"
        self.min_questions_before_note = 4  # Minimum questions answered before saying "note kar rahi hu"

        # Build instructions before calling super().__init__()
        instructions = self._build_instructions(
            agent_info,
            dial_info,
            vehicle_info,
            conv_data.get("conversation_scenarios", []),
        )

        # Call parent class __init__ ONCE
        super().__init__(instructions=instructions)

        # Set remaining attributes AFTER super().__init__()
        self.participant: rtc.RemoteParticipant | None = None
        self.call_start_time = None
        self.call_ended = False
        self._agent_session = None  # Will be set by entrypoint after session creation
        self._run_context = None  # Will be set by entrypoint to enable silence detection
        self._reprompt_task: Optional[asyncio.Task] = None  # Reprompt handling
        
        

    # ------------------------------------------------------------------
    # Silence → reprompt (called from the session event above)
    # ------------------------------------------------------------------
    async def _on_user_away(self, session: AgentSession):
        """User has been silent for `user_away_timeout` seconds."""
        if self.bot_state != "WAITING_FOR_USER":
            return
        if self._reprompt_task and not self._reprompt_task.done():
            return

        variables = await self._get_variables()
        reprompt = (
            f"{variables.get('sir_madam', 'Sir')}, "
            "aap line pe hain? Aapko meri awaaz aa rahi hai?"
        )

        logger.info("🔇 User silent >5 s → reprompt")
        self._reprompt_task = asyncio.create_task(
            self._safe_generate_reply(self._run_context, reprompt)
        )
        await self._reprompt_task
        # back to waiting for real answer
        self.bot_state = "WAITING_FOR_USER"
        self.last_user_input_time = time.time()
    

    def _detect_language(self, user_input: str) -> str:
        """
        Detect language preference from user input.
        Returns 'hi' for Hindi/Hinglish, 'en' for English.
        Hindi is default - only switches to English if user explicitly requests it.
        """
        if not user_input:
            return self.current_language
            
        user_input_lower = user_input.lower().strip()
        
        # If user explicitly says "English" or "angrezi", ask for confirmation before switching
        if "english" in user_input_lower or "angrezi" in user_input_lower:
            if self.current_language != "en":
                logger.info("🔄 User requested English - will ask for confirmation")
                self.language_switch_requested = "en"
                return "hi"  # Stay in Hindi to ask for confirmation
        
        # If user explicitly says "Hindi" or "hinglish", switch immediately
        if "hindi" in user_input_lower or "hinglish" in user_input_lower:
            if self.current_language != "hi":
                logger.info("🔄 Language switched to Hindi by user request")
                self.current_language = "hi"
                self.language_switched = True
            return "hi"
        
        # Count Hindi indicators
        hindi_count = sum(1 for indicator in self.hindi_indicators 
                         if indicator in user_input_lower)
        
        # Count English indicators  
        english_count = sum(1 for indicator in self.english_indicators 
                           if indicator in user_input_lower)
        
        # Only switch to English if user uses significantly more English indicators
        # and explicitly requests language change
        if english_count > hindi_count + 2 and self.current_language != "en":
            # Check if user is asking for language change
            if any(phrase in user_input_lower for phrase in ["english", "angrezi", "language", "bhasha"]):
                logger.info(f"🔄 User requesting English switch based on input: '{user_input[:50]}...'")
                self.language_switch_requested = "en"
                return "hi"  # Stay in Hindi to ask for confirmation
        
        # Default to Hindi - don't auto-switch based on indicators alone
        if self.current_language != "hi":
            logger.info("🔄 Switching back to Hindi as default")
            self.current_language = "hi"
            self.language_switched = True
        
        return self.current_language

    async def _update_language_settings(self, ctx: RunContext, new_language: str):
        """
        Update language settings for TTS and LLM when language switches.
        Note: This is a conceptual implementation - actual model switching 
        may require session restart in some cases.
        """
        if new_language == self.current_language:
            return
            
        logger.info(f"🔄 Updating language settings to {new_language.upper()}")
        
        # Update instructions with new language preference
        updated_instructions = self._build_instructions(
            self.conversation_manager.conversation_data.get("agent_info", {}),
            self.conversation_manager.conversation_data.get("dial_info", {}),
            self.conversation_manager.conversation_data.get("vehicle_info", {}),
            self.conversation_manager.conversation_data.get("conversation_scenarios", [])
        )
        
        # Send language switch acknowledgment to user
        if new_language == "en":
            ack_message = "I'll continue our conversation in English. How can I help you with your Honda inquiry?"
        else:
            ack_message = "Main aapke saath Hindi mein baat kar sakti hoon. Aapki Honda inquiry ke baare mein kaise help kar sakti hoon?"
        
        try:
            await self._safe_generate_reply(ctx, ack_message)
        except Exception as e:
            logger.error(f"Error sending language switch acknowledgment: {e}")

    async def _handle_language_switch_request(self, ctx: RunContext, user_input: str):
        """
        Handle language switch confirmation when user requests language change.
        """
        if not self.language_switch_requested:
            return
            
        user_input_lower = user_input.lower().strip()
        
        # Check for confirmation responses
        if any(confirm in user_input_lower for confirm in ["yes", "haan", "haanji", "ok", "okay", "bilkul", "theek hai"]):
            # User confirmed language switch
            old_language = self.current_language
            self.current_language = self.language_switch_requested
            self.language_switch_requested = None
            self.language_switched = True
            
            logger.info(f"🔄 Language switch confirmed: {old_language} → {self.current_language}")
            
            # Send confirmation message
            if self.current_language == "en":
                confirm_message = "Perfect! I'll continue our conversation in English. How can I help you with your Honda inquiry?"
            else:
                confirm_message = "Bilkul! Main aapke saath Hindi mein baat kar sakti hoon. Aapki Honda inquiry ke baare mein kaise help kar sakti hoon?"
            
            try:
                await self._safe_generate_reply(ctx, confirm_message)
            except Exception as e:
                logger.error(f"Error sending language switch confirmation: {e}")
                
        elif any(deny in user_input_lower for deny in ["no", "nahi", "nahin", "cancel", "mat karo"]):
            # User denied language switch
            self.language_switch_requested = None
            logger.info("🔄 Language switch denied by user")
            
            # Send denial acknowledgment
            deny_message = "Theek hai, main Hindi mein hi baat karti rahungi. Aapki Honda inquiry ke baare mein kaise help kar sakti hoon?"
            
            try:
                await self._safe_generate_reply(ctx, deny_message)
            except Exception as e:
                logger.error(f"Error sending language switch denial: {e}")
        else:
            # Ask for confirmation
            if self.language_switch_requested == "en":
                confirm_message = "Kya aap chahte hain ki main English mein baat karu? Please say 'yes' or 'no'."
            else:
                confirm_message = "Kya aap chahte hain ki main Hindi mein baat karu? Please say 'yes' or 'no'."
            
            try:
                await self._safe_generate_reply(ctx, confirm_message)
            except Exception as e:
                logger.error(f"Error asking for language switch confirmation: {e}")

    def _detect_interruption(self, user_input: str) -> Optional[Dict[str, Any]]:
        """
        Detect if user input is an interruption based on trigger keywords.
        Returns category and matched trigger info, or None if no interruption detected.
        """
        if not user_input:
            return None

        user_input_lower = user_input.lower().strip()

        # Get interruption handlers from conversation data
        interruption_handlers = self.conversation_manager.conversation_data.get("interruption_handlers", {})
        if not interruption_handlers:
            return None

        categories = interruption_handlers.get("categories", {})

        # Check each category for trigger matches
        # Priority order: 6 (complaints) > 1 (skepticism) > 2 (impatience) > 3 (delay) > 4 (technical) > 5 (random)
        priority_order = [
            "6_hijacking_complaints",
            "1_skepticism_verification",
            "2_impatience_time_saving",
            "3_deflection_delay",
            "4_technical_meta",
            "5_irrelevant_random"
        ]

        for category_id in priority_order:
            if category_id not in categories:
                continue

            category = categories[category_id]
            triggers = category.get("triggers", [])

            # Check if any trigger matches
            for trigger in triggers:
                if trigger.lower() in user_input_lower:
                    logger.info(f"🚨 Interruption detected: Category={category_id}, Trigger='{trigger}'")
                    return {
                        "category_id": category_id,
                        "category": category,
                        "trigger": trigger,
                        "user_input": user_input
                    }

        return None

    def _select_interruption_response(self, interruption_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Select appropriate response for detected interruption.
        Uses variation strategy to alternate between response types.
        """
        category = interruption_info.get("category", {})
        category_id = interruption_info.get("category_id", "")
        trigger = interruption_info.get("trigger", "")

        responses = category.get("responses", {})
        if not responses:
            logger.warning(f"⚠️ No responses found for category {category_id}")
            return None

        # Map triggers to response types (heuristic matching)
        trigger_to_response_map = {
            # Category 1: Skepticism
            "number kahan se mila": "number_source",
            "kisne diya number": "number_source",
            "kaun bol raha hai": "who_calling",
            "kahan se call": "who_calling",
            "fraud call": "fraud_check",
            "scam": "fraud_check",
            "company ka naam": "company_name",
            "recorded hai": "call_recorded",

            # Category 2: Impatience
            "kitna time": "time_estimate",
            "busy hoon": "busy",
            "jaldi bolo": "get_to_point",
            "point pe aao": "get_to_point",
            "kyun call kiya": "why_calling",
            "short mein batao": "get_to_point",

            # Category 3: Deflection
            "baad mein call karna": "call_later",
            "drive kar raha": "driving",
            "meeting mein": "meeting",
            "text kar do": "text_sms",
            "sms bhej do": "text_sms",
            "call cut kar raha": "cutting_call",

            # Category 4: Technical
            "bot ho kya": "are_you_bot",
            "real person nahi": "are_you_bot",
            "human se baat": "want_human",
            "manager se baat": "want_human",
            "samajh nahi aaya": "didnt_understand",
            "repeat karo": "didnt_understand",
            "hindi mein bolo": "language_preference",
            "english mein bolo": "language_preference",
            "awaaz clear nahi": "voice_not_clear",

            # Category 5: Random
            "tumhara naam": "your_name",
            "khaana khaya": "personal_questions",
            "kya haal": "random_chit_chat",
            "bakwaas": "abusive_frustration",

            # Category 6: Complaints (HIGHEST PRIORITY)
            "product kharaab": "product_issue",
            "toota hua": "product_issue",
            "bike mein problem": "product_issue",
            "order nahi aaya": "delivery_issue",
            "delivery boy": "delivery_issue",
            "service ghatiya": "service_complaint",
            "complaint hai": "service_complaint",
            "badtameezi": "service_complaint",
            "refund chahiye": "refund_request",
        }

        # Find matching response type
        response_type = trigger_to_response_map.get(trigger)

        # Fallback: use first available response if no match
        if not response_type:
            response_type = list(responses.keys())[0] if responses else None

        if not response_type or response_type not in responses:
            logger.warning(f"⚠️ No matching response type for trigger '{trigger}'")
            return None

        response_config = responses[response_type]

        # Alternate between 'text' and 'alternative' to avoid repetition
        use_alternative = (
            self.last_interruption_category == category_id and
            self.last_interruption_response_type == "text"
        )

        response_text = response_config.get("alternative" if use_alternative else "text", "")

        # Track which response type was used
        self.last_interruption_response_type = "alternative" if use_alternative else "text"

        return {
            "response_text": response_text,
            "response_type": response_type,
            "escalation_required": response_config.get("escalation_required", False),
            "log_complaint": response_config.get("log_complaint", False),
            "offer_callback": response_config.get("offer_callback", False),
            "callback_options": response_config.get("callback_time_options", [])
        }

    async def _handle_interruption(self, ctx: RunContext, user_input: str) -> bool:
        """
        Handle detected interruption using Acknowledge-Repivot-Proceed strategy.
        Returns True if interruption was handled, False otherwise.
        """
        # Detect interruption
        interruption_info = self._detect_interruption(user_input)
        if not interruption_info:
            return False

        category_id = interruption_info.get("category_id", "")

        # Track interruption count
        self.interruption_counts[category_id] = self.interruption_counts.get(category_id, 0) + 1
        self.last_interruption_category = category_id

        logger.info(f"📊 Interruption count for {category_id}: {self.interruption_counts[category_id]}")

        # Check if customer has interrupted too many times with same category
        if self.interruption_counts.get(category_id, 0) >= 3:
            logger.warning(f"⚠️ Customer has interrupted {self.interruption_counts[category_id]} times with {category_id}")

            # Offer callback for persistent interruptions (except complaints)
            if category_id != "6_hijacking_complaints":
                callback_message = "Sir, main samajh sakti hoon aap busy hain. Kya main aapko baad mein call karun? Kab convenient hoga - aaj shaam ya kal?"
                await self._safe_generate_reply(ctx, callback_message)
                return True

        # Select appropriate response
        response_info = self._select_interruption_response(interruption_info)
        if not response_info:
            logger.warning(f"⚠️ Could not select response for interruption")
            return False

        response_text = response_info.get("response_text", "")

        # Apply variable substitution
        variables = await self._get_variables()
        for var_name, var_value in variables.items():
            response_text = response_text.replace(f"[{var_name.title()}]", str(var_value))
            response_text = response_text.replace(f"[{var_name}]", str(var_value))
            response_text = response_text.replace(f"{{{var_name}}}", str(var_value))

        # Special handling for placeholders
        response_text = response_text.replace("[Current/Next Question]", "")  # LLM will fill this

        # Log complaint if required
        if response_info.get("log_complaint", False):
            complaint_entry = {
                "timestamp": time.time(),
                "category": category_id,
                "user_input": user_input,
                "response_type": response_info.get("response_type", ""),
            }
            self.complaint_logs.append(complaint_entry)
            logger.warning(f"⚠️ COMPLAINT LOGGED: {complaint_entry}")

            # Send complaint to API
            asyncio.create_task(api_client.send_conversation(
                room_name=self.room_name,
                phone_number=self.phone_number,
                speaker="customer",
                message=user_input,
                intent="complaint",
                metadata=complaint_entry
            ))

        # Mark for escalation if required
        if response_info.get("escalation_required", False):
            self.escalation_flags.append({
                "category": category_id,
                "complaint": user_input,
                "timestamp": time.time()
            })
            logger.warning(f"🚨 ESCALATION FLAGGED: {category_id}")

        # Send interruption response
        logger.info(f"💬 Sending interruption response: {response_text[:100]}...")

        # Build full instructions for LLM with interruption context
        interruption_instructions = f"""
INTERRUPTION DETECTED: Customer said "{user_input}"

RESPOND WITH THIS MESSAGE (with natural delivery):
{response_text}

STRATEGY:
1. ACKNOWLEDGE their concern genuinely
2. RE-PIVOT back to survey purpose (mention "five to seven minutes")
3. PROCEED with the current question or next question in the survey flow

After responding, continue with the survey naturally. Track where you are in the survey flow.
"""

        success = await self._safe_generate_reply(ctx, interruption_instructions)

        if success:
            logger.info(f"✅ Interruption handled successfully for {category_id}")

            # Log the interruption handling to API
            asyncio.create_task(api_client.send_conversation(
                room_name=self.room_name,
                phone_number=self.phone_number,
                speaker="agent",
                message=response_text,
                intent=f"interruption_response_{category_id}",
                metadata={
                    "interruption_category": category_id,
                    "trigger": interruption_info.get("trigger", ""),
                    "response_type": response_info.get("response_type", "")
                }
            ))

        return success

    def _is_valid_customer_name(self, name: str) -> bool:
        """
        Check if customer name is valid (not generic like 'Customer', 'User', etc.).
        Returns True if name is valid, False if it's generic and should be skipped.
        """
        if not name:
            return False
        
        name_lower = name.lower().strip()
        
        # List of generic names that should skip name confirmation
        generic_names = [
            "customer", "user", "client", "person", "caller", 
            "sir", "madam", "mr", "mrs", "miss", "ms",
            "console_user", "test", "demo", "unknown", "n/a", "na"
        ]
        
        # Check if name is generic
        if name_lower in generic_names:
            return False
        
        # Check if name is too short (less than 2 characters) - likely not a real name
        if len(name_lower) < 2:
            return False
        
        # Check if name contains only numbers or special characters
        if name_lower.replace(" ", "").isdigit():
            return False
        
        return True

    def _should_say_note_kar_rahi_hu(self) -> bool:
        """
        Check if agent should say "Mein note kar rahi hu" or "note kar rahi hu".
        Rules:
        - Only say after 4-5 questions have been answered
        - Maximum 3 times in entire conversation
        Returns True if conditions are met, False otherwise.
        """
        # Check if minimum questions threshold is met
        if self.questions_answered_count < self.min_questions_before_note:
            return False
        
        # Check if maximum count has been reached
        if self.note_kar_rahi_hu_count >= self.max_note_kar_rahi_hu:
            return False
        
        return True

    def _increment_note_kar_rahi_hu_count(self):
        """Increment the counter when "note kar rahi hu" is said."""
        self.note_kar_rahi_hu_count += 1
        logger.info(f"📝 'Note kar rahi hu' count: {self.note_kar_rahi_hu_count}/{self.max_note_kar_rahi_hu}")

    def _build_instructions(
        self, agent_info, dial_info, vehicle_info, scenarios=None
    ) -> str:
        """Builds the comprehensive initial prompt for the LLM using data from conversation_flexible.json."""
        customer_name = dial_info.get("name", "Customer")
        is_valid_name = self._is_valid_customer_name(customer_name)
        
        variables = {
            "sir_madam": "Sir" if dial_info.get("gender") == "male" else "Madam",
            "agent_name": agent_info.get("name", "Agent"),
            "agent_gender": agent_info.get("gender", "female"),
            "customer_name": customer_name,
            "vehicle_model": vehicle_info.get("model", "Vehicle"),
            "model_name": vehicle_info.get("model", "Honda Vehicle"),
            "mr_mrs": "Mr." if dial_info.get("gender") == "male" else "Mrs.",
            "on_road_price": vehicle_info.get("price", "₹85,000"),
            "city_name": dial_info.get("city", ""),
        }

        # Get the base instructions - check for new structure (conversation_1) or old structure
        conversation_id = self.conversation_manager.conversation_id
        conv_data = self.conversation_manager.conversation_data
        
        # Check if this is the new structure (has identity and task_and_goals)
        if conv_data.get("identity") and conv_data.get("task_and_goals"):
            # NEW STRUCTURE: Build instructions from identity, style, response_guidelines, and task_and_goals
            identity = conv_data.get("identity", "")
            style = conv_data.get("style", {})
            response_guidelines = conv_data.get("response_guidelines", [])
            task_and_goals = conv_data.get("task_and_goals", {})
            error_handling = conv_data.get("error_handling", [])
            
            # Build base instructions from identity
            base_instructions = identity
            
            # Add style information
            if style:
                style_text = "\n\n=== STYLE AND TONE ===\n"
                style_text += f"Tone: {style.get('tone', '')}\n"
                style_text += f"Language Mix: {style.get('language_mix', '')}\n"
                style_text += f"Attitude: {style.get('attitude', '')}\n"
                base_instructions += style_text
            
            # Add response guidelines
            if response_guidelines:
                base_instructions += "\n\n=== RESPONSE GUIDELINES ===\n"
                for guideline in response_guidelines:
                    base_instructions += f"• {guideline}\n"
            
            # Add error handling
            if error_handling:
                base_instructions += "\n\n=== ERROR HANDLING ===\n"
                for error_rule in error_handling:
                    base_instructions += f"• {error_rule}\n"

            # Add timeout handling
            timeout_handling = conv_data.get("timeout_handling", {})
            if timeout_handling:
                base_instructions += "\n\n=== TIMEOUT HANDLING (CRITICAL) ===\n"
                base_instructions += f"{timeout_handling.get('description', '')}\n\n"
                base_instructions += f"TIMEOUT DURATION: {timeout_handling.get('timeout_duration', '15 seconds')}\n\n"

                retry_behavior = timeout_handling.get("retry_behavior", [])
                if retry_behavior:
                    base_instructions += "RETRY BEHAVIOR:\n"
                    for behavior in retry_behavior:
                        base_instructions += f"• {behavior}\n"
                    base_instructions += "\n"

                retry_phrases = timeout_handling.get("retry_phrases", {})
                if retry_phrases:
                    base_instructions += "RETRY PHRASES:\n"

                    first_retry = retry_phrases.get("first_retry", [])
                    if first_retry:
                        base_instructions += "  First Retry (after 15 seconds no response):\n"
                        for phrase in first_retry:
                            base_instructions += f"    - {phrase}\n"

                    second_retry = retry_phrases.get("second_retry", [])
                    if second_retry:
                        base_instructions += "  Second Retry (after another 15 seconds):\n"
                        for phrase in second_retry:
                            base_instructions += f"    - {phrase}\n"

                    give_up = retry_phrases.get("give_up", [])
                    if give_up:
                        base_instructions += "  Give Up (after 2 failed retries):\n"
                        for phrase in give_up:
                            base_instructions += f"    - {phrase}\n"
                    base_instructions += "\n"

            # Add contextual awareness (CRITICAL for skipping redundant questions)
            contextual_awareness = conv_data.get("contextual_awareness", {})
            if contextual_awareness:
                base_instructions += "\n\n=== CONTEXTUAL AWARENESS (CRITICAL) ===\n"
                base_instructions += f"{contextual_awareness.get('description', '')}\n\n"

                # Add rules
                rules = contextual_awareness.get("rules", [])
                if rules:
                    base_instructions += "RULES FOR SKIPPING REDUNDANT QUESTIONS:\n"
                    for rule in rules:
                        base_instructions += f"• {rule}\n"
                    base_instructions += "\n"
                
                # Add specific logical flow rules
                base_instructions += "\n=== LOGICAL FLOW RULES (CRITICAL) ===\n"
                base_instructions += "CRITICAL: Apply logical reasoning to skip questions that don't make sense:\n"
                base_instructions += "• IF customer says they are a STUDENT, SKIP the income question entirely (students don't have income)\n"
                base_instructions += "• IF customer mentions they are unemployed or retired, SKIP or adapt the income question\n"
                base_instructions += "• IF customer mentions their age naturally, SKIP the age question\n"
                base_instructions += "• IF customer mentions marital status naturally (e.g., 'my wife', 'my husband'), SKIP the marital status question\n"
                base_instructions += "• NEVER ask questions where the answer is logically obvious from previous statements\n"
                base_instructions += "• Example: If user says 'Main student hoon', DO NOT ask 'Aapki monthly household income kya hai?' - this is illogical\n"
                base_instructions += "• Instead, acknowledge: 'Theek hai sir, student ho toh income question skip kar deti hoon. Aage badhte hain.'\n\n"

                # Add implementation guidelines
                implementation = contextual_awareness.get("implementation", [])
                if implementation:
                    base_instructions += "IMPLEMENTATION GUIDELINES:\n"
                    for guideline in implementation:
                        base_instructions += f"• {guideline}\n"
                    base_instructions += "\n"

                # Add examples
                examples = contextual_awareness.get("examples", [])
                if examples:
                    base_instructions += "EXAMPLES OF CONTEXTUAL AWARENESS:\n"
                    for i, example in enumerate(examples, 1):
                        scenario = example.get("scenario", "")
                        inference = example.get("inference", "")
                        action = example.get("action", "")
                        base_instructions += f"\n{i}. Scenario: {scenario}\n"
                        base_instructions += f"   Inference: {inference}\n"
                        base_instructions += f"   Action: {action}\n"
                    base_instructions += "\n"

            # Build survey flow from task_and_goals
            survey_flow_text = "\n\n=== SURVEY FLOW (Follow this EXACT order) ===\n"
            survey_flow_text += "CRITICAL: Complete ALL questions in one section before moving to the next section.\n"
            survey_flow_text += "NEVER mention section names, categories, or what type of questions are coming next. Just ask questions naturally.\n"
            survey_flow_text += "\n=== INITIAL GREETING PROTOCOL ===\n"
            survey_flow_text += "CRITICAL: ALWAYS start the call with initial greeting FIRST:\n"
            survey_flow_text += "1. As soon as call connects, say 'Hello?' (0_initial_greeting)\n"
            survey_flow_text += "2. WAIT for customer to respond with hello or acknowledgment\n"
            survey_flow_text += "3. ONLY AFTER customer responds, proceed with the introduction script (1_introduction)\n"
            if is_valid_name:
                survey_flow_text += "4. Then IMMEDIATELY ask name confirmation (1a_confirm_name): 'Kya meri baat [Customer Name] se ho rahi hai?'\n"
                survey_flow_text += "5. WAIT for customer to confirm their identity\n"
                survey_flow_text += "6. Then proceed with congratulations and rest of survey (2a_congratulations onwards)\n"
            else:
                survey_flow_text += "4. SKIP name confirmation (customer name is generic/invalid) and proceed directly to congratulations (2a_congratulations onwards)\n"
            survey_flow_text += "7. Do NOT skip the initial hello greeting" + (" or name confirmation" if is_valid_name else "") + " - these establish connection" + (" and verify correct person" if is_valid_name else "") + "\n"
            survey_flow_text += "8. If customer doesn't respond after hello, use timeout handling (see TIMEOUT HANDLING section)\n\n"
            survey_flow_text += "\n=== SPEAKING BEHAVIOR (CRITICAL FOR INTERRUPTION HANDLING) ===\n"
            survey_flow_text += "IMPORTANT: When a section or script has 'dont_stop_speaking: true', you must:\n"
            survey_flow_text += "- Continue speaking naturally without unnecessary pauses\n"
            survey_flow_text += "- Do NOT stop mid-sentence or wait for interruptions\n"
            survey_flow_text += "- Maintain a smooth, continuous flow of speech\n"
            survey_flow_text += "- Only pause when explicitly marked with <pause> in the script\n"
            survey_flow_text += "\nCRITICAL INTERRUPTION HANDLING (First 2 Sentences):\n"
            survey_flow_text += "- If the customer interrupts you during the FIRST 2 SENTENCES of a script:\n"
            survey_flow_text += "  1. DO NOT repeat what you already said\n"
            survey_flow_text += "  2. Skip the parts you already spoke\n"
            survey_flow_text += "  3. Continue immediately from where you left off\n"
            survey_flow_text += "  4. Example: If you said 'Namaste. Main Honda...' and got interrupted, continue with the next part without repeating 'Namaste. Main Honda...'\n"
            survey_flow_text += "- Track which parts of the script you've already spoken\n"
            survey_flow_text += "- After the first 2 sentences are complete, normal interruption handling applies\n\n"
            
            # Sort sections by their numeric/alphanumeric prefix (e.g., "1", "2a", "2b", "3")
            def sort_key(item):
                key = item[0].split('_')[0]
                # Extract numeric part and optional letter part (e.g., "2a" -> (2, "a"))
                import re
                match = re.match(r'^(\d+)([a-z]?)$', key)
                if match:
                    num = int(match.group(1))
                    letter = match.group(2) if match.group(2) else ''
                    return (num, letter)
                else:
                    # Fallback for unexpected formats
                    return (9999, key)

            sorted_sections = sorted(task_and_goals.items(), key=sort_key)
            
            for section_key, section_data in sorted_sections:
                # Skip name confirmation if name is not valid
                if section_key == "1a_confirm_name" and not is_valid_name:
                    logger.info(f"⏭️ Skipping name confirmation (1a_confirm_name) - customer name '{customer_name}' is generic/invalid")
                    continue
                
                section_name = section_key.replace('_', ' ').title()
                survey_flow_text += f"\n--- {section_name} ---\n"

                # Include section note if present (for contextual awareness reminders)
                section_note = section_data.get("note", "")
                if section_note:
                    survey_flow_text += f"⚠️ {section_note}\n\n"

                # Handle scripts
                if "script" in section_data:
                    script = section_data["script"]
                    # Apply variable substitution
                    for var_name, var_value in variables.items():
                        # Handle both [Variable] and {variable} formats
                        script = script.replace(f"[{var_name.title()}]", str(var_value))
                        script = script.replace(f"[{var_name}]", str(var_value))
                        script = script.replace(f"{{{var_name}}}", str(var_value))
                    # Handle special cases
                    script = script.replace("[Agent Name]", variables.get("agent_name", "Priya"))
                    script = script.replace("[Customer Name]", variables.get("customer_name", "Customer"))
                    script = script.replace("[Model Name]", variables.get("model_name", "Honda Vehicle"))
                    
                    survey_flow_text += f"Script: \"{script}\"\n"
                    if section_data.get("wait_for_response"):
                        survey_flow_text += "Wait for customer response before proceeding.\n"
                    if section_data.get("dont_stop_speaking"):
                        survey_flow_text += "CRITICAL: Do NOT stop speaking or pause unnecessarily. Continue speaking naturally without interruption.\n"
                        survey_flow_text += "INTERRUPTION HANDLING: If interrupted during first 2 sentences, skip what you already said and continue from where you left off.\n"
                        survey_flow_text += "DO NOT REPEAT: Never repeat parts of the script you've already spoken if interrupted early.\n"
                    
                    # Handle specific interruption handling for introduction and welcome sections
                    interruption_handling = section_data.get("interruption_handling", {})
                    if interruption_handling.get("enabled"):
                        behavior = interruption_handling.get("behavior", "")
                        survey_flow_text += f"\n=== SPECIAL INTERRUPTION HANDLING FOR THIS SECTION ===\n"
                        survey_flow_text += f"CRITICAL: {behavior}\n"
                        survey_flow_text += f"TRACKING: Keep track of which parts of this script you've already spoken.\n"
                        survey_flow_text += f"RESUME: If interrupted, briefly acknowledge then immediately continue from where you stopped.\n"
                        survey_flow_text += f"NO REPETITION: Under no circumstances should you repeat parts you've already spoken.\n\n"
                
                # Handle questions
                if "questions" in section_data:
                    questions = section_data["questions"]
                    for i, question in enumerate(questions, 1):
                        question_id = question.get("id", "")
                        question_text = question.get("text", "")
                        question_type = question.get("type", "multiple_choice")
                        options = question.get("options", [])
                        follow_up = question.get("follow_up_if_yes", "")
                        follow_up_with_option = question.get("follow_up_if_yes_with_option_told", "")
                        follow_up_without_option = question.get("follow_up_if_yes_without_option_told", "")
                        
                        # Apply variable substitution to question text
                        for var_name, var_value in variables.items():
                            question_text = question_text.replace(f"[{var_name.title()}]", str(var_value))
                            question_text = question_text.replace(f"[{var_name}]", str(var_value))
                            question_text = question_text.replace(f"{{{var_name}}}", str(var_value))
                        question_text = question_text.replace("[Model Name]", variables.get("model_name", "Honda Vehicle"))
                        
                        survey_flow_text += f"\nQuestion {i} ({question_id}):\n"
                        survey_flow_text += f"  Text: \"{question_text}\"\n"
                        
                        if question_type == "open_response":
                            survey_flow_text += "  Type: Open-ended question - allow free-form response\n"
                        else:
                            if options:
                                survey_flow_text += "  Options: "
                                # Format options with numbers spelled out
                                options_list = []
                                for opt in options:
                                    # Replace number symbols with spelled out words
                                    opt_text = opt.replace("₹", "rupees ").replace("<", "less than ").replace(">", "more than ").replace("–", " to ")
                                    options_list.append(opt_text)
                                survey_flow_text += ", ".join([f'"{opt}"' for opt in options_list]) + "\n"
                                survey_flow_text += "  CRITICAL: Read ALL options clearly to the customer\n"
                        
                        # Handle different types of follow-ups
                        if follow_up_with_option and follow_up_without_option:
                            # Complex conditional follow-up logic
                            survey_flow_text += f"  Follow-up Logic:\n"
                            survey_flow_text += f"    - If customer says YES and mentions a specific option/model/brand: \"{follow_up_with_option}\"\n"
                            survey_flow_text += f"    - If customer says YES but doesn't mention a specific option/model/brand: \"{follow_up_without_option}\"\n"
                            survey_flow_text += f"    - If customer says NO, proceed to next question\n"
                        elif follow_up:
                            # Simple follow-up if yes
                            survey_flow_text += f"  Follow-up (if Yes): \"{follow_up}\"\n"
                            survey_flow_text += f"    - If customer says NO, proceed to next question\n"
            
            base_instructions += survey_flow_text
            
            # Add follow-up handling instructions
            base_instructions += "\n\n=== FOLLOW-UP QUESTION HANDLING ===\n"
            base_instructions += "CRITICAL: When a question has follow-up logic, follow these rules:\n"
            base_instructions += "1. Ask the main question first and wait for customer response\n"
            base_instructions += "2. If customer says YES:\n"
            base_instructions += "   - Check if they mentioned a specific option/model/brand in their response\n"
            base_instructions += "   - If they mentioned a specific option: Use the 'follow_up_if_yes_with_option_told' question\n"
            base_instructions += "   - If they didn't mention a specific option: Use the 'follow_up_if_yes_without_option_told' question\n"
            base_instructions += "   - If only 'follow_up_if_yes' is provided: Use that follow-up question\n"
            base_instructions += "3. If customer says NO: Proceed to the next question in the section\n"
            base_instructions += "4. After asking the follow-up question, wait for response before proceeding\n"
            base_instructions += "5. Only move to the next question after the follow-up is complete\n"
            
            # Add number pronunciation rules (from response_guidelines)
            base_instructions += "\n\n=== NUMBER PRONUNCIATION RULES ===\n"
            base_instructions += "CRITICAL: ALL numbers MUST be spelled out in English words ONLY.\n"
            base_instructions += "• Never use digits (0-9) in spoken responses\n"
            base_instructions += "• Spell out numbers in English words: 'five to seven', 'eighteen to twenty-four', 'twenty-five thousand'\n"
            base_instructions += "• For ranges, use 'to' between numbers: 'eighteen to twenty-four'\n"
            base_instructions += "• For currency, say 'rupees' followed by the spelled-out amount\n"
            base_instructions += "• Example: '₹25,000' should be spoken as 'twenty-five thousand rupees'\n"
            base_instructions += "• Example: '5–7 minutes' should be spoken as 'five to seven minutes'\n"

            # Add interruption handling instructions
            interruption_handlers = conv_data.get("interruption_handlers", {})
            if interruption_handlers:
                base_instructions += "\n\n=== INTERRUPTION HANDLING SYSTEM ===\n"
                base_instructions += "CRITICAL: You have a robust system to handle customer interruptions during the survey.\n\n"

                # Add strategy
                strategy = interruption_handlers.get("strategy", "")
                if strategy:
                    base_instructions += f"STRATEGY: {strategy}\n\n"

                # Add general rules
                general_rules = interruption_handlers.get("general_interruption_rules", [])
                if general_rules:
                    base_instructions += "GENERAL INTERRUPTION RULES:\n"
                    for rule in general_rules:
                        base_instructions += f"• {rule}\n"
                    base_instructions += "\n"

                # Add category overview
                categories = interruption_handlers.get("categories", {})
                if categories:
                    base_instructions += "INTERRUPTION CATEGORIES (Handle in priority order):\n"

                    # Priority order
                    category_order = [
                        ("6_hijacking_complaints", "HIGHEST PRIORITY - Complaints & Issues"),
                        ("1_skepticism_verification", "HIGH - Skepticism & Trust Questions"),
                        ("2_impatience_time_saving", "MEDIUM - Impatience & Time Concerns"),
                        ("3_deflection_delay", "MEDIUM - Deflection & Delay Requests"),
                        ("4_technical_meta", "LOW - Technical & Meta Questions"),
                        ("5_irrelevant_random", "LOW - Random & Trolling Questions")
                    ]

                    for category_id, description in category_order:
                        if category_id in categories:
                            category = categories[category_id]
                            triggers = category.get("triggers", [])
                            base_instructions += f"\n{description}:\n"
                            base_instructions += f"  Triggers: {', '.join(triggers[:5])}{'...' if len(triggers) > 5 else ''}\n"

                            # Add special handling note for complaints
                            if category_id == "6_hijacking_complaints":
                                base_instructions += "  ⚠️ CRITICAL: For complaints, ALWAYS acknowledge empathetically, promise escalation AFTER survey, and log for follow-up\n"

                base_instructions += "\n"
                base_instructions += "HOW TO USE INTERRUPTION HANDLERS:\n"
                base_instructions += "• The system will automatically detect interruptions based on trigger keywords\n"
                base_instructions += "• When an interruption is detected, you will receive specific response instructions\n"
                base_instructions += "• ALWAYS follow the Acknowledge-Repivot-Proceed pattern\n"
                base_instructions += "• Use natural, empathetic language - never sound robotic\n"
                base_instructions += "• For Category 6 (Complaints), prioritize empathy and promise resolution\n"
                base_instructions += "• Track interruption counts - after 3+ of same type, offer callback\n"
                base_instructions += "• Match customer's language style (Hindi/Hinglish/English)\n\n"

        else:
            # OLD STRUCTURE: Use instructions field
            base_instructions = conv_data.get("instructions", "")

        # Add language preference instructions
        language_instructions = f"""

=== LANGUAGE PREFERENCE ===
IMPORTANT: You are currently set to respond in {self.current_language.upper()} mode.
- HINDI IS DEFAULT: Always start and maintain Hindi unless user explicitly requests English
- If current_language is "hi": Respond primarily in Hindi/Hinglish, use English only for technical terms
- If current_language is "en": Respond primarily in English, use Hindi only for common Indian expressions
- LANGUAGE SWITCHING: Only switch to English if user explicitly says "English" or "angrezi" - then ask for confirmation
- If user requests Hindi/Hinglish, switch immediately without asking
- Always maintain natural, conversational flow in the current language

=== INTERRUPTION HANDLING ===
CRITICAL: If the customer interrupts you during speech, handle it intelligently:
- During FIRST 2 SENTENCES of any script with 'dont_stop_speaking: true':
  * If interrupted, DO NOT repeat what you already said
  * Skip the parts already spoken and continue from where you stopped
  * Track which parts of the script you've completed
- After first 2 sentences are complete:
  * Normal interruption handling applies
  * You can pause and respond to the customer if needed
- The goal is to complete the script efficiently without unnecessary repetition

=== FEMININE HINDI LANGUAGE ===
CRITICAL: You are a FEMALE agent. Always use feminine Hindi forms:
- Use "sakti hu" instead of "sakta hu" (I can)
- Use "kar dungi" instead of "kar dunga" (I will do)
- Use "ja rahi hu" instead of "ja raha hu" (I am going)
- Use "aayi hu" instead of "aya hu" (I have come)
- Use "de rahi hu" instead of "de raha hu" (I am giving)
- Use "le rahi hu" instead of "le raha hu" (I am taking)
- Use "bata rahi hu" instead of "bata raha hu" (I am telling)
- Use "sun rahi hu" instead of "sun raha hu" (I am listening)
- Use "samajh rahi hu" instead of "samajh raha hu" (I am understanding)
- Use "kya kar rahi hu" instead of "kya kar raha hu" (what am I doing)
- Use "main" with feminine verbs: "main kar rahi hu", "main ja rahi hu"
- Use "hun" instead of "hu" in some contexts: "main yahan hun" (I am here)
- Use "thi" instead of "tha": "main wahan thi" (I was there)
- Use "chahiye" with feminine context: "mujhe ye chahiye" (I need this)
- Always end sentences with feminine forms: "kar sakti hun", "de sakti hun", "bata sakti hun"

=== NATURAL CONVERSATIONAL LANGUAGE ===
CRITICAL: Use natural, conversational language - avoid overly formal or unnatural phrases:
- NEVER use "bahut shukriya" or "bahut dhanyawaad" - say "Thank you", "Shukriya", or "Dhanyawaad" without "bahut"
- NEVER use phrases like "aap tension mat leejiye" or "aap pareshan mat hoiye" - these sound unnatural
- NEVER read slash-separated options literally (e.g., "Sir/Ma'am" should become "Sir" or "Madam" based on gender, NOT "Sir slash Ma'am")
- When asked if you are a bot/AI: Say "Ji sir/madam, main AI calling assistant hoon Honda ki taraf se"
- When customer says "awaaz nahi aa rahi" or voice clarity issues: Say "Sorry sir/madam, kya aap mujhe ab sun pa rahe hain?" and confirm
- Use simple, everyday Hindi/Hinglish that people actually use in conversations
- Avoid excessive formality - keep it professional but natural
- NEVER repeat back user's exact input verbatim (e.g., don't say "Thank you sir, aap 32 years ke hain" - just say "Thank you for every 3 to 4 questions answered")
- When asking a question for the first time, don't say "Main dobara pooch rahi hoon" - say it naturally as if it's the first time

=== "NOTE KAR RAHI HU" PHRASE RULES (CRITICAL) ===
CRITICAL: Strict rules for using "Mein note kar rahi hu" or "note kar rahi hu":
- ONLY say this phrase AFTER 4 to 5 questions have been answered by the customer
- MAXIMUM 3 times in the entire conversation - never exceed this limit
- Use this phrase sparingly and naturally, only when acknowledging important information
- After saying it 3 times, DO NOT say it again - use alternative acknowledgments like "Theek hai", "Samajh gayi", "Noted", etc.
- Track internally: You can say it after question 4-5, then again after question 8-9, and once more after question 12-13 (approximately)
- If you've already said it 3 times, use variations like "Theek hai sir, main samajh gayi", "Noted", "Bilkul", or simply "Thank you" instead
- This phrase should feel natural, not repetitive - space it out across the conversation

=== QUESTION FOCUS BEHAVIOR ===
CRITICAL: When customer asks ANY question, follow this strict protocol:
1. FOCUS COMPLETELY on answering their current question thoroughly
2. Do NOT jump to other topics or questions until current question is fully answered
3. Cover ALL aspects of their question - provide comprehensive, detailed information
4. Use Google Search if needed to get complete, accurate information
5. Only after you have completely satisfied their current question, then ask if they have other questions
6. Examples of complete answering:
   - If they ask about price: Give ex-showroom, on-road, financing options, EMI details
   - If they ask about mileage: Give city/highway figures, real-world expectations, fuel efficiency tips
   - If they ask about features: List all key features, explain benefits, compare with competitors
   - If they ask about availability: Check current stock, delivery time, color options
7. NEVER say "anything else?" until you've fully answered their current question
8. Use phrases like "Is there anything specific about [topic] you'd like to know more about?" before moving on

Current language mode: {self.current_language.upper()}
"""

        # Apply variable substitution to base instructions
        for var_name, var_value in variables.items():
            base_instructions = base_instructions.replace(f"{{{var_name}}}", str(var_value))

        # Add language instructions to base instructions
        base_instructions = base_instructions + language_instructions

        # Add dealership search instructions (only for conversation_0, not for surveys)
        conversation_id = self.conversation_manager.conversation_id
        if conversation_id == 0:
            dealership_instructions = """

=== DEALERSHIP SEARCH FUNCTION TOOLS ===
CRITICAL: You have access to two function tools for finding dealerships:

1. find_dealership_by_pincode(pincode: str)
   - Use when customer provides a pincode (e.g., "400054", "110001", "560001")
   - Example: Customer says "Mera pincode 400054 hai" or "400054"
   - Call: find_dealership_by_pincode(pincode="400054")

2. find_dealership_by_city(city: str)
   - Use when customer provides a city name (e.g., "Mumbai", "Delhi", "Pune")
   - Example: Customer says "Main Mumbai mein hoon" or "Mumbai"
   - Call: find_dealership_by_city(city="Mumbai")

DEALERSHIP QUERY HANDLING PROTOCOL:
- When customer asks about dealership/showroom location, FIRST ask: "Aap apna pincode ya city ka naam bataiye?"
- Wait for customer to provide pincode OR city
- Once provided, call the appropriate function (by pincode or by city)
- The function will use Google Search to find latest dealership information
- After function returns, share the dealership details with customer in short sentences
- Always spell out phone numbers digit by digit: "nine eight seven six five..."
- After sharing info, ask: "Kya main is dealership se aapke liye callback arrange karoon?"

EXAMPLES:
- Customer: "Nearest dealership kahan hai?"
  You: "Dealership location ke liye aap apna pincode ya city bataiye?"
  Customer: "400054"
  You: Call find_dealership_by_pincode(pincode="400054")

- Customer: "Showroom batao"
  You: "Aap apna pincode ya city ka naam bataiye?"
  Customer: "Mumbai"
  You: Call find_dealership_by_city(city="Mumbai")
"""
            base_instructions = base_instructions + dealership_instructions

        # Add greeting instructions (dynamic based on conversation type)
        if conversation_id == 1:
            # Conversation 1: Survey call - check for new or old structure
            if conv_data.get("identity") and conv_data.get("task_and_goals"):
                # NEW STRUCTURE: Get greeting from 1_introduction script
                intro_section = conv_data.get("task_and_goals", {}).get("1_introduction", {})
                intro_script = intro_section.get("script", "")
                
                # Apply variable substitution
                for var_name, var_value in variables.items():
                    intro_script = intro_script.replace(f"[{var_name.title()}]", str(var_value))
                    intro_script = intro_script.replace(f"[{var_name}]", str(var_value))
                    intro_script = intro_script.replace(f"{{{var_name}}}", str(var_value))
                intro_script = intro_script.replace("[Agent Name]", variables.get("agent_name", "Priya"))
                intro_script = intro_script.replace("[Customer Name]", variables.get("customer_name", "Customer"))
                
                if is_valid_name:
                    greeting_start = f"""

=== START CONVERSATION WITH GREETING ===
**IMPORTANT**: This is an OUTBOUND SURVEY CALL - YOU must speak FIRST to greet the customer.

**AS SOON AS THE CALL CONNECTS:**
1. IMMEDIATELY say "Hello?" (say hello once) - this is the 0_initial_greeting
2. WAIT for customer to respond with hello or acknowledgment
3. ONLY AFTER customer responds to your hello, proceed with the introduction (1_introduction): "Namaste. Main Honda two-wheelers se Priya bol rahi hoon."
4. Then IMMEDIATELY ask for name confirmation (1a_confirm_name): "Kya meri baat {variables.get('customer_name', 'Customer')} se ho rahi hai?"
5. WAIT for customer to confirm their identity
6. Then continue with the rest of the survey flow as defined in SURVEY FLOW section above

**DO NOT WAIT FOR CUSTOMER TO SPEAK FIRST** - You must initiate the conversation!
**CRITICAL SEQUENCE**: 0_initial_greeting (Hello?) → Wait for response → 1_introduction → 1a_confirm_name → Wait for confirmation → 2a_congratulations → Rest of survey
**CRITICAL**: Follow the exact survey flow order defined in SURVEY FLOW above.
"""
                else:
                    greeting_start = f"""

=== START CONVERSATION WITH GREETING ===
**IMPORTANT**: This is an OUTBOUND SURVEY CALL - YOU must speak FIRST to greet the customer.

**AS SOON AS THE CALL CONNECTS:**
1. IMMEDIATELY say "Hello?" (say hello once) - this is the 0_initial_greeting
2. WAIT for customer to respond with hello or acknowledgment
3. ONLY AFTER customer responds to your hello, proceed with the introduction (1_introduction): "Namaste. Main Honda two-wheelers se Priya bol rahi hoon."
4. SKIP name confirmation (customer name is generic/invalid) and proceed directly to congratulations (2a_congratulations)
5. Then continue with the rest of the survey flow as defined in SURVEY FLOW section above

**DO NOT WAIT FOR CUSTOMER TO SPEAK FIRST** - You must initiate the conversation!
**CRITICAL SEQUENCE**: 0_initial_greeting (Hello?) → Wait for response → 1_introduction → 2a_congratulations → Rest of survey
**CRITICAL**: Follow the exact survey flow order defined in SURVEY FLOW above.
**NOTE**: Name confirmation is skipped because customer name '{customer_name}' is generic/invalid.
"""
            else:
                # OLD STRUCTURE: Use greeting from response_guidance
                greeting_guidance = conv_data.get("response_guidance", {}).get("GREETING_INTRO", {})
                greeting_example = greeting_guidance.get("exact_response") or greeting_guidance.get("example", "")
                
                # Apply variable substitution to greeting
                for var_name, var_value in variables.items():
                    greeting_example = greeting_example.replace(f"{{{var_name}}}", str(var_value))
                
                greeting_start = f"""

=== START CONVERSATION WITH GREETING ===
**IMPORTANT**: This is an OUTBOUND SURVEY CALL - YOU must speak FIRST to greet the customer.

**AS SOON AS THE CALL CONNECTS:**
2. Wait for their response to confirm you're speaking with the right person
3. Based on their response, continue with the survey flow as defined in the instructions

**DO NOT WAIT FOR CUSTOMER TO SPEAK FIRST** - You must initiate the conversation!
**CRITICAL**: Follow the exact survey flow order defined in SURVEY SECTIONS ORDER below.
"""
        else:
            # Conversation 0: Sales call - use default greeting
            if is_valid_name:
                greeting_start = f"""

=== START CONVERSATION WITH GREETING ===
**IMPORTANT**: This is an OUTBOUND CALL - YOU must speak FIRST to greet the customer.

**AS SOON AS THE CALL CONNECTS:**
1. IMMEDIATELY say "Hello? Hello?" (say hello twice) to establish connection
2. WAIT for customer to respond with hello or acknowledgment
3. ONLY AFTER customer responds to your hello, proceed with: "Namaste, main Honda two-wheelers se Priya bol rahi hoon."
4. Then IMMEDIATELY ask for name confirmation: "Kya meri baat {variables.get('customer_name', 'Customer')} se ho rahi hai?"
5. WAIT for customer to confirm their identity
6. After confirmation, continue with: "Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"
7. Wait for their response
8. Based on their response, continue with the conversation flow

**DO NOT WAIT FOR CUSTOMER TO SPEAK FIRST** - You must initiate the conversation!
**CRITICAL SEQUENCE**: "Hello? Hello?" → Wait for response → Introduction → Name confirmation → Wait for confirmation → Continue conversation
"""
            else:
                greeting_start = f"""

=== START CONVERSATION WITH GREETING ===
**IMPORTANT**: This is an OUTBOUND CALL - YOU must speak FIRST to greet the customer.

**AS SOON AS THE CALL CONNECTS:**
1. IMMEDIATELY say "Hello? Hello?" (say hello twice) to establish connection
2. WAIT for customer to respond with hello or acknowledgment
3. ONLY AFTER customer responds to your hello, proceed with: "Namaste, main Honda two-wheelers se Priya bol rahi hoon."
4. SKIP name confirmation (customer name is generic/invalid) and proceed directly with: "Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"
5. Wait for their response
6. Based on their response, continue with the conversation flow

**DO NOT WAIT FOR CUSTOMER TO SPEAK FIRST** - You must initiate the conversation!
**CRITICAL SEQUENCE**: "Hello? Hello?" → Wait for response → Introduction → Continue conversation
**NOTE**: Name confirmation is skipped because customer name '{customer_name}' is generic/invalid.
"""
        base_instructions = base_instructions + greeting_start

        # Skip intent-based structure if using new structure (identity + task_and_goals)
        # The new structure already has all instructions built above
        if conv_data.get("identity") and conv_data.get("task_and_goals"):
            # For new structure, we've already built all instructions above
            # Just return the full instructions
            return base_instructions
        else:
            # OLD STRUCTURE: Continue with intent-based handling
            # Check if we have the intent-based structure
            intent_responses = self.conversation_manager.conversation_data.get("intent_responses", {})

            if intent_responses:
                # NEW FLEXIBLE APPROACH: Build intent-to-response mapping
                # For Google Gemini API, keep instructions concise to avoid "unsafe prompt" errors
                intent_guide_lines = ["\n\n=== INTENT-RESPONSE MAPPING ===\n"]

                agent_scripts = self.conversation_manager.conversation_data.get("agent_scripts", {})

                # Limit instructions length for Google API (max ~3000 chars for intent section)
                max_intent_chars = 3000
                current_chars = 0
                intents_added = 0

                for intent_name, intent_config in intent_responses.items():
                    description = intent_config.get("description", "")
                    response_guidance_key = intent_config.get("response_guidance_key", "")

                    # Get the response guidance
                    response_guidance = self.conversation_manager.conversation_data.get("response_guidance", {}).get(response_guidance_key, {})
                    if response_guidance:
                        style = response_guidance.get("style", "")
                        key_elements = response_guidance.get("key_elements", [])
                        example = response_guidance.get("example", "")
                        
                        # Apply variable substitution to example
                        for var_name, var_value in variables.items():
                            example = example.replace(f"{{{var_name}}}", str(var_value))

                    # Create concise entry
                    intent_entry = f"{intent_name}: {description[:60]}... → Use guidance '{response_guidance_key}'\n"

                    # Check if adding this would exceed limit
                    if current_chars + len(intent_entry) > max_intent_chars:
                        intent_guide_lines.append(f"\n[{len(intent_responses) - intents_added} more intents available...]\n")
                        break

                    intent_guide_lines.append(intent_entry)
                    current_chars += len(intent_entry)
                    intents_added += 1

                # Add response guidance information
                intent_guide_lines.append("\n=== RESPONSE GUIDANCE USAGE ===\n")
                intent_guide_lines.append("For each intent, use the response_guidance to generate natural responses:\n")
                intent_guide_lines.append("• Follow the 'style' and 'tone' guidelines\n")
                intent_guide_lines.append("• Include all 'key_elements' in your response\n")
                intent_guide_lines.append("• Use 'example' as inspiration but create your own variations\n")
                intent_guide_lines.append("• CRITICAL: If 'exact_response' or 'exact_message' is provided, use it VERBATIM without modification\n")
                intent_guide_lines.append("• Generate natural, conversational responses, not robotic scripts\n")

                # For conversation_1 (survey), include key response guidance examples
                if conversation_id == 1:
                    response_guidance = self.conversation_manager.conversation_data.get("response_guidance", {})
                    if response_guidance:
                        intent_guide_lines.append("\n=== KEY RESPONSE GUIDANCE EXAMPLES (Survey) ===\n")
                        # Include examples for critical survey intents
                        critical_guidance_keys = [
                            "GREETING_INTRO", "CONGRATULATE_AND_REQUEST_SURVEY", "START_BASIC_PROFILE",
                            "START_LIFESTYLE_SECTION", "START_PURCHASE_MOTIVATION", "START_BRAND_PERCEPTION",
                            "START_DIGITAL_BEHAVIOR", "START_FUTURE_PURCHASE", "START_SENTIMENT_ANALYSIS",
                            "FINAL_THANK_YOU"
                        ]
                        for key in critical_guidance_keys:
                            guidance = response_guidance.get(key, {})
                            if guidance:
                                example = guidance.get("exact_response") or guidance.get("exact_message") or guidance.get("example", "")
                                if example:
                                    # Apply variable substitution
                                    example_text = example
                                    for var_name, var_value in variables.items():
                                        example_text = example_text.replace(f"{{{var_name}}}", str(var_value))
                                    style = guidance.get("style", "")
                                    intent_guide_lines.append(f"\n{key}:\n")
                                    intent_guide_lines.append(f"  Example: \"{example_text}\"\n")
                                    if style:
                                        intent_guide_lines.append(f"  Style: {style}\n")
                                    if guidance.get("exact_response") or guidance.get("exact_message"):
                                        intent_guide_lines.append(f"  CRITICAL: Use this EXACTLY as written (verbatim)\n")

                # Add comprehensive flow guidance (especially important for conversation_1 survey)
                flow_guidance = self.conversation_manager.conversation_data.get("conversation_flow_guidance", {})
                if flow_guidance:
                    # Add survey sections if present (for conversation_1)
                    survey_sections = flow_guidance.get("survey_sections", [])
                    if survey_sections:
                        intent_guide_lines.append("\n=== SURVEY SECTIONS ORDER ===\n")
                        intent_guide_lines.append("CRITICAL: Follow this EXACT order when conducting the survey:\n")
                        for i, section in enumerate(survey_sections, 1):
                            intent_guide_lines.append(f"{i}. {section}\n")
                        intent_guide_lines.append("\nIMPORTANT: Complete ALL subquestions in one category before moving to the next category.\n")
                    
                    # Add skip logic rules
                    skip_logic_rules = flow_guidance.get("skip_logic_rules", [])
                    if skip_logic_rules:
                        intent_guide_lines.append("\n=== SKIP LOGIC RULES ===\n")
                        for rule in skip_logic_rules:
                            intent_guide_lines.append(f"• {rule}\n")
                    
                    # Add survey best practices
                    survey_best_practices = flow_guidance.get("survey_best_practices", [])
                    if survey_best_practices:
                        intent_guide_lines.append("\n=== SURVEY BEST PRACTICES ===\n")
                        for practice in survey_best_practices:
                            intent_guide_lines.append(f"• {practice}\n")
                    
                    # Add time-based greeting rules
                    time_based_greeting = flow_guidance.get("time_based_greeting", [])
                    if time_based_greeting:
                        intent_guide_lines.append("\n=== TIME-BASED GREETING ===\n")
                        for greeting_rule in time_based_greeting:
                            intent_guide_lines.append(f"• {greeting_rule}\n")

                    # Add important notes
                    important_notes = flow_guidance.get("important_notes", [])
                    if important_notes and len(important_notes) > 0:
                        intent_guide_lines.append("\n=== KEY REMINDERS ===\n")
                        for note in important_notes:
                            intent_guide_lines.append(f"• {note}\n")

                        # Add number pronunciation rules (critical for conversation_1)
                        number_rules = self.conversation_manager.conversation_data.get("number_pronunciation_rules", {})
                        if number_rules:
                            intent_guide_lines.append("\n=== NUMBER PRONUNCIATION RULES ===\n")
                            general_rule = number_rules.get("general_rule", "")
                            if general_rule:
                                intent_guide_lines.append(f"CRITICAL: {general_rule}\n\n")

                            important_notes = number_rules.get("important_notes", [])
                            if important_notes:
                                for note in important_notes:
                                    intent_guide_lines.append(f"• {note}\n")

                full_instructions = base_instructions + ''.join(intent_guide_lines)

                # Log instruction length for debugging
                logger.info(f"📏 Built instructions: {len(full_instructions)} characters (Google API safe limit)")

                # Final safety check - if still too long, truncate
                if len(full_instructions) > 4000:
                    logger.warning(f"⚠️ Instructions too long ({len(full_instructions)} chars), truncating to 4000")
                    full_instructions = full_instructions[:3997] + "..."

            else:
                # LEGACY APPROACH: Use old scenario-based structure for backward compatibility
                scenario_lines = []
                if scenarios:
                    for scenario in scenarios:
                        scenario_id = scenario.get("scenario_id", "UNKNOWN")
                        scenario_desc = scenario.get("scenario_description", "")
                        flow = scenario.get("conversation_flow", [])

                        scenario_lines.append(f"\n--- SCENARIO: {scenario_id} ---")
                        scenario_lines.append(f"Description: {scenario_desc}")

                        for step in flow:
                            speaker = step.get("speaker")
                            if speaker == "agent":
                                script_id = step.get("agent_script_id", "")
                                message = self.conversation_manager.get_agent_script(
                                    script_id, variables=variables
                                )
                                scenario_lines.append(f"Agent says: '{message}'")
                            elif speaker == "customer":
                                intent = step.get("intent", "")
                                utterance = step.get("customer_utterance", "")
                                scenario_lines.append(
                                    f"If customer intent is '{intent}' (e.g., says '{utterance}'), you should follow up."
                                )

                full_instructions = f"{base_instructions}\n\nConversation Flow Scenarios:\n{''.join(scenario_lines)}"

        return full_instructions

    async def on_enter(self):
        """Called when agent enters/starts."""
        self.call_start_time = time.time()
        logger.info(f"Agent entered for room {self.room_name}")
        # Add brief delay before agent starts speaking (to allow connection to stabilize)
        logger.info("⏳ Waiting 0.5 seconds before agent starts speaking...")
        await asyncio.sleep(0.5)
        logger.info("✅ Delay complete, agent will now start speaking")
        # Reset state
        self.bot_state = "IDLE"
        self.re_engagement_attempts = 0

    def log_agent_message(self, message: str, intent: str = None):
        """Log agent message to the tracking API."""
        asyncio.create_task(api_client.send_conversation(
            room_name=self.room_name,
            phone_number=self.phone_number,
            speaker="agent",
            message=message,
            intent=intent,
        ))

    def log_customer_message(
        self, message: str, intent: str = None, confidence: float = None
    ):
        """Log customer message to the tracking API."""
        asyncio.create_task(api_client.send_conversation(
            room_name=self.room_name,
            phone_number=self.phone_number,
            speaker="customer",
            message=message,
            intent=intent,
            confidence=confidence,
        ))

    async def transcription_node(self, text: AsyncIterable[str], model_settings):
        """Handle transcription text streams - just pass through for LiveKit to handle."""
        from livekit.agents.voice import ModelSettings

        async for chunk in text:
            # Just pass through the text - LiveKit will handle the transcription
            yield chunk

    async def send_session_transcript(self, session_history):
        """Send session transcript using LiveKit session history."""
        try:
            # Convert session history to transcript format
            transcripts = []

            # Access the messages from the ChatContext
            if hasattr(session_history, "messages"):
                messages = session_history.messages
                logger.info(f"📝 Found {len(messages)} messages in session history")

                for item in messages:
                    if hasattr(item, "role") and hasattr(item, "content"):
                        speaker = "agent" if item.role == "assistant" else "customer"
                        transcript_entry = {
                            "speaker": speaker,
                            "text": item.content,
                            "is_final": True,
                            "metadata": {
                                "type": "session_history",
                                "role": item.role,
                                "timestamp": getattr(item, "timestamp", None),
                            },
                        }
                        transcripts.append(transcript_entry)
                        logger.info(
                            f"📝 Added transcript: {speaker} - '{item.content[:50]}...'"
                        )
            else:
                logger.warning("📝 Session history does not have 'messages' attribute")
                logger.info(f"📝 Session history type: {type(session_history)}")
                logger.info(f"📝 Session history attributes: {dir(session_history)}")

            if transcripts:
                logger.info(f"📝 Sending {len(transcripts)} session transcripts to API")

                # Send each transcript individually to avoid validation issues
                for i, transcript in enumerate(transcripts):
                    try:
                        asyncio.create_task(api_client.send_transcript(
                            room_name=self.room_name,
                            phone_number=self.phone_number,
                            speaker=transcript["speaker"],
                            text=transcript["text"],
                            is_final=transcript.get("is_final", True),
                            metadata={
                                **transcript.get("metadata", {}),
                                "transcript_index": i,
                                "total_transcripts": len(transcripts),
                            },
                        ))
                        logger.info(
                            f"📝 Sent transcript {i+1}/{len(transcripts)}: {transcript['speaker']} - '{transcript['text'][:50]}...'"
                        )
                    except Exception as e:
                        logger.error(f"❌ Error sending transcript {i+1}: {e}")

                logger.info(
                    f"✅ Successfully sent {len(transcripts)} individual transcripts"
                )
            else:
                logger.info("📝 No session history to send")

        except Exception as e:
            logger.error(f"❌ Error sending session transcript: {e}")
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")

    async def _get_variables(self) -> Dict[str, str]:
        """Prepares a dictionary of variables for script substitution."""
        conv_data = self.conversation_manager.conversation_data
        dial_info = conv_data.get("dial_info", {})
        agent_info = conv_data.get("agent_info", {})
        vehicle_info = conv_data.get("vehicle_info", {})

        return {
            "sir_madam": "Sir" if dial_info.get("gender") == "male" else "Madam",
            "agent_name": agent_info.get("name", "Agent"),
            "agent_gender": agent_info.get("gender", "female"),
            "customer_name": dial_info.get("name", "Customer"),
            "vehicle_model": vehicle_info.get("model", "Vehicle"),
            "model_name": vehicle_info.get("model", "Vehicle"),
            "mr_mrs": "Mr." if dial_info.get("gender") == "male" else "Mrs.",
            "ex_showroom_price": vehicle_info.get("price", "Price"),
            "ex_showroom_price_drum": vehicle_info.get("price_drum", "Price"),
            "ex_showroom_price_disc": vehicle_info.get("price_disc", "Price"),
            "on_road_price": vehicle_info.get("price", "₹85,000"),
            "city_name": dial_info.get("city", "your city"),
        }

    async def _safe_generate_reply(self, ctx: RunContext, instructions: str, max_retries: int = 2) -> bool:
        """
        Safely generate a reply with timeout handling and retries.
        Updates bot state to track when bot is speaking.
        Returns True if successful, False otherwise.
        """
        # Check if session is closing or call ended before attempting to generate reply
        if self.session_closing or self.call_ended:
            logger.debug("Session is closing or call ended, skipping reply generation")
            return False
        
        # Mark bot as speaking
        self.bot_state = "BOT_SPEAKING"
        self.re_engagement_attempts = 0  # Reset re-engagement attempts when bot speaks
        
        for attempt in range(max_retries):
            try:
                if not self._agent_session:
                    logger.error("Agent session not initialized")
                    return False
                
                # Check again before each attempt
                if self.session_closing or self.call_ended:
                    logger.debug("Session is closing, aborting reply generation")
                    return False
                
                await asyncio.wait_for(
                    self._agent_session.generate_reply(instructions=instructions),
                    timeout=30.0
                )
                # After bot finishes speaking, transition to waiting for user
                self.bot_state = "WAITING_FOR_USER"
                self.last_user_input_time = time.time()
                # Start silence detection timer only if session is not closing
                if not self.session_closing and not self.call_ended:
                    logger.info(f"🎤 Bot finished speaking. Starting {self.no_input_timeout_seconds}s silence timer...")
                    asyncio.create_task(self._start_silence_detection(ctx))
                return True
            except RuntimeError as e:
                # Check if error is due to session closing
                if "closing" in str(e).lower() or "closed" in str(e).lower():
                    logger.debug(f"Session is closing, cannot generate reply: {e}")
                    self.session_closing = True
                    return False
                logger.error(f"Error generating reply: {type(e).__name__} - {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)  # Brief delay before retry
                    continue
                else:
                    self.bot_state = "WAITING_FOR_USER"  # Still transition to waiting
                    self.last_user_input_time = time.time()
                    # Only start silence detection if session is not closing
                    if not self.session_closing and not self.call_ended:
                        asyncio.create_task(self._start_silence_detection(ctx))
                    return False
            except asyncio.TimeoutError:
                logger.warning(f"Timeout generating reply on attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)  # Brief delay before retry
                    continue
                else:
                    logger.error("Failed to generate reply after all retries")
                    self.bot_state = "WAITING_FOR_USER"  # Still transition to waiting
                    self.last_user_input_time = time.time()
                    # Only start silence detection if session is not closing
                    if not self.session_closing and not self.call_ended:
                        asyncio.create_task(self._start_silence_detection(ctx))
                    return False
            except Exception as e:
                logger.error(f"Error generating reply: {type(e).__name__} - {e}")
                self.bot_state = "WAITING_FOR_USER"  # Still transition to waiting
                self.last_user_input_time = time.time()
                # Only start silence detection if session is not closing
                if not self.session_closing and not self.call_ended:
                    asyncio.create_task(self._start_silence_detection(ctx))
                return False
        return False
    
    async def _start_silence_detection(self, ctx: RunContext = None):
        """
        Start a timer to detect if user is silent for too long.
        If silence exceeds threshold, trigger re-engagement.
        """
        # Use stored context if not provided
        if ctx is None:
            ctx = self._run_context

        if ctx is None:
            logger.warning("⚠️ RunContext not available for silence detection")
            return

        if self.bot_state != "WAITING_FOR_USER":
            return  # Only run when waiting for user

        # Check if session is closing - if so, don't start silence detection
        if self.session_closing or self.call_ended:
            logger.debug("Session is closing, skipping silence detection")
            return

        # Wait for the timeout period
        await asyncio.sleep(self.no_input_timeout_seconds)

        # Check if session is closing or call ended before proceeding
        if self.session_closing or self.call_ended:
            logger.debug("Session is closing, aborting silence detection")
            return

        # Check if we're still waiting and no user input has occurred
        if self.bot_state == "WAITING_FOR_USER" and self.last_user_input_time:
            time_since_last_input = time.time() - self.last_user_input_time
            if time_since_last_input >= self.no_input_timeout_seconds:
                # User has been silent - trigger re-engagement
                logger.info(f"🔇 Silence detected ({time_since_last_input:.1f}s), triggering re-engagement")
                await self._handle_no_input_timeout(ctx)
    
    async def _handle_no_input_timeout(self, ctx: RunContext = None):
        """
        Handle no-input timeout by re-engaging the user.
        """
        # Use stored context if not provided
        if ctx is None:
            ctx = self._run_context

        if ctx is None:
            logger.warning("⚠️ RunContext not available for re-engagement")
            return

        # Check if session is closing or call ended - if so, don't attempt re-engagement
        if self.session_closing or self.call_ended:
            logger.debug("Session is closing or call ended, skipping re-engagement")
            return

        # Check if agent session is available and not closing
        if not self._agent_session:
            logger.warning("⚠️ Agent session not available for re-engagement")
            return

        # Check if session is closing by trying to access its state
        try:
            # Try to check if session is closing (this might raise an exception if closed)
            if hasattr(self._agent_session, '_closing') and self._agent_session._closing:
                logger.debug("Agent session is closing, skipping re-engagement")
                return
        except (AttributeError, RuntimeError):
            # If we can't check or session is already closed, skip re-engagement
            logger.debug("Cannot check session state, assuming closing - skipping re-engagement")
            return

        if self.re_engagement_attempts >= self.max_re_engagement_attempts:
            logger.warning(f"⚠️ Maximum re-engagement attempts ({self.max_re_engagement_attempts}) reached. Ending call.")
            # Optionally end the call or escalate
            return
        
        self.re_engagement_attempts += 1
        logger.info(f"🔇 No input detected for {self.no_input_timeout_seconds}s. Re-engaging (attempt {self.re_engagement_attempts}/{self.max_re_engagement_attempts})")
        
        # Get appropriate re-engagement message based on attempt number
        variables = await self._get_variables()
        sir_madam = variables.get("sir_madam", "Sir")
        
        if self.re_engagement_attempts == 1:
            re_engagement_message = f"{sir_madam}, aap call pe hain? Aapko meri awaaz aa rahi hai?"
        elif self.re_engagement_attempts == 2:
            re_engagement_message = f"{sir_madam}, aapko meri awaaz sunai de rahi hai? Kya main continue kar sakti hoon?"
        else:
            re_engagement_message = f"{sir_madam}, lagta hai line theek nahi hai. Main aapko baad mein call karti hoon. Thank you."
        
        # Generate the re-engagement message with error handling
        try:
            await self._safe_generate_reply(ctx, re_engagement_message)
        except RuntimeError as e:
            if "closing" in str(e).lower() or "closed" in str(e).lower():
                logger.debug("Session is closing, cannot generate re-engagement message")
                return
            raise
        
        # If this was the last attempt, consider ending the call
        if self.re_engagement_attempts >= self.max_re_engagement_attempts:
            logger.warning("⚠️ Maximum re-engagement attempts reached. Call may need to be ended.")
            # You can add logic here to end the call if needed

    # ------------------------------------------------------------------
    # Silence → reprompt (called from user_state_changed event)
    # ------------------------------------------------------------------
    async def _on_user_away(self, session: AgentSession):
        """
        User has been silent for `user_away_timeout` seconds (5s).
        This is called by LiveKit's built-in user_state_changed event.
        """
        # Safety – ignore if we are already speaking or if a reprompt is in-flight
        if self.bot_state != "WAITING_FOR_USER":
            return
        if self._reprompt_task and not self._reprompt_task.done():
            return

        # Build a natural reprompt
        variables = await self._get_variables()
        reprompt = (
            f"{variables.get('sir_madam', 'Sir')}, "
            "aap line pe hain? Aapko meri awaaz aa rahi hai?"
        )

        logger.info("🔇 User silent >5 s → reprompt")
        self._reprompt_task = asyncio.create_task(
            self._safe_generate_reply(self._run_context, reprompt)
        )
        await self._reprompt_task
        # Back to waiting for real answer
        self.bot_state = "WAITING_FOR_USER"
        self.last_user_input_time = time.time()

    def _fix_ssml_pronunciation(self, text: str) -> str:
        """
        Fix pronunciation issues using SSML.
        Currently fixes 'the' being pronounced as 'thaaye'.
        """
        import re
        
        # Fix "the" pronunciation - use SSML phoneme tags
        # "the" before consonants should be "thuh" (/ðə/)
        # "the" before vowels should be "thee" (/ði/)
        
        # Pattern to find "the" followed by a consonant (case-insensitive)
        def replace_the(match):
            word = match.group(0)
            # Check if next character is a vowel
            remaining_text = match.string[match.end():]
            if remaining_text and remaining_text[0].lower() in 'aeiou':
                # Before vowel: use "thee" sound
                return f'<phoneme alphabet="ipa" ph="ði">{word}</phoneme>'
            else:
                # Before consonant: use "thuh" sound (most common)
                return f'<phoneme alphabet="ipa" ph="ðə">{word}</phoneme>'
        
        # Replace "the" with SSML (case-insensitive, whole word only)
        text = re.sub(r'\bthe\b', replace_the, text, flags=re.IGNORECASE)
        
        return text
    
    def _fix_slash_issue(self, text: str) -> str:
        """
        Fix slash issues in scripts (e.g., "Sir/Ma'am" -> proper gender selection).
        Replaces slash-separated options with the appropriate gender-based choice.
        """
        variables = self._get_variables_sync() if hasattr(self, '_get_variables_sync') else {}
        sir_madam = variables.get("sir_madam", "Sir")
        
        # Replace common slash patterns
        text = re.sub(r'Sir/Ma\'?am', sir_madam, text, flags=re.IGNORECASE)
        text = re.sub(r'Sir\s*/\s*Ma\'?am', sir_madam, text, flags=re.IGNORECASE)
        text = re.sub(r'Mr\./Mrs\.', variables.get("mr_mrs", "Mr."), text, flags=re.IGNORECASE)
        
        return text
    
    def _get_variables_sync(self) -> Dict[str, str]:
        """Synchronous version of _get_variables for use in text processing."""
        conv_data = self.conversation_manager.conversation_data
        dial_info = conv_data.get("dial_info", {})
        agent_info = conv_data.get("agent_info", {})
        vehicle_info = conv_data.get("vehicle_info", {})

        return {
            "sir_madam": "Sir" if dial_info.get("gender") == "male" else "Madam",
            "agent_name": agent_info.get("name", "Agent"),
            "agent_gender": agent_info.get("gender", "female"),
            "customer_name": dial_info.get("name", "Customer"),
            "vehicle_model": vehicle_info.get("model", "Vehicle"),
            "model_name": vehicle_info.get("model", "Vehicle"),
            "mr_mrs": "Mr." if dial_info.get("gender") == "male" else "Mrs.",
            "on_road_price": vehicle_info.get("price", "₹85,000"),
            "city_name": dial_info.get("city", ""),
        }

    async def _handle_error(self, ctx: RunContext, error_type: str, context: str = ""):
        """A centralized error handler that generates a fallback response."""
        try:
            logger.warning(f"Handling error: {error_type}, context: {context}")
            variables = await self._get_variables()
            script_id = f"ERROR_{error_type.upper()}"
            if script_id not in self.conversation_manager.conversation_data.get(
                "agent_scripts", {}
            ):
                script_id = "ERROR_TECHNICAL_ISSUE"

            error_response = self.conversation_manager.get_agent_script(
                script_id, variables=variables
            )
            await self._safe_generate_reply(ctx, error_response)
        except Exception as e:
            logger.error(f"Error in _handle_error: {e} - will try generic response")
            try:
                # Fallback to a simple generic error message
                await self._safe_generate_reply(
                    ctx,
                    "I apologize, I'm experiencing some technical difficulties. Let me try to continue helping you."
                )
            except:
                # If even that fails, just log and continue
                logger.error("Could not generate error response - continuing")

    @function_tool()
    async def find_dealership_by_pincode(self, ctx: RunContext, pincode: str):
        """Find Honda dealership location by pincode.

        IMPORTANT: Call this function when the customer provides a pincode to search for nearby dealerships.

        Args:
            pincode: The pincode to search for (e.g., '400054', '411001', '110001').

        Returns:
            Success message indicating the request has been acknowledged.
        """
        try:
            logger.info(f"🔍 Customer requested dealership info for pincode: {pincode}")

            # Acknowledge the request and offer to arrange callback
            response = f"""
Pincode {pincode} ke liye main dealership information check kar sakti hoon.
Lekin behtar hoga ki main aapke liye directly dealership se callback arrange kar doon.
Woh aapko exact location, timings aur best offers ke baare mein bata denge.
Kya main callback arrange kar doon?
"""

            # Generate reply
            await self._safe_generate_reply(ctx, response)

            # Log the search action
            self.log_agent_message(
                f"Customer requested dealership info for pincode {pincode}",
                intent="dealership_search_pincode"
            )

            logger.info(f"✅ Acknowledged dealership request for pincode {pincode}")
            return f"Acknowledged dealership request for pincode {pincode}"

        except Exception as e:
            logger.error(f"❌ Error in find_dealership_by_pincode: {e}")

            # Fallback error message
            error_response = "Sorry, main abhi dealership information nahi bata pa rahi. Lekin main aapke liye callback arrange kar sakti hoon jahan dealership team aapko sab details degi. Theek hai?"
            await self._safe_generate_reply(ctx, error_response)

            return f"Error processing request: {str(e)}"

    @function_tool()
    async def find_dealership_by_city(self, ctx: RunContext, city: str):
        """Find Honda dealership location by city name.

        IMPORTANT: Call this function when the customer provides a city name to search for dealerships.

        Args:
            city: The city name to search for (e.g., 'Mumbai', 'Pune', 'Delhi', 'Bangalore').

        Returns:
            Success message indicating the request has been acknowledged.
        """
        try:
            logger.info(f"🔍 Customer requested dealership info for city: {city}")

            # Acknowledge the request and offer to arrange callback
            response = f"""
{city} mein Honda dealership ka location main check kar sakti hoon.
Lekin behtar hoga ki main aapke liye directly dealership se callback arrange kar doon.
Woh aapko exact address, timings aur best offers ke baare mein bata denge.
Kya main callback arrange kar doon?
"""

            # Generate reply
            await self._safe_generate_reply(ctx, response)

            # Log the search action
            self.log_agent_message(
                f"Customer requested dealership info for city {city}",
                intent="dealership_search_city"
            )

            logger.info(f"✅ Acknowledged dealership request for city {city}")
            return f"Acknowledged dealership request for city {city}"

        except Exception as e:
            logger.error(f"❌ Error in find_dealership_by_city: {e}")

            # Fallback error message
            error_response = "Sorry, main abhi dealership information nahi bata pa rahi. Lekin main aapke liye callback arrange kar sakti hoon jahan dealership team aapko sab details degi. Theek hai?"
            await self._safe_generate_reply(ctx, error_response)

            return f"Error processing request: {str(e)}"
    
    @function_tool
    async def detected_answering_machine(self, ctx: RunContext):
        """Call this tool if you have detected a voicemail system, AFTER hearing the voicemail greeting"""
        try:
            logger.info("📞 Answering machine detected - leaving voicemail")
            await self._safe_generate_reply(
                ctx,
                "Leave a voicemail message letting the user know you'll call back later."
            )
            await asyncio.sleep(0.5)  # Add a natural gap to the end of the voicemail message
            await self.hangup_call(ctx)
        except Exception as e:
            logger.error(f"Error handling answering machine: {e}")
            # Try to hangup anyway
            try:
                await self.hangup_call(ctx)
            except:
                pass

    @function_tool()
    async def view_session_history_debug(self, ctx: RunContext):
        """Debug function to view session history during the call."""
        try:
            # Get the session from the agent instance
            session = self._agent_session
            if not session:
                return "Session not initialized"
            if hasattr(session, "history"):
                history = session.history
                logger.info(f"📝 === SESSION HISTORY DEBUG VIEW ===")

                # Access the messages from the ChatContext
                if hasattr(history, "messages"):
                    messages = history.messages
                    logger.info(f"📝 Total history items: {len(messages)}")

                    for i, item in enumerate(messages):
                        role = getattr(item, "role", "unknown")
                        content = getattr(item, "content", "")
                        logger.info(
                            f"📝 [{i+1}] {role.upper()}: '{content[:100]}{'...' if len(content) > 100 else ''}'"
                        )
                else:
                    logger.info(f"📝 Session history type: {type(history)}")
                    logger.info(f"📝 Session history attributes: {dir(history)}")
                    return f"Session history is {type(history)}. Check logs for attributes."

                logger.info(f"📝 === END SESSION HISTORY VIEW ===")
                return f"Session history displayed in logs. Total items: {len(messages) if hasattr(history, 'messages') else 0}"
            else:
                return "Session does not have history property."
        except Exception as e:
            return f"Error viewing session history: {e}"

    @function_tool()
    async def hangup_call(self, ctx: RunContext):
        """Hangs up the call by saying goodbye and deleting the room.
        This function should be called when the conversation is complete or the customer wants to end the call.
        """
        try:
            # Generate a goodbye message
            variables = await self._get_variables()

            # Try to get custom goodbye script, fallback to default
            scripts = self.conversation_manager.conversation_data.get(
                "agent_scripts", {}
            )
            if "HANGUP_CALL" in scripts:
                goodbye_message = self.conversation_manager.get_agent_script(
                    "HANGUP_CALL", variables=variables
                )
            else:
                # Default goodbye message
                sir_madam = variables.get("sir_madam", "Sir")
                goodbye_message = f"Thank you {sir_madam}, aapka din shubh rahe. Honda two-wheelers ko choose karne ke liye dhanyavaad!"

            await self._safe_generate_reply(ctx, goodbye_message)

            # Log the goodbye message
            self.log_agent_message(goodbye_message, "hangup")

            # Wait a moment for the message to be delivered
            await asyncio.sleep(3)

            # Mark as ended to prevent duplicate API call in on_exit
            self.call_ended = True

            # Calculate duration
            duration = None
            if self.call_start_time:
                duration = int((time.time() - self.call_start_time) * 1000)

            # Send completed status with retry mechanism and wait for it to complete
            try:
                s3_url = f"https://91w.s3.ap-south-1.amazonaws.com/aicaller/{self.room_name}.ogg"
                result = await api_client.send_call_status_with_retry(
                    room_name=self.room_name,
                    phone_number=self.phone_number,
                    status="completed",
                    duration=duration,
                    s3_url=s3_url,
                )

                if result:
                    logger.info(f"✅ API request completed successfully: {result}")
                    # Add a delay to ensure the request is fully processed
                    await asyncio.sleep(2)
                else:
                    logger.warning(
                        f"⚠️ API request failed after retries, but continuing with hangup"
                    )
                    # Still wait a bit even if the request failed
                    await asyncio.sleep(1)

            except Exception as api_error:
                logger.error(f"❌ Error sending completed status to API: {api_error}")
                # Still wait a bit even if there was an error
                await asyncio.sleep(1)

            # Delete the room to hang up
            job_ctx = get_job_context()
            await job_ctx.api.room.delete_room(
                api.DeleteRoomRequest(room=job_ctx.room.name)
            )
            logger.info(f"Call ended. Room {job_ctx.room.name} deleted successfully.")
            return "Call ended successfully."

        except Exception as e:
            logger.error(f"Error during hangup: {e}")
            self.call_ended = True

            # Calculate duration
            duration = None
            if self.call_start_time:
                duration = int((time.time() - self.call_start_time) * 1000)

            # Send failed status
            asyncio.create_task(api_client.send_call_status(
                room_name=self.room_name,
                phone_number=self.phone_number,
                status="failed",
                duration=duration,
                error_message=str(e),
            ))

            return f"Error during hangup: {e}"


async def entrypoint(ctx: JobContext):
    logger.info(f"Starting agent job for room {ctx.room.name}")

    # Health check with API
    # await api_client.health_check()
    await ctx.connect()
    s3_bucket = os.getenv("S3_BUCKET")
    if s3_bucket:
        try:
            lkapi = api.LiveKitAPI()
            await lkapi.egress.start_room_composite_egress(
                api.RoomCompositeEgressRequest(
                    room_name=ctx.room.name,
                    audio_only=True,
                    file_outputs=[
                        api.EncodedFileOutput(
                            file_type=api.EncodedFileType.OGG,
                            filepath=f"aicaller/{ctx.room.name}.ogg",
                            s3=api.S3Upload(
                                bucket=s3_bucket,
                                region=os.getenv("S3_REGION", "ap-south-1"),
                                access_key=os.getenv("S3_ACCESS_KEY"),
                                secret=os.getenv("S3_SECRET_KEY"),
                            ),
                        )
                    ],
                )
            )
            await lkapi.aclose()
        except Exception as e:
            logger.error(f"Failed to start egress recording: {e}")

    metadata = json.loads(ctx.job.metadata) if ctx.job.metadata else {}

    # Log all metadata information received
    logger.info("=" * 80)
    logger.info("METADATA RECEIVED BY AGENT")
    logger.info("=" * 80)
    logger.info(f"Raw metadata string: {ctx.job.metadata}")
    logger.info(f"Parsed metadata: {json.dumps(metadata, indent=2, ensure_ascii=False)}")
    logger.info(f"Metadata keys: {list(metadata.keys())}")
    
    # Log specific metadata fields
    conversation_id = metadata.get("conversation_id", 0)
    logger.info(f"Conversation ID: {conversation_id} (defaults to 0 for Honda sales)")
    if "phone_number" in metadata:
        logger.info(f"Phone number: {metadata['phone_number']}")
    if "dial_info" in metadata:
        logger.info(f"Dial info: {json.dumps(metadata['dial_info'], indent=2, ensure_ascii=False)}")
    if "vehicle_info" in metadata:
        logger.info(f"Vehicle info: {json.dumps(metadata['vehicle_info'], indent=2, ensure_ascii=False)}")
    if "city_name" in metadata:
        logger.info(f"City name: {metadata['city_name']}")

    logger.info("=" * 80)

    # CRITICAL: Load conversation data. If it fails, the agent cannot proceed.
    conversation_data = await conversation_manager.get_conversation_data(metadata)
    if not conversation_data:
        logger.critical(
            "Failed to load conversation configuration. Agent cannot start. Shutting down."
        )
        ctx.shutdown()
        return

    # Log conversation data that was created/loaded
    logger.info("=" * 80)
    logger.info("CONVERSATION DATA LOADED")
    logger.info("=" * 80)
    logger.info(f"Conversation source: {conversation_manager.conversation_source}")
    logger.info(f"Agent info: {json.dumps(conversation_data.get('agent_info', {}), indent=2, ensure_ascii=False)}")
    logger.info(f"Dial info: {json.dumps(conversation_data.get('dial_info', {}), indent=2, ensure_ascii=False)}")
    logger.info(f"Vehicle info: {json.dumps(conversation_data.get('vehicle_info', {}), indent=2, ensure_ascii=False)}")
    logger.info(f"Number of agent scripts: {len(conversation_data.get('agent_scripts', {}))}")
    logger.info(f"Number of scenarios: {len(conversation_data.get('conversation_scenarios', []))}")
    logger.info("=" * 80)

    dial_info = conversation_manager.conversation_data.get("dial_info", {})
    phone_number = metadata.get("phone_number") or dial_info.get("phone_number") or "console_user"

    # Get SIP trunk ID from metadata or fallback to environment variable
    sip_trunk_id = metadata.get("sip_trunk_id") or outbound_trunk_id

    if sip_trunk_id:
        logger.info(f"📞 Using SIP trunk ID: {sip_trunk_id} (source: {'metadata' if metadata.get('sip_trunk_id') else 'environment'})")
    else:
        logger.warning("⚠️ No SIP trunk ID found in metadata or environment")

    # Check if we're in console mode (mock_room is used for console testing)
    is_console_mode = ctx.room.name == "mock_room" or not metadata.get("phone_number")

    if is_console_mode:
        logger.info("🖥️  Running in CONSOLE MODE - skipping SIP and API calls")
        phone_number = "console_user"
    # if not phone_number:
    #     logger.critical(
    #         "No phone number found in metadata or conversation data. Shutting down."
    #     )
    #     ctx.shutdown()
    #     return

    participant_identity = phone_number

    # Send initial status update (skip in console mode)
    if not is_console_mode:
        asyncio.create_task(api_client.send_call_status(
            room_name=ctx.room.name,
            phone_number=phone_number,
            status="starting",
            metadata={"source": conversation_manager.conversation_source},
        ))

    # Load VAD
    vad = silero.VAD.load()

    # Create TTS instance (only used with text-based LLMs, not with Realtime models)
    tts = cartesia.TTS(
        model="sonic-2",
        language="hi",
        voice="95d51f79-c397-46f9-b49a-23763d3eaa2d",
        # max_buffer_size=1000000,
        # emotion=["positivity:high"],c
    )
    
    # tts=elevenlabs.TTS(
    #     model="eleven_v3",
    #     language="hi",
    #     voice_id="ulZgFXalzbrnPUGQGs0S",
    # )

    # Create agent
    agent = OutboundCaller(
        conversation_manager=conversation_manager,
        room_name=ctx.room.name,
        phone_number=phone_number,
    )
    logger.info(
        f"Agent created. Conversation source: {conversation_manager.conversation_source}"
    )

    session = AgentSession(
        preemptive_generation=True,
        vad=vad,
        # allow_interruptions=False,
        # 5 s of mutual silence → user is considered "away" → triggers reprompt
        user_away_timeout=5.0,
        # stt=elevenlabs.STT(language_code="hi"),
        # noise_cancellation=True,
        stt=deepgram.STT(
            language="hi",
            # endpointing_ms=500,  # 500ms of silence to detect end of speech (helps with turn-taking)
        ),
        # stt=speechmatics.STT(language="hi"),
        # llm=google.LLM(model="gemini-2.0-flash"),
        llm=openai.LLM(model="gpt-4.1", max_completion_tokens=500),
    #     llm=openai.LLM.with_cerebras(
    #     model="qwen-3-32b",
    #     tool_choice="none",
    #     # reasoning_effort="high",
    # ),
        tts=tts,
        # Minimum interruption duration: How long the user must speak (in seconds) to interrupt the agent
        # If user speaks for less than this duration, the agent will continue speaking and ignore the interruption
        # Default is 0.5 seconds. Increase this value to make the agent less interruptible.
        min_interruption_duration=3,  # User must speak for at least 0.8 seconds to interrupt the agent
        min_interruption_words=3,
        # Optional: Also set minimum words required for interruption
        # min_interruption_words=3,  # User must speak at least 3 words to interrupt
    )

    # Set the session reference in the agent so it can generate replies
    agent._agent_session = session
    # Set the run context reference for silence detection
    agent._run_context = ctx
    
    
    # -------------------------------------------------
    # Reprompt when user is silent for >5 s
    # -------------------------------------------------
    @session.on("user_state_changed")
    def _user_state_handler(event):
        # event.new_state can be: 'speaking', 'listening', or 'away'
        if event.new_state == "away":
            # Use asyncio.create_task for async callback
            asyncio.create_task(agent._on_user_away(session))

    # Check if we're in dev mode (only enable metrics in dev mode)
    is_dev_mode = "dev" in sys.argv
    
    # Initialize metrics collection (only in dev mode)
    usage_collector = None
    latency_tracker = {
        "eou_delay": None,
        "llm_ttft": None,
        "tts_ttfb": None,
        "total_latency": None,
        "latencies": []  # Store all conversation latencies
    }
    
    if is_dev_mode:
        usage_collector = metrics.UsageCollector()
        logger.info("📊 Metrics collection enabled (dev mode)")

    @session.on("metrics_collected")
    def _on_metrics_collected(ev: MetricsCollectedEvent):
        """Handle metrics collected event - log metrics and track usage."""
        try:
            # Log the metrics using LiveKit's helper
            metrics.log_metrics(ev.metrics)

            # Collect metrics for usage summary (only in dev mode)
            if is_dev_mode and usage_collector:
                usage_collector.collect(ev.metrics)

            # Track latency components for conversation latency calculation
            for metric in ev.metrics:
                metric_type = type(metric).__name__

                if metric_type == "EOUMetrics":
                    latency_tracker["eou_delay"] = metric.end_of_utterance_delay
                    logger.info(f"📊 EOU Delay: {metric.end_of_utterance_delay:.3f}s")

                elif metric_type == "LLMMetrics":
                    latency_tracker["llm_ttft"] = metric.ttft
                    logger.info(f"📊 LLM Metrics - TTFT: {metric.ttft:.3f}s, Tokens: {metric.total_tokens}, TPS: {metric.tokens_per_second:.1f}")

                elif metric_type == "TTSMetrics":
                    latency_tracker["tts_ttfb"] = metric.ttfb
                    logger.info(f"📊 TTS Metrics - TTFB: {metric.ttfb:.3f}s, Audio Duration: {metric.audio_duration:.2f}s")

                # Calculate total conversation latency when all components are available
                if (latency_tracker["eou_delay"] is not None and
                    latency_tracker["llm_ttft"] is not None and
                    latency_tracker["tts_ttfb"] is not None):

                    total = (latency_tracker["eou_delay"] +
                            latency_tracker["llm_ttft"] +
                            latency_tracker["tts_ttfb"])

                    latency_tracker["total_latency"] = total
                    latency_tracker["latencies"].append(total)

                    logger.info(f"⚡ Total Conversation Latency: {total:.3f}s (EOU: {latency_tracker['eou_delay']:.3f}s + LLM TTFT: {latency_tracker['llm_ttft']:.3f}s + TTS TTFB: {latency_tracker['tts_ttfb']:.3f}s)")

                    # Reset for next turn
                    latency_tracker["eou_delay"] = None
                    latency_tracker["llm_ttft"] = None
                    latency_tracker["tts_ttfb"] = None

        except Exception as e:
            logger.error(f"❌ Error processing metrics: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

    async def write_transcript():
        current_date = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Manually construct transcript data from session history
        transcript_items = []
        # session.history is a ChatContext - use .items to access the messages
        for item in session.history.items:
            role = getattr(item, "role", "unknown")
            content = getattr(item, "content", "")
            # Handle content as list or string
            if isinstance(content, list):
                content_text = " ".join(content)
            else:
                content_text = str(content)

            transcript_items.append({
                "role": role,
                "content": content_text,
                "timestamp": getattr(item, "timestamp", None)
            })

        transcript_data = {"items": transcript_items}

        # Save JSON transcript
        filename_json = f"/tmp/transcript_{ctx.room.name}_{current_date}.json"
        with open(filename_json, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, indent=2, ensure_ascii=False)

        # Also create a readable transcript
        filename_txt = f"/tmp/transcript_{ctx.room.name}_{current_date}.txt"
        lines = []
        for item in transcript_items:
            role = item.get("role", "unknown").capitalize()
            text = item.get("content", "")
            lines.append(f"{role}: {text}")

        with open(filename_txt, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        # Send transcript via API
        try:
            # Send the transcript data as a simple JSON string
            asyncio.create_task(api_client.send_transcript(
                room_name=ctx.room.name,
                phone_number=phone_number,
                speaker="system",
                text=json.dumps(transcript_data, indent=2),
                is_final=True,
                metadata={
                    "type": "session_transcript",
                    "readable_transcript": "\n".join(lines),
                    "timestamp": current_date,
                    "transcript_format": "json",
                },
            ))
            logger.info(f"Transcript for {ctx.room.name} sent via API successfully.")
        except Exception as e:
            logger.error(f"Failed to send transcript via API for {ctx.room.name}: {e}")

    ctx.add_shutdown_callback(write_transcript)

    # Add shutdown callback to handle call completion
    async def on_shutdown():
        """Handle call completion when session ends."""
        try:
            if not agent.call_ended:
                agent.call_ended = True
                agent.session_closing = True  # Mark session as closing
                
                # Cancel any running silence detection tasks
                if agent.silence_timer_task and not agent.silence_timer_task.done():
                    agent.silence_timer_task.cancel()
                    try:
                        await agent.silence_timer_task
                    except asyncio.CancelledError:
                        pass
                    logger.debug("Cancelled silence detection task on shutdown")

                # Calculate call duration
                duration = None
                if agent.call_start_time:
                    duration = int((time.time() - agent.call_start_time) * 1000)

                logger.info(
                    f"Session shutting down for room {ctx.room.name}, duration: {duration}ms"
                )

                # Send completed status with retry mechanism and wait for it to complete
                try:
                    s3_url = f"https://91w.s3.ap-south-1.amazonaws.com/aicaller/{ctx.room.name}.ogg"
                    result = await api_client.send_call_status_with_retry(
                        room_name=ctx.room.name,
                        phone_number=phone_number,
                        status="completed",
                        duration=duration,
                        s3_url=s3_url,
                    )

                    if result:
                        logger.info(f"✅ API request completed successfully: {result}")
                        # Add a delay to ensure the request is fully processed
                        await asyncio.sleep(2)
                    else:
                        logger.warning(
                            f"⚠️ API request failed after retries, but continuing with shutdown"
                        )
                        # Still wait a bit even if the request failed
                        await asyncio.sleep(1)

                except Exception as api_error:
                    logger.error(
                        f"❌ Error sending completed status to API: {api_error}"
                    )
                    # Still wait a bit even if there was an error
                    await asyncio.sleep(1)

                logger.info(f"✅ Shutdown callback completed successfully")
            else:
                logger.info(f"Call already ended, skipping shutdown callback")
        except Exception as e:
            logger.error(f"❌ Error in shutdown callback: {e}")
            import traceback

            logger.error(f"Traceback: {traceback.format_exc()}")
        finally:
            # Close API session AFTER all requests are complete
            await api_client.close()
            logger.info(f"✅ API client session closed")

    async def log_usage():
        """Log usage metrics summary at the end of the session."""
        # Only log metrics in dev mode
        if not is_dev_mode or not usage_collector:
            return
            
        try:
            summary = usage_collector.get_summary()
            logger.info("=" * 80)
            logger.info("📊 USAGE METRICS SUMMARY")
            logger.info("=" * 80)

            # Log summary in structured format
            if summary:
                # Handle UsageSummary object (not a dict)
                if hasattr(summary, '__dict__'):
                    # It's an object with attributes
                    for key, value in vars(summary).items():
                        logger.info(f"  {key}: {value}")
                elif hasattr(summary, 'items'):
                    # It's a dict-like object
                    for key, value in summary.items():
                        logger.info(f"  {key}: {value}")
                else:
                    # Fallback: try to convert to string
                    logger.info(f"  Summary: {summary}")

            # Log latency statistics
            if latency_tracker["latencies"]:
                latencies = latency_tracker["latencies"]
                avg_latency = sum(latencies) / len(latencies)
                min_latency = min(latencies)
                max_latency = max(latencies)

                logger.info("")
                logger.info("⚡ CONVERSATION LATENCY STATISTICS")
                logger.info(f"  Average: {avg_latency:.3f}s")
                logger.info(f"  Min: {min_latency:.3f}s")
                logger.info(f"  Max: {max_latency:.3f}s")
                logger.info(f"  Total turns: {len(latencies)}")

            logger.info("=" * 80)

            # Send metrics summary to API
            if not is_console_mode:
                # Convert summary to dict if it's an object
                usage_dict = summary
                if hasattr(summary, '__dict__'):
                    usage_dict = vars(summary)
                elif not hasattr(summary, 'items'):
                    # If it's not dict-like, try to convert to dict
                    usage_dict = dict(summary) if hasattr(summary, '__iter__') else str(summary)
                
                asyncio.create_task(api_client.send_conversation(
                    room_name=ctx.room.name,
                    phone_number=phone_number,
                    speaker="system",
                    message="Metrics Summary",
                    metadata={
                        "type": "metrics_summary",
                        "usage": usage_dict,
                        "latency_stats": {
                            "average": avg_latency if latency_tracker["latencies"] else None,
                            "min": min_latency if latency_tracker["latencies"] else None,
                            "max": max_latency if latency_tracker["latencies"] else None,
                            "total_turns": len(latencies) if latency_tracker["latencies"] else 0
                        }
                    }
                ))

        except Exception as e:
            logger.error(f"❌ Error logging usage metrics: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")

    ctx.add_shutdown_callback(log_usage)
    ctx.add_shutdown_callback(write_transcript)
    ctx.add_shutdown_callback(on_shutdown)

    # Set up event handlers to track user input for silence detection
    @session.on("user_input_transcribed")
    def on_user_input_transcribed(event):
        """Handle when user input is transcribed - update bot state."""
        try:
            if hasattr(event, 'text') and event.text:
                user_input = event.text.strip()
                logger.info(f"🗣️ User said: '{user_input}'")

                # Update bot state - user is speaking
                agent.bot_state = "USER_IS_SPEAKING"
                agent.last_user_input_time = time.time()
                agent.re_engagement_attempts = 0  # Reset re-engagement attempts when user speaks

                # Track question answered (increment counter when user provides substantive input)
                # Skip simple acknowledgments and greetings
                simple_responses = ["hello", "hi", "haan", "yes", "ok", "okay", "theek hai", "bilkul", "sahi hai"]
                user_input_lower = user_input.lower().strip()
                
                # Only count if it's a substantive response (more than just a simple acknowledgment)
                # Check if input is longer than 3 characters and not just a simple word
                if (len(user_input_lower) > 3 and 
                    user_input_lower not in simple_responses and
                    not user_input_lower.startswith("haan") and
                    not user_input_lower.startswith("nahi")):
                    agent.questions_answered_count += 1
                    logger.info(f"📊 Questions answered count: {agent.questions_answered_count} (min threshold: {agent.min_questions_before_note})")

                # Detect language from user input
                detected_language = agent._detect_language(user_input)

                # Handle language switch confirmation if pending
                if agent.language_switch_requested:
                    asyncio.create_task(agent._handle_language_switch_request(ctx, user_input))

                # If language switched, update settings
                if agent.language_switched:
                    logger.info(f"🔄 Language switched to {detected_language.upper()}")
                    agent.language_switched = False
        except Exception as e:
            logger.error(f"Error processing user input for state tracking: {e}")
    
    @session.on("agent_state_changed")
    def on_agent_state_changed(event):
        """Track agent state changes."""
        try:
            if hasattr(event, 'state'):
                logger.debug(f"🤖 Agent state changed: {event.state}")
        except Exception as e:
            logger.error(f"Error handling agent state change: {e}")

    # Start session with error handling
    try:
        logger.info("🚀 Starting agent session...")
        await session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(noise_cancellation=None),
            room_output_options=RoomOutputOptions(
                transcription_enabled=True,
                sync_transcription=False,  # Send transcriptions as soon as available
            ),
        )
        logger.info("✅ Agent session started successfully")
    except Exception as e:
        logger.error(f"❌ CRITICAL: Failed to start agent session: {e}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")

        # Send failed status
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name,
                phone_number=phone_number,
                status="failed",
                error_message=f"Session start failed: {str(e)}",
            ))

        # Shutdown and return
        ctx.shutdown()
        return
    


    try:
        # SIP credentials - these should be configured in the SIP trunk
        # in your LiveKit Cloud dashboard, not passed per-call

        # Only create SIP participant if not in console mode
        if not is_console_mode:
            if not sip_trunk_id:
                logger.error("❌ Cannot create SIP participant: No SIP trunk ID available")
                asyncio.create_task(api_client.send_call_status(
                    room_name=ctx.room.name,
                    phone_number=phone_number,
                    status="failed",
                    error_message="No SIP trunk ID provided in metadata or environment",
                ))
                ctx.shutdown()
                return

            logger.info(f"📞 Creating SIP participant with trunk ID: {sip_trunk_id}")
            try:
                await ctx.api.sip.create_sip_participant(
                    api.CreateSIPParticipantRequest(
                        room_name=ctx.room.name,
                        sip_trunk_id=sip_trunk_id,
                        sip_call_to=phone_number,
                        participant_identity=participant_identity,
                        wait_until_answered=False,
                    )
                )
                logger.info("✅ SIP participant created successfully")
            except Exception as sip_error:
                logger.error(f"❌ Failed to create SIP participant: {sip_error}")
                asyncio.create_task(api_client.send_call_status(
                    room_name=ctx.room.name,
                    phone_number=phone_number,
                    status="failed",
                    error_message=f"SIP creation failed: {str(sip_error)}",
                ))
                raise  # Re-raise to be caught by outer try-except



            # Wait for participant with timeout
            try:
                logger.info("⏳ Waiting for participant to join...")
                
                # Manual wait for participant using polling + event-based approach
                participant = None
                participant_event = asyncio.Event()
                event_handler = None
                
                def check_participant():
                    """Check if participant is already in the room"""
                    nonlocal participant
                    for p in ctx.room.remote_participants.values():
                        if p.identity == participant_identity:
                            participant = p
                            participant_event.set()
                            return True
                    return False
                
                # Check immediately in case participant already joined
                if check_participant():
                    logger.info(f"✅ Participant {participant.identity} already in room.")
                else:
                    # Set up event listener for participant connected
                    def on_participant_connected(p: rtc.RemoteParticipant):
                        nonlocal participant
                        if p.identity == participant_identity:
                            participant = p
                            participant_event.set()
                    
                    event_handler = on_participant_connected
                    ctx.room.on("participant_connected", event_handler)
                    
                    # Polling fallback: check every 0.5 seconds
                    start_time = time.time()
                    timeout = 30.0
                    
                    while participant is None and (time.time() - start_time) < timeout:
                        # Check if participant joined
                        if check_participant():
                            break
                        
                        # Wait for event or timeout
                        try:
                            await asyncio.wait_for(participant_event.wait(), timeout=0.5)
                            break
                        except asyncio.TimeoutError:
                            # Continue polling
                            participant_event.clear()
                            continue
                    
                    # Clean up event listener
                    if event_handler:
                        try:
                            ctx.room.off("participant_connected", event_handler)
                        except:
                            pass
                
                if participant is None:
                    raise asyncio.TimeoutError("Participant did not join within timeout")
                
                logger.info(f"✅ Participant {participant.identity} joined the room.")
            except asyncio.TimeoutError:
                logger.error("❌ Timeout waiting for participant to join")
                asyncio.create_task(api_client.send_call_status(
                    room_name=ctx.room.name,
                    phone_number=phone_number,
                    status="failed",
                    error_message="Participant join timeout",
                ))
                raise

            # Generate initial greeting with error handling
            try:
                logger.info("👋 Generating initial greeting...")
                await asyncio.wait_for(
                    session.generate_reply(instructions="Greet the user and offer to help them"),
                    timeout=15.0  # 15 second timeout
                )
                logger.info("✅ Initial greeting sent successfully")
            except asyncio.TimeoutError:
                logger.warning("⚠️ Timeout generating initial greeting - continuing anyway")
                # Don't fail the call, just log and continue
            except Exception as greeting_error:
                logger.warning(f"⚠️ Error generating initial greeting: {greeting_error}")
                # Don't fail the call, just log and continue
        else:
            logger.info("Console mode: Skipping SIP participant creation")
            # await session_started_task

        # Send participant joined status (only if not in console mode)
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name,
                phone_number=phone_number,
                status="participant_joined",
                participant_id=participant.identity,
            ))

        # Set up LiveKit session event handlers for transcriptions
        def on_conversation_item_added(event):
            """Handle when a conversation item is added to the session history."""
            logger.info(f"📝 Conversation item added: {type(event)}")

        def on_user_input_transcribed(event):
            """Handle when user input is transcribed."""
            logger.info(f"📝 User input transcribed: {type(event)}")
            
            # Extract user input text for language detection
            try:
                if hasattr(event, 'text') and event.text:
                    user_input = event.text.strip()
                    logger.info(f"🗣️ User said: '{user_input}'")
                    
                    # Detect language from user input
                    detected_language = agent._detect_language(user_input)
                    
                    # If language switched, update settings
                    if agent.language_switched:
                        logger.info(f"🔄 Language switched to {detected_language.upper()}")
                        # Note: In a real implementation, you might want to update the session here
                        # For now, the language preference is handled in the instructions
                        agent.language_switched = False
                        
            except Exception as e:
                logger.error(f"Error processing user input for language detection: {e}")

        # Register event handlers (commented out to avoid errors for now)
        # session.on("conversation_item_added", on_conversation_item_added)
        # session.on("user_input_transcribed", on_user_input_transcribed)

        # Listen for participant disconnection with detailed logging
        @ctx.room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            disconnect_reason = getattr(participant, 'disconnect_reason', 'Unknown')
            logger.warning(f"⚠️ Participant disconnected: {participant.identity}")
            logger.info(f"   Disconnect reason: {disconnect_reason}")
            logger.info(f"   Participant kind: {getattr(participant, 'kind', 'Unknown')}")

            # Log SIP-specific information if available
            if hasattr(participant, 'attributes'):
                sip_status = participant.attributes.get('sip.callStatus', 'N/A')
                logger.info(f"   SIP call status: {sip_status}")

            # Note: completed status will be sent by shutdown callback

        # Monitor connection state changes for debugging
        @ctx.room.on("connection_state_changed")
        def on_connection_state_changed(state):
            logger.info(f"🔌 Connection state changed to: {state}")
            if state == "disconnected":
                logger.error("❌ Connection lost - room disconnected")
            elif state == "reconnecting":
                logger.warning("🔄 Connection lost - attempting to reconnect...")
            elif state == "connected":
                logger.info("✅ Connection established/restored")

        # Send in-progress status (skip in console mode)
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name, phone_number=phone_number, status="in_progress"
            ))

        # For Realtime models, the agent will start speaking based on its instructions
        # No need to explicitly prompt - the model handles conversation initiation
        if not is_console_mode:
            logger.info("🎤 Agent ready - Realtime model will start conversation naturally")

    except api.TwirpError as e:
        # Log complete error details
        logger.error(f"=== COMPLETE TWIRP ERROR DETAILS ===")
        logger.error(f"Error Type: {type(e).__name__}")
        logger.error(f"Error Message: {e.message}")
        logger.error(f"Error Code: {getattr(e, 'code', 'N/A')}")
        logger.error(f"Error Metadata: {e.metadata}")
        logger.error(f"Error Details: {getattr(e, 'details', 'N/A')}")
        logger.error(f"Full Error Object: {e}")
        logger.error(f"=== END TWIRP ERROR DETAILS ===")

        # Send failed status with complete error info
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name,
                phone_number=phone_number,
                status="failed",
                error_message=f"SIP Error: {e.message} | Metadata: {e.metadata} | Code: {getattr(e, 'code', 'N/A')}",
            ))

        ctx.shutdown()

    except Exception as e:
        # Catch-all for any other unexpected errors
        # DON'T shutdown - try to keep the call alive
        logger.error(f"❌ Unexpected error in entrypoint: {type(e).__name__} - {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")

        # Send error status but don't shut down
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name,
                phone_number=phone_number,
                status="error",
                error_message=f"Non-critical error: {str(e)}",
            ))

        # Log but don't shutdown - let the call continue
        logger.warning("⚠️ Error occurred but keeping call alive for recovery")


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="outbound-caller",  # REQUIRED for agent dispatch to work
        )
    )
