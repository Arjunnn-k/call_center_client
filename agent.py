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


import os
import time
import asyncio
import json
import logging
import aiohttp
from datetime import datetime
from typing import Any, Dict, Optional, List, AsyncIterable
from dotenv import load_dotenv
from livekit.plugins import ultravox, google
from opentelemetry import trace
# from openai.types.beta.realtime.session import TurnDetection, InputAudioTranscription
from google.genai.types import Modality
from google.genai import types
from livekit import rtc, api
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
)
from livekit.agents import metrics, MetricsCollectedEvent
from livekit.plugins import openai, cartesia
# from livekit.plugins.turn_detector.multilingual import MultilingualModel
from livekit.plugins import silero
# Load environment variables from .env.local for local development
load_dotenv(dotenv_path=".env.local")

logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)

outbound_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")


class ConversationManager:
    """Manages conversation data, loading from local conversation_flexible.json file with metadata fallback support."""

    def __init__(self):
        self.conversation_data = None
        self.conversation_source = None

    async def get_conversation_data(
        self, metadata: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Loads conversation data from local conversation_flexible.json file
        """
        # Load directly from conversation_flexible.json file
        file_data = self._load_from_file()
        if file_data:
            self.conversation_data = file_data
            self.conversation_source = "file"
            logger.info("Loaded conversation data from conversation_flexible.json file")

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

    def _load_from_file(self, file_path: str = None) -> Optional[Dict[str, Any]]:
        # Priority order:
        # 1. Explicit file_path parameter
        # 2. CONVERSATION_FILE environment variable
        # 3. conversation_flexible.json (new flexible format)
        # 4. conversation_flexible.json (legacy format)

        if file_path:
            # Explicit path provided
            paths_to_try = [file_path]
        elif os.getenv("CONVERSATION_FILE"):
            # Environment variable set
            paths_to_try = [os.getenv("CONVERSATION_FILE")]
        else:
            # Auto-detect: try flexible first, then legacy
            paths_to_try = ["conversation_flexible.json"]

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
            "API_BASE_URL", "https://callerapi.91wheels.com/api"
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
            self.session.close()


# Global API client instance
api_client = CallTrackingAPI()


class AudioTimingTracker:
    """Tracks audio timing metrics like silence, speech, and turn transitions using OpenTelemetry."""

    def __init__(self):
        self.tracer = trace.get_tracer(__name__)
        self.session_start_time = None

    def start_session(self):
        self.session_start_time = time.time()
        with self.tracer.start_as_current_span("audio_session_start") as span:
            span.set_attribute("session.start_time", self.session_start_time)

    async def end_session(self):
        if self.session_start_time:
            session_duration = time.time() - self.session_start_time
            with self.tracer.start_as_current_span("audio_session_end") as span:
                span.set_attribute("session.end_time", time.time())
                span.set_attribute("session.duration", session_duration)
            logger.info(f"Session ended. Duration: {session_duration:.2f}s")


# Global timing tracker instance
audio_tracker = AudioTimingTracker()


class OutboundCaller(Agent):
    def __init__(
        self,
        *,
        conversation_manager: ConversationManager,
        room_name: str,
        phone_number: str,
        skip_initial_greeting: bool = False,
        preloaded_greeting_audio: dict = None,
    ):
        self.conversation_manager = conversation_manager
        self.room_name = room_name
        self.phone_number = phone_number
        self.skip_initial_greeting = skip_initial_greeting
        self.greeting_played = False
        self.preloaded_greeting_audio = preloaded_greeting_audio  # Store preloaded audio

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

        instructions = self._build_instructions(
            agent_info,
            dial_info,
            vehicle_info,
            conv_data.get("conversation_scenarios", []),
        )

        super().__init__(instructions=instructions)
        self.participant: rtc.RemoteParticipant | None = None
        self.call_start_time = None
        self.call_ended = False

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
            ctx.session.generate_reply(instructions=ack_message)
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
                ctx.session.generate_reply(instructions=confirm_message)
            except Exception as e:
                logger.error(f"Error sending language switch confirmation: {e}")
                
        elif any(deny in user_input_lower for deny in ["no", "nahi", "nahin", "cancel", "mat karo"]):
            # User denied language switch
            self.language_switch_requested = None
            logger.info("🔄 Language switch denied by user")
            
            # Send denial acknowledgment
            deny_message = "Theek hai, main Hindi mein hi baat karti rahungi. Aapki Honda inquiry ke baare mein kaise help kar sakti hoon?"
            
            try:
                ctx.session.generate_reply(instructions=deny_message)
            except Exception as e:
                logger.error(f"Error sending language switch denial: {e}")
        else:
            # Ask for confirmation
            if self.language_switch_requested == "en":
                confirm_message = "Kya aap chahte hain ki main English mein baat karu? Please say 'yes' or 'no'."
            else:
                confirm_message = "Kya aap chahte hain ki main Hindi mein baat karu? Please say 'yes' or 'no'."
            
            try:
                ctx.session.generate_reply(instructions=confirm_message)
            except Exception as e:
                logger.error(f"Error asking for language switch confirmation: {e}")

    def _build_instructions(
        self, agent_info, dial_info, vehicle_info, scenarios=None
    ) -> str:
        """Builds the comprehensive initial prompt for the LLM using data from conversation_flexible.json."""
        variables = {
            "sir_madam": "Sir" if dial_info.get("gender") == "male" else "Madam",
            "agent_name": agent_info.get("name", "Agent"),
            "agent_gender": agent_info.get("gender", "female"),
            "customer_name": dial_info.get("name", "Customer"),
            "vehicle_model": vehicle_info.get("model", "Vehicle"),
            "model_name": vehicle_info.get("model", "Honda Vehicle"),
            "mr_mrs": "Mr." if dial_info.get("gender") == "male" else "Mrs.",
            "on_road_price": vehicle_info.get("price", "₹85,000"),
            "city_name": dial_info.get("city", ""),
        }

        # Get the base instructions from conversation_flexible.json
        base_instructions = self.conversation_manager.conversation_data.get("instructions", "")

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

        # Add greeting instructions if greeting was preloaded
        if self.skip_initial_greeting:
            greeting_status = """

=== CRITICAL: USE PRELOADED GREETING FUNCTION ===
**IMPORTANT**: You have a function tool called `speak_preloaded_greeting` that speaks the opening greeting with ZERO latency using pre-synthesized audio.

**FIRST ACTION WHEN CALL STARTS:**
1. IMMEDIATELY call the `speak_preloaded_greeting()` function tool
2. This will speak: "Namaste, main Honda two-wheelers se Priya bol rahi hoon. Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"
3. After calling the function, WAIT for customer response
4. DO NOT speak the greeting yourself - let the function handle it

**AFTER THE FUNCTION RETURNS:**
- Wait silently for the customer's response
- When they respond (e.g., "haanji", "yes", "boliye"), proceed to CONFIRM_NAME step
- Continue conversation naturally from there

**YOU MUST NOT:**
- Manually say the greeting text yourself
- Greet the customer without using the function tool
- Say "Namaste" on your own

Use the `speak_preloaded_greeting()` function tool as your very first action.
"""
            base_instructions = base_instructions + greeting_status

        # Check if we have the new intent-based structure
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
            intent_guide_lines.append("• Generate natural, conversational responses, not robotic scripts\n")

            # Add only essential flow guidance (condensed)
            flow_guidance = self.conversation_manager.conversation_data.get("conversation_flow_guidance", {})
            if flow_guidance:
                important_notes = flow_guidance.get("important_notes", [])
                if important_notes and len(important_notes) > 0:
                    intent_guide_lines.append("\n=== KEY REMINDERS ===\n")
                    # Only include first 3 most important notes
                    for note in important_notes[:3]:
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
        Returns True if successful, False otherwise.
        """
        for attempt in range(max_retries):
            try:
                await asyncio.wait_for(
                    ctx.session.generate_reply(instructions=instructions),
                    timeout=30.0
                )
                return True
            except asyncio.TimeoutError:
                logger.warning(f"Timeout generating reply on attempt {attempt + 1}/{max_retries}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1)  # Brief delay before retry
                    continue
                else:
                    logger.error("Failed to generate reply after all retries")
                    return False
            except Exception as e:
                logger.error(f"Error generating reply: {type(e).__name__} - {e}")
                return False
        return False

    async def _handle_error(self, ctx: RunContext, error_type: str, context: str = ""):
        """A centralized error handler that generates a fallback response."""
        logger.warning(f"Handling error: {error_type}, context: {context}")
        variables = self._get_variables()
        script_id = f"ERROR_{error_type.upper()}"
        if script_id not in self.conversation_manager.conversation_data.get(
            "agent_scripts", {}
        ):
            script_id = "ERROR_TECHNICAL_ISSUE"

        error_response = self.conversation_manager.get_agent_script(
            script_id, variables=variables
        )
        ctx.session.generate_reply(instructions=error_response)

    # @function_tool()
    # async def use_agent_script(self, ctx: RunContext, script_id: str):
    #     """Use a specific agent script from the conversation data to reply to the user.
    #     Args:
    #         script_id: The ID of the script to use (e.g., 'GREETING_PERMISSION', 'FINAL_CLOSING').
    #     """
    #     logger.info(f"Using agent script: {script_id}")

    #     try:
    #         variables = await self._get_variables()
    #         message = self.conversation_manager.get_agent_script(
    #             script_id, variables=variables
    #         )

    #         # Use the safe generate reply method with retries
    #         success = await self._safe_generate_reply(ctx, message)

    #         if success:
    #             # Log the message
    #             await self.log_agent_message(message, script_id)
    #             return f"Used script {script_id}."
    #         else:
    #             # Fallback to error script
    #             logger.error(f"Failed to generate reply for script {script_id}, using fallback")
    #             try:
    #                 error_message = self.conversation_manager.get_agent_script(
    #                     "ERROR_TECHNICAL_ISSUE", variables=variables
    #                 )
    #                 await self._safe_generate_reply(ctx, error_message)
    #             except Exception as e:
    #                 logger.error(f"Failed to generate fallback response: {e}")
    #             return f"Script {script_id} failed, used fallback."

    #     except Exception as e:
    #         logger.error(f"Error using script {script_id}: {e}")
    #         return f"Error using script {script_id}: {str(e)}"

    # @function_tool()
    # async def find_dealership_by_pincode(self, ctx: RunContext, pincode: str):
    #     """Find Honda dealership location by pincode using internet search.
    #     Args:
    #         pincode: The pincode to search for (e.g., '400054', '411001').
    #     Returns:
    #         Dictionary containing dealership information found via internet search.
    #     """
    #     try:
    #         # Use internet search to find Honda dealerships near the pincode
    #         search_query = f"Honda dealership near pincode {pincode} India"
            
    #         # Generate a response asking the LLM to search for dealership information
    #         search_instructions = f"""
    #         Please search the internet for Honda dealerships near pincode {pincode} in India.
    #         Look for:
    #         - Dealership name
    #         - Complete address
    #         - Contact information if available
    #         - Distance from the pincode area
            
    #         Provide the most relevant and up-to-date information found.
    #         """
            
    #         await self._safe_generate_reply(ctx, search_instructions)
            
    #         logger.info(f"Searching for Honda dealerships near pincode {pincode}")
    #         return {"search_query": search_query, "pincode": pincode, "search_completed": True}

    #     except Exception as e:
    #         variables = await self._get_variables()
    #         error_message = self.conversation_manager.get_agent_script(
    #             "ERROR_TECHNICAL_ISSUE", variables=variables
    #         )
    #         await self._safe_generate_reply(ctx, error_message)
    #         logger.error(f"Unexpected error in find_dealership_by_pincode: {e}")
    #         return None

    # @function_tool()
    # async def find_dealership_by_city(self, ctx: RunContext, city: str):
    #     """Find Honda dealership location by city using internet search.
    #     Args:
    #         city: The city name to search for (e.g., 'Mumbai', 'Pune').
    #     Returns:
    #         Dictionary containing dealership information found via internet search.
    #     """
    #     try:
    #         # Use internet search to find Honda dealerships in the city
    #         search_query = f"Honda dealership in {city} India"
            
    #         # Generate a response asking the LLM to search for dealership information
    #         search_instructions = f"""
    #         Please search the internet for Honda dealerships in {city}, India.
    #         Look for:
    #         - Dealership name
    #         - Complete address
    #         - Contact information if available
    #         - Operating hours
    #         - Services offered
            
    #         Provide the most relevant and up-to-date information found.
    #         """
            
    #         await self._safe_generate_reply(ctx, search_instructions)
            
    #         logger.info(f"Searching for Honda dealerships in {city}")
    #         return {"search_query": search_query, "city": city, "search_completed": True}

    #     except Exception as e:
    #         variables = await self._get_variables()
    #         error_message = self.conversation_manager.get_agent_script(
    #             "ERROR_TECHNICAL_ISSUE", variables=variables
    #         )
    #         await self._safe_generate_reply(ctx, error_message)
    #         logger.error(f"Unexpected error in find_dealership_by_city: {e}")
    #         return None
    
    @function_tool
    async def detected_answering_machine(self):
        """Call this tool if you have detected a voicemail system, AFTER hearing the voicemail greeting"""
        self.session.generate_reply(
            instructions="Leave a voicemail message letting the user know you'll call back later."
        )
        asyncio.sleep(0.5) # Add a natural gap to the end of the voicemail message
        self.hangup_call()

    # @function_tool()
    # async def speak_preloaded_greeting(self, ctx: RunContext):
    #     """
    #     Speak the opening greeting using pre-loaded audio for instant response.
    #     Call this FIRST when the call starts to greet the customer.
    #     The greeting is: "Namaste, main Honda two-wheelers se Priya bol rahi hoon. Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"
    #     """
    #     logger.info("🎯 Function tool called: speak_preloaded_greeting")

    #     try:
    #         if self.preloaded_greeting_audio and self.preloaded_greeting_audio.get("audio_frames"):
    #             # Play the preloaded audio
    #             async def preloaded_audio_gen():
    #                 for frame in self.preloaded_greeting_audio["audio_frames"]:
    #                     yield frame

    #             await ctx.session.say(
    #                 text=self.preloaded_greeting_audio["text"],
    #                 audio=preloaded_audio_gen(),
    #                 allow_interruptions=True,
    #                 add_to_chat_ctx=True
    #             )

    #             self.greeting_played = True
    #             logger.info("✅ Preloaded greeting played via function tool - zero latency!")
    #             return "Greeting spoken successfully. Wait for customer response."
    #         else:
    #             # Fallback: generate greeting normally
    #             logger.warning("⚠️ No preloaded greeting available, using normal TTS")
    #             await ctx.session.generate_reply(
    #                 instructions="Say the opening greeting: Namaste, main Honda two-wheelers se Priya bol rahi hoon. Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"
    #             )
    #             return "Greeting spoken (via TTS). Wait for customer response."

    #     except Exception as e:
    #         logger.error(f"❌ Error in speak_preloaded_greeting: {e}")
    #         import traceback
    #         logger.error(f"Traceback: {traceback.format_exc()}")
    #         return f"Error speaking greeting: {str(e)}"

    @function_tool()
    async def view_session_history_debug(self, ctx: RunContext):
        """Debug function to view session history during the call."""
        try:
            # Get the session from the context
            session = ctx.session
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


def prewarm_fnc(proc):
    """
    Prewarm function to pre-load heavy components before handling jobs.
    This significantly reduces first-call latency by pre-loading VAD and TTS.
    """
    logger.info("🔥 Prewarming: Loading VAD and initializing TTS...")

    # Pre-load VAD (this is the heavy operation that benefits most from prewarming)
    proc.userdata["vad"] = silero.VAD.load()
    logger.info("✅ VAD loaded")

    # Store the greeting text for later synthesis
    # Note: We can't pre-synthesize here because TTS.synthesize() is async
    # But we prepare the text and TTS will warm up on first use
    greeting_text = "Namaste, main Honda two-wheelers se Priya bol rahi hoon. Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?"

    proc.userdata["greeting_text"] = greeting_text
    logger.info("✅ Greeting text prepared")

    logger.info("🔥 Prewarming complete!")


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

    audio_tracker.start_session()

    metadata = json.loads(ctx.job.metadata) if ctx.job.metadata else {}

    # Log all metadata information received
    logger.info("=" * 80)
    logger.info("METADATA RECEIVED BY AGENT")
    logger.info("=" * 80)
    logger.info(f"Raw metadata string: {ctx.job.metadata}")
    logger.info(f"Parsed metadata: {json.dumps(metadata, indent=2, ensure_ascii=False)}")
    logger.info(f"Metadata keys: {list(metadata.keys())}")
    
    # Log specific metadata fields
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

    # Get prewarmed VAD if available, otherwise load it
    vad = ctx.proc.userdata.get("vad") if ctx.proc.userdata.get("vad") else silero.VAD.load()

    # Create TTS instance
    tts = cartesia.TTS(
        model="sonic-2",
        language="hi",
        voice="95d51f79-c397-46f9-b49a-23763d3eaa2d",
        # emotion=["positivity:high"],
    )

    # Pre-synthesize the greeting BEFORE participant joins (reduces first response latency)
    greeting_text = ctx.proc.userdata.get("greeting_text")
    preloaded_greeting = None
    if greeting_text:
        logger.info("🚀 Pre-synthesizing greeting before call starts...")
        try:
            # Synthesize greeting and collect frames
            audio_frames = []
            synthesis_stream = tts.synthesize(greeting_text)
            async for synthesized_audio in synthesis_stream:
                # Each synthesized_audio is a SynthesizedAudio object with a .frame attribute
                audio_frames.append(synthesized_audio.frame)

            preloaded_greeting = {
                "text": greeting_text,
                "audio_frames": audio_frames
            }
            logger.info(f"✅ Pre-synthesized greeting: {len(audio_frames)} audio frames ready")
        except Exception as e:
            logger.warning(f"⚠️ Failed to pre-synthesize greeting: {e}")
            import traceback
            logger.warning(f"Traceback: {traceback.format_exc()}")

    # Create agent with preloaded greeting
    will_use_preloaded_greeting = preloaded_greeting is not None
    agent = OutboundCaller(
        conversation_manager=conversation_manager,
        room_name=ctx.room.name,
        phone_number=phone_number,
        skip_initial_greeting=will_use_preloaded_greeting,
        preloaded_greeting_audio=preloaded_greeting,  # Pass preloaded audio to agent
    )
    logger.info(
        f"Agent created. Conversation source: {conversation_manager.conversation_source}"
    )

    session = AgentSession(
        preemptive_generation=True,
        vad=vad,
        # llm=google.realtime.RealtimeModel(
        #     voice="Kore",
        #     model="gemini-2.5-flash-native-audio-preview-09-2025",
        #     language="hi-IN",
        #     # modalities=[Modality.TEXT],
        #     # _gemini_tools=[types.GoogleSearch(), types.GoogleMaps()],
        # ),
        llm=openai.realtime.RealtimeModel(
            model="gpt-4o-mini-realtime-preview",
            # language="hi",
            modalities=["text"],
        ),
        tts=tts,
    )
    
    async def write_transcript():
        current_date = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Save JSON transcript
        filename_json = f"/tmp/transcript_{ctx.room.name}_{current_date}.json"
        transcript_data = session.history.to_dict()
        with open(filename_json, "w", encoding="utf-8") as f:
            json.dump(transcript_data, f, indent=2, ensure_ascii=False)

        # Also create a readable transcript
        filename_txt = f"/tmp/transcript_{ctx.room.name}_{current_date}.txt"
        lines = []
        for item in transcript_data.get("items", []):
            role = item.get("role", "unknown").capitalize()
            # content is a list, join just in case
            text = " ".join(item.get("content", []))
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

    ctx.add_shutdown_callback(write_transcript)
    ctx.add_shutdown_callback(on_shutdown)
    ctx.add_shutdown_callback(audio_tracker.end_session)

    # session_started_task = asyncio.create_task(
    await session.start(
            agent=agent,
            room=ctx.room,
            room_input_options=RoomInputOptions(noise_cancellation=None),
            room_output_options=RoomOutputOptions(
                transcription_enabled=True,
                sync_transcription=False,  # Send transcriptions as soon as available
            ),
        )
    # )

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
            await ctx.api.sip.create_sip_participant(
                api.CreateSIPParticipantRequest(
                    room_name=ctx.room.name,
                    sip_trunk_id=sip_trunk_id,
                    sip_call_to=phone_number,
                    participant_identity=participant_identity,
                    wait_until_answered=False,
                )
            )

            # await session_started_task
            participant = await ctx.wait_for_participant(identity=participant_identity)
            logger.info(f"Participant {participant.identity} joined the room.")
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

        # Listen for participant disconnection (for logging only)
        @ctx.room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            logger.info(f"Participant disconnected: {participant.identity}")
            # Note: completed status will be sent by shutdown callback
            
        usage_collector = metrics.UsageCollector()

        # Send in-progress status (skip in console mode)
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=ctx.room.name, phone_number=phone_number, status="in_progress"
            ))

        # The agent will automatically call speak_preloaded_greeting() function tool
        # when the call starts (as instructed in agent instructions)
        # No need to manually play greeting here
        if preloaded_greeting:
            logger.info("✅ Preloaded greeting ready - agent will use function tool to play it")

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
        asyncio.create_task(api_client.send_call_status(
            room_name=ctx.room.name,
            phone_number=phone_number,
            status="failed",
            error_message=f"SIP Error: {e.message} | Metadata: {e.metadata} | Code: {getattr(e, 'code', 'N/A')}",
        ))

        ctx.shutdown()


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            prewarm_fnc=prewarm_fnc,  # Pre-load components for faster first calls
            num_idle_processes=2,  # Keep 2 warm processes ready to handle calls immediately
            agent_name="outbound-caller",  # REQUIRED for agent dispatch to work
        )
    )
