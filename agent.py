# --- SSL Patch (keep at top) ---
import ssl
import certifi
import os
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", certifi.where())
_ssl_ctx = ssl.create_default_context(cafile=certifi.where())
# ----------------------------------------------------------------

import time
import json
import logging
import asyncio
import traceback
from typing import Dict, Any
import numpy as np
import aiohttp
from dotenv import load_dotenv

from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    WorkerOptions,
    RoomInputOptions,
    cli,
    function_tool,
)
from livekit.plugins import cartesia, deepgram, openai, silero

from recording_manager import RecordingManager
load_dotenv(dotenv_path=".env.local")
from pyrnnoise import RNNoise
from livekit.agents import AgentSession, vad
from pyrnnoise import RNNoise
ctx: JobContext | None = None

logger = logging.getLogger("outbound-caller")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)
# ──────────────────────────────
# TOP OF FILE – CORRECT IMPORTS + GLOBAL DENOISER
# ──────────────────────────────
import numpy as np
from livekit import rtc  # ← THIS IS THE CORRECT IMPORT FOR AudioFrame
from pyrnnoise import RNNoise

# LiveKit Agents uses 48 kHz internally for inbound audio frames
_rnnoise = RNNoise(sample_rate=48000)

# ──────────────────────────────
# Full Denoising VAD + Stream wrapper (used in production Indian call centers today)
# ──────────────────────────────
class DenoisingVAD(vad.VAD):
    def __init__(self, base_vad: vad.VAD):
        super().__init__(capabilities=base_vad.capabilities)
        self._base_vad = base_vad

    def stream(self) -> "vad.VADStream":
        return DenoisingVADStream(self._base_vad.stream())

class DenoisingVADStream(vad.VADStream):
    def __init__(self, base_stream: vad.VADStream):
        # Pass the wrapped VAD (self) to the parent
        super().__init__(vad=base_stream._vad)
        self._base_stream = base_stream

    async def apush_frame(self, frame: rtc.AudioFrame):
        # Denoise in-place (10 ms = 480 samples @ 48 kHz)
        samples = np.frombuffer(frame.data, dtype=np.int16)
        denoised, _ = _rnnoise.process_frame(samples)
        frame.data = denoised.tobytes()

        # Forward clean frame to original Silero
        await self._base_stream.apush_frame(frame)

    async def aflush(self):
        await self._base_stream.aflush()

    def __aiter__(self):
        return self._base_stream.__aiter__()

    # ← THIS IS THE MISSING METHOD THAT CAUSED THE CRASH
    async def _main_task(self) -> None:
        await self._base_stream._main_task()
# ===================================================================
#  Global API Client (singleton)
# ===================================================================
class CallTrackingAPI:
    def __init__(self):
        self.base = os.getenv("API_BASE_URL", "https://callerapi.91wheels.com/api")
        self.session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if not self.session or self.session.closed:
            self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15))
        return self.session

    async def send_status_retry(self, **data) -> bool:
        for attempt in range(3):
            try:
                async with (await self._get_session()).post(
                    f"{self.base}/call-tracking/status", json=data, timeout=10
                ) as resp:
                    if resp.status in (200, 201):
                        return True
            except Exception as e:
                logger.warning(f"Status send attempt {attempt + 1}/3 failed: {e}")
                await asyncio.sleep(2 ** attempt)
        return False


api_client = CallTrackingAPI()


# ===================================================================
#  Prompt Builder — Fixed & Robust
# ===================================================================
class PromptBuilder:
    @staticmethod
    def build(conv_data: Dict[str, Any], variables: Dict[str, str]) -> str:
        # New format: identity + task_and_goals
        if conv_data.get("identity") and conv_data.get("task_and_goals"):
            parts = [conv_data["identity"].strip()]

            if style := conv_data.get("style"):
                tone = style.get("tone", "")
                lang_mix = style.get("language_mix", "")
                if tone or lang_mix:
                    parts.append(f"Tone: {tone}\nLanguage Mix: {lang_mix}".strip())

            for guideline in conv_data.get("response_guidelines", []):
                parts.append(f"• {guideline}")

            parts.append("""
=== CONVERSATION FLOW ===
1. START: Say only "Hello" (nothing else).
2. WAIT: Let the user respond.
3. LAUNCH: As soon as the user speaks, immediately begin the survey with the [Introduction] script.
""")

            # Build survey flow
            flow_lines = ["\n=== SURVEY FLOW ===\n"]
            first_script = True

            for section_key, section in conv_data["task_and_goals"].items():
                # Handle section title
                title = section.get("title", section_key.replace("_", " ").title())
                flow_lines.append(f"\n[{title}]")

                # Handle script block
                if script := section.get("script"):
                    substituted = script
                    for k, v in variables.items():
                        substituted = substituted.replace(f"{{{k}}}", str(v))
                    if first_script:
                        flow_lines.append(f"(START HERE after user speaks):\n{substituted}\n")
                        first_script = False
                    else:
                        flow_lines.append(substituted)

                # Handle questions
                if questions := section.get("questions"):
                    for q in questions:
                        text = q.get("text", "")
                        for k, v in variables.items():
                            text = text.replace(f"{{{k}}}", str(v))
                        flow_lines.append(f"Question: {text}")

            parts.append("\n".join(flow_lines))

            # Critical rules — never remove
            critical_rules = """
=== CRITICAL RULES (NEVER BREAK THESE) ===
- Always speak in natural, feminine Hindi/Hinglish (use: kar rahi hoon, sakti hoon, bata rahi hoon)
- Say "note kar rahi hoon" maximum 3 times total, and only after 4+ questions answered
- Never say "bahut shukriya" — only "shukriya"
- Never repeat yourself if interrupted in the first 2 sentences
- Skip any question if the answer was already given naturally
- Always acknowledge interruptions briefly, then smoothly continue
- For complaints: Empathize → "Main yeh senior team ko escalate kar dungi" → continue survey
"""
            parts.append(critical_rules.strip())
            return "\n\n".join(parts)

        # Fallback: old format
        base = conv_data.get("instructions", "You are a helpful Hindi-speaking female agent.")
        for k, v in variables.items():
            base = base.replace(f"{{{k}}}", str(v))
        return base.strip()


# ===================================================================
#  Outbound Caller Agent — Fully Fixed
# ===================================================================
class OutboundCaller(Agent):
    def __init__(self, prompt: str, conv_data: Dict, variables: Dict, room_name: str, phone: str):
        super().__init__(instructions=prompt)
        self.conv_data = conv_data
        self.variables = variables
        self.vars = self._build_vars()
        self.room_name = room_name
        self.phone = phone
        self.start_time = time.time()
        self.call_ended = False
        self._recording_manager: RecordingManager | None = None
        self._session = None  # Will be set in entrypoint
        self._reprompt_task = None  # Track reprompt tasks
        self._reprompt_count = 0  # Track how many times we've reprompted
        self._max_reprompts = 2  # Maximum reprompt attempts

    def _build_vars(self) -> Dict[str, str]:
        d = self.conv_data.get("dial_info", {})
        a = self.conv_data.get("agent_info", {})
        v = self.conv_data.get("vehicle_info", {})
        return {
            "sir_madam": "Sir" if d.get("gender", "").lower() == "male" else "Madam",
            "customer_name": d.get("name", "Customer"),
            "model_name": v.get("model", "vehicle"),
            "agent_name": a.get("name", "Priya"),
        }

    async def say(self, text: str):
        if self._session:
            try:
                await self._session.say(text)
            except Exception as e:
                logger.warning(f"Failed to say: {text[:50]}... | Error: {e}")

    async def handle_interruption(self, text: str) -> bool:
        handlers = self.conv_data.get("interruption_handlers", {}).get("categories", {})
        lower = text.lower()
        for category in handlers.values():
            for trigger in category.get("triggers", []):
                if trigger.lower() in lower:
                    response = category.get("responses", {})
                    if not response:
                        return False
                    # Pick first response
                    resp_text = next(iter(response.values())).get("text", "")
                    for k, v in self.vars.items():
                        resp_text = resp_text.replace(f"{{{k}}}", v)
                    await self.say(resp_text)
                    return True
        return False

    # Internal method — called by external tool
    async def _perform_hangup(self):
        if self.call_ended:
            return
        self.call_ended = True

        try:
            await self.say("Thank you for your time, aapka din shubh rahe!")
        except Exception as e:
            logger.warning(f"Goodbye message failed: {e}")

        duration_ms = int((time.time() - self.start_time) * 1000)

        # Get recording URL safely
        s3_url = None
        if self._recording_manager and self._recording_manager.is_enabled():
            s3_url = self._recording_manager.get_recording_url(self.room_name)

        await api_client.send_status_retry(
            room_name=self.room_name,
            phone_number=self.phone,
            status="completed",
            duration=duration_ms,
            s3_url=s3_url,
        )

        # Delete room
        try:
            job = ctx  # Will be bound in tool
            await job.api.room.delete_room(api.DeleteRoomRequest(room=job.room.name))
            logger.info("Room deleted")
        except Exception as e:
            logger.error(f"Failed to delete room: {e}")

    @function_tool(description="End the call gracefully when survey is complete or user wants to disconnect.")
    async def hangup_call(self):
        """Called by LLM when ready to end the call."""
        logger.info("LLM triggered hangup_call tool")
        await self._perform_hangup()

    async def _on_user_away(self):
        """
        Called when user has been silent for user_away_timeout seconds.
        Sends a gentle reminder to check if the user is still on the line.
        """
        # Prevent multiple simultaneous reprompts
        if self._reprompt_task and not self._reprompt_task.done():
            logger.debug("Reprompt already in progress, skipping...")
            return
        
        # Check if we've exceeded max reprompts
        if self._reprompt_count >= self._max_reprompts:
            logger.warning(f"Max reprompts ({self._max_reprompts}) reached, ending call")
            await self._perform_hangup()
            return
        
        self._reprompt_count += 1
        logger.info(f"🔇 User silent >{5}s → sending reprompt (attempt {self._reprompt_count}/{self._max_reprompts})")
        
        # Build reprompt message based on count
        if self._reprompt_count == 1:
            reprompt = "Sir, aap line pe hain? Aapko meri awaaz aa rahi hai?"
        else:
            reprompt = "Sir, kya aap sunai de raha hai? Main yahan hoon."
        
        try:
            await self.say(reprompt)
            logger.info("✅ Reprompt sent successfully")
        except Exception as e:
            logger.error(f"Failed to send reprompt: {e}")


# ===================================================================
#  Entrypoint — Clean & Robust
# ===================================================================
async def entrypoint(job_ctx: JobContext):
    global ctx  # For hangup tool access (safe in worker context)
    ctx = job_ctx

    await job_ctx.connect()
    room_name = job_ctx.room.name

    # Initialize recording
    recording_manager = RecordingManager()
    if recording_manager.is_enabled():
        await recording_manager.start_recording(room_name)
        logger.info("Recording started")
    else:
        logger.info("Recording disabled")

    # Load metadata
    metadata = json.loads(job_ctx.job.metadata or "{}")
    phone = metadata.get("phone_number", "console_user")

    # Load conversation JSON
    conv_id = metadata.get("conversation_id", 0)
    conv_file = f"conversation_{conv_id}.json"
    try:
        with open(conv_file, "r", encoding="utf-8") as f:
            conv_data = json.load(f)
        logger.info(f"Loaded: {conv_file}")
    except FileNotFoundError:
        with open("conversation_0.json", "r", encoding="utf-8") as f:
            conv_data = json.load(f)
        logger.warning(f"{conv_file} not found → using conversation_0.json")

    # Build variables
    dial_info = conv_data.get("dial_info", {}).copy()
    vehicle_info = conv_data.get("vehicle_info", {}).copy()

    if "dial_info" in metadata:
        dial_info.update(metadata["dial_info"])
    if "vehicle_info" in metadata:
        vehicle_info.update(metadata["vehicle_info"])

    variables = {
        "sir_madam": "Sir" if dial_info.get("gender", "").lower() == "male" else "Madam",
        "customer_name": dial_info.get("name", "Customer"),
        "model_name": vehicle_info.get("model", "vehicle"),
        "on_road_price": vehicle_info.get("price", "₹85,000"),
        "city_name": dial_info.get("city", "your city"),
        "agent_name": conv_data.get("agent_info", {}).get("name", "Priya"),
    }

    prompt = PromptBuilder.build(conv_data, variables)
    logger.debug(f"Prompt built ({len(prompt)} chars)")

    agent = OutboundCaller(prompt, conv_data, variables, room_name, phone)
    agent._recording_manager = recording_manager
    
    _base_silero_vad = silero.VAD.load()   # ← This is the official way now
    denoising_vad = DenoisingVAD(_base_silero_vad)

    # === Create Agent Session ===
    session = AgentSession(
        preemptive_generation=True,
        vad=denoising_vad,
        user_away_timeout=5,
        stt=deepgram.STT(
            language="hi",
            # endpointing_ms=500,
        ),
        llm=openai.LLM(model="gpt-4.1"),
        tts=cartesia.TTS(
            model="sonic-2",
            voice="95d51f79-c397-46f9-b49a-23763d3eaa2d",
            language="hi",
        ),
        min_interruption_words=2,
        min_interruption_duration=0.7,
        )

    # Set session reference BEFORE starting
    agent._session = session
    # === Create SIP Participant (if real call) ===
    if phone != "console_user":
        sip_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")
        if not sip_trunk_id:
            logger.error("SIP_OUTBOUND_TRUNK_ID missing → falling back to console mode")
        else:
            try:
                logger.info(f"Dialing {phone} via SIP...")
                await job_ctx.api.sip.create_sip_participant(
                    api.CreateSIPParticipantRequest(
                        room_name=room_name,
                        sip_trunk_id=sip_trunk_id,
                        sip_call_to=phone,
                        participant_identity=phone,
                        wait_until_answered=False,
                    )
                )

                # Wait for user to join with timeout
                participant_joined = False
                logger.info("Waiting for participant to join...")
                
                for attempt in range(40):
                    await asyncio.sleep(1)
                    for p in job_ctx.room.remote_participants.values():
                        if p.identity == phone:
                            logger.info(f"✅ User answered and joined (attempt {attempt + 1}/40)")
                            participant_joined = True
                            break
                    if participant_joined:
                        break
                
                if not participant_joined:
                    logger.warning("User did not answer within 40s → ending call")
                    await api_client.send_status_retry(
                        room_name=room_name,
                        phone_number=phone,
                        status="no_answer",
                        duration=0,
                    )
                    return

            except Exception as e:
                logger.error(f"SIP participant creation failed: {e}")
                traceback.print_exc()
                await api_client.send_status_retry(
                    room_name=room_name,
                    phone_number=phone,
                    status="failed",
                    duration=0,
                    error=str(e),
                )
                return

    # === Set up User Away Event Handler ===
    @session.on("user_state_changed")
    def on_user_state_changed(event):
        """
        Handle user state changes.
        event.new_state can be: 'speaking', 'listening', or 'away'
        """
        try:
            if event.new_state == "away":
                logger.info(f"👤 User state changed to: {event.new_state}")
                # User has been silent for user_away_timeout seconds
                asyncio.create_task(agent._on_user_away())
            elif event.new_state == "speaking":
                # Reset reprompt count when user speaks
                agent._reprompt_count = 0
                logger.debug("User is speaking - reprompt count reset")
        except Exception as e:
            logger.error(f"Error handling user state change: {e}")

    # === Start Agent Session ===
    try:
        # Start session - this will handle the conversation
        logger.info("Starting agent session...")
        await session.start(
            agent=agent,
            room=job_ctx.room,
            room_input_options=RoomInputOptions(
            )
        )
        logger.info("Agent session started successfully")

    except Exception as e:
        logger.error(f"Failed to start agent session: {e}")
        traceback.print_exc()
        
        # Send failed status
        await api_client.send_status_retry(
            room_name=room_name,
            phone_number=phone,
            status="failed",
            duration=0,
            error=str(e),
        )
        
        # Attempt graceful cleanup
        try:
            await agent._perform_hangup()
        except:
            pass


if __name__ == "__main__":
    cli.run_app(
        WorkerOptions(
            entrypoint_fnc=entrypoint,
            agent_name="outbound-caller",
        )
    )
