# --- SSL Patch (keep at top) ---
import ssl
import certifi
import os
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", certifi.where())
_ssl_ctx = ssl.create_default_context(cafile=certifi.where())
# ----------------------------------------------------------------

import logging

# try:
#     import newrelic.agent
#     config_path = os.environ.get(
#         "NEW_RELIC_CONFIG_FILE",
#         "/home/appuser/newrelic.ini",  # fallback
#     )
#     newrelic.agent.initialize(config_path, environment="production")
#     logging.info(":white_tick: New Relic initialized with config: %s", config_path)
# except Exception as e:
#     logging.exception(":warning: New Relic initialization failed, continuing without it")

from livekit.plugins import  silero, turn_detector
import time
import json
import asyncio
import traceback
import base64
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
from livekit.plugins import cartesia, deepgram, openai, silero, elevenlabs, google
from llm_http_logger import make_logged_openai_client, get_in_memory_logs_for_tag

#cartesia forIA : Text to speech
#deepgram for : STT
#OPENAI/Google  for : LLM
from recording_manager import RecordingManager

from llm_logger import LoggingLLM


# Load environment variables - try .env.local first, then .env as fallback
env_loaded = load_dotenv(dotenv_path=".env.local")
if not env_loaded:
    # Try .env as fallback
    load_dotenv(dotenv_path=".env")

from livekit.agents import AgentSession, vad, metrics
from livekit.agents.voice import MetricsCollectedEvent
ctx: JobContext | None = None

logger = logging.getLogger("outbound-caller")
# Log after logger is defined
if env_loaded:
    logger.info("✅ Loaded environment variables from .env.local")
else:
    logger.warning("⚠️ .env.local not found, using .env or system environment variables")
logger.setLevel(logging.INFO)
# Ensure all handlers also use INFO level
for handler in logger.handlers:
    handler.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)
# ──────────────────────────────
# TOP OF FILE – CORRECT IMPORTS + GLOBAL DENOISER
# ──────────────────────────────
import numpy as np
from livekit import rtc  # ← THIS IS THE CORRECT IMPORT FOR AudioFrame

# Try to import pyrnnoise, make it optional
try:
    from pyrnnoise import RNNoise
    _rnnoise = RNNoise(sample_rate=48000)
    RNNOISE_AVAILABLE = True
    logger.info("✅ pyrnnoise (RNNoise) loaded successfully")
except ImportError:
    _rnnoise = None
    RNNOISE_AVAILABLE = False
    logger.warning("⚠️ pyrnnoise not available - noise cancellation will be disabled")

# ──────────────────────────────
# Full Denoising VAD + Stream wrapper (used in production Indian call centers today)
# ──────────────────────────────
class DenoisingVAD(vad.VAD):
    def __init__(self, base_vad: vad.VAD):
        super().__init__(capabilities=base_vad.capabilities)
        self._base_vad = base_vad

    def stream(self) -> "vad.VADStream":
        base_stream = self._base_vad.stream()
        return DenoisingVADStream(base_stream, self._base_vad)

class DenoisingVADStream(vad.VADStream):
    def __init__(self, base_stream: vad.VADStream, base_vad: vad.VAD):
        # Pass the base VAD instance to the parent (not the stream's internal _vad)
        super().__init__(vad=base_vad)
        self._base_stream = base_stream

    async def apush_frame(self, frame: rtc.AudioFrame):
        # Denoise in-place (10 ms = 480 samples @ 48 kHz) if available
        if RNNOISE_AVAILABLE and _rnnoise is not None:
            samples = np.frombuffer(frame.data, dtype=np.int16)
            denoised, _ = _rnnoise.process_frame(samples)
            frame.data = denoised.tobytes()
        # If RNNoise not available, pass through without denoising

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
#  Conversation Data Cache (with TTL)
# ===================================================================
class ConversationCache:
    """Thread-safe cache for conversation data with TTL."""

    def __init__(self, default_ttl: int = 300):  # 5 minutes default TTL
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._timestamps: Dict[str, float] = {}
        self._lock = asyncio.Lock()
        self.default_ttl = default_ttl
        self.cache_hits = 0
        self.cache_misses = 0

    def _is_expired(self, key: str) -> bool:
        """Check if cache entry is expired."""
        if key not in self._timestamps:
            return True
        age = time.time() - self._timestamps[key]
        return age > self.default_ttl

    async def get(self, brand_id: str, conv_id: int) -> Dict[str, Any] | None:
        """Get cached conversation data if available and not expired."""
        cache_key = f"{brand_id}:{conv_id}"

        async with self._lock:
            if cache_key in self._cache and not self._is_expired(cache_key):
                self.cache_hits += 1
                logger.info(f"✅ Cache HIT for brand={brand_id}, conv={conv_id} (hits={self.cache_hits}, misses={self.cache_misses})")
                return self._cache[cache_key].copy()

            self.cache_misses += 1
            logger.info(f"❌ Cache MISS for brand={brand_id}, conv={conv_id} (hits={self.cache_hits}, misses={self.cache_misses})")
            return None

    async def set(self, brand_id: str, conv_id: int, data: Dict[str, Any]):
        """Store conversation data in cache."""
        cache_key = f"{brand_id}:{conv_id}"

        async with self._lock:
            self._cache[cache_key] = data.copy()
            self._timestamps[cache_key] = time.time()
            logger.info(f"💾 Cached conversation data for brand={brand_id}, conv={conv_id}")

    async def invalidate(self, brand_id: str = None, conv_id: int = None):
        """Invalidate cache entries. If no params, clear all."""
        async with self._lock:
            if brand_id is None and conv_id is None:
                self._cache.clear()
                self._timestamps.clear()
                logger.info("🗑️ Cleared entire cache")
            else:
                cache_key = f"{brand_id}:{conv_id}"
                if cache_key in self._cache:
                    del self._cache[cache_key]
                    del self._timestamps[cache_key]
                    logger.info(f"🗑️ Invalidated cache for brand={brand_id}, conv={conv_id}")

    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        return {
            "hits": self.cache_hits,
            "misses": self.cache_misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cached_entries": len(self._cache)
        }

# Global conversation cache instance
conversation_cache = ConversationCache(default_ttl=300)  # 5 minutes TTL

# ===================================================================
#  Component Latency Tracker (for STT/LLM/TTS analysis)
# ===================================================================
class ComponentLatencyTracker:
    """Track latencies for STT, LLM, and TTS components."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self._user_stopped_time = None
        self._user_transcript_time = None
        self._llm_input_time = None
        self._llm_output_time = None
        self._tts_start_time = None
        self._turn_count = 0

        # Accumulate metrics
        self.stt_latencies = []
        self.llm_latencies = []
        self.tts_latencies = []
        self.total_latencies = []

        # Track all events for debugging
        self._events = []

    async def mark_user_stopped_speaking(self):
        """User stopped speaking - start STT timer."""
        async with self._lock:
            self._user_stopped_time = time.time()
            self._events.append(("user_stopped", self._user_stopped_time))
            logger.info("⏱️ [LATENCY] User stopped speaking - STT timer started")

    async def mark_user_transcript_received(self, text: str):
        """User transcript received - calculate STT latency."""
        async with self._lock:
            self._user_transcript_time = time.time()
            self._events.append(("transcript_received", self._user_transcript_time))

            # Calculate STT latency
            if self._user_stopped_time:
                stt_latency = (self._user_transcript_time - self._user_stopped_time) * 1000
                self.stt_latencies.append(stt_latency)
                logger.info(f"⏱️ [LATENCY] STT: {stt_latency:.0f}ms | \"{text[:50]}...\"")
            else:
                logger.info(f"⏱️ [LATENCY] Transcript received but no user_stopped_time set")

    async def mark_llm_input(self):
        """LLM input sent - start LLM timer."""
        async with self._lock:
            self._llm_input_time = time.time()
            self._events.append(("llm_input", self._llm_input_time))
            logger.info("⏱️ [LATENCY] LLM input - timer started")

    async def mark_llm_output(self, text: str):
        """LLM output received - calculate LLM latency."""
        async with self._lock:
            self._llm_output_time = time.time()
            self._events.append(("llm_output", self._llm_output_time))

            # Calculate LLM latency - use llm_input_time if available, otherwise fall back to transcript_time
            if self._llm_input_time:
                llm_latency = (self._llm_output_time - self._llm_input_time) * 1000
                self.llm_latencies.append(llm_latency)
                logger.info(f"⏱️ [LATENCY] LLM: {llm_latency:.0f}ms | \"{text[:50]}...\"")
                # Reset for next turn
                self._llm_input_time = None
            elif self._user_transcript_time:
                llm_latency = (self._llm_output_time - self._user_transcript_time) * 1000
                self.llm_latencies.append(llm_latency)
                logger.info(f"⏱️ [LATENCY] LLM (from transcript): {llm_latency:.0f}ms | \"{text[:50]}...\"")
            else:
                logger.info(f"⏱️ [LATENCY] LLM output received but no input time set")

    async def mark_tts_start(self, text: str):
        """TTS started - calculate TTS latency and total latency."""
        async with self._lock:
            self._tts_start_time = time.time()
            self._events.append(("tts_start", self._tts_start_time))
            self._turn_count += 1

            # Calculate TTS latency
            if self._llm_output_time:
                tts_latency = (self._tts_start_time - self._llm_output_time) * 1000
                self.tts_latencies.append(tts_latency)
                logger.info(f"⏱️ [LATENCY] TTS: {tts_latency:.0f}ms")

                # Calculate total latency (user stopped speaking → agent starts speaking)
                if self._user_stopped_time:
                    total_latency = (self._tts_start_time - self._user_stopped_time) * 1000
                    self.total_latencies.append(total_latency)

                    # Log comprehensive breakdown in one line
                    stt = self.stt_latencies[-1] if self.stt_latencies else 0
                    llm = self.llm_latencies[-1] if self.llm_latencies else 0
                    logger.info(f"📊 [TURN {self._turn_count}] STT={stt:.0f}ms + LLM={llm:.0f}ms + TTS={tts_latency:.0f}ms = {total_latency:.0f}ms")

                    # Reset timing markers for next turn
                    self._user_stopped_time = None
                    self._user_transcript_time = None
                else:
                    logger.info(f"⏱️ [LATENCY] TTS started but no user_stopped_time (greeting or interrupt)")
            else:
                logger.info(f"⏱️ [LATENCY] TTS started but no LLM output time (manual say)")

    def get_stats(self) -> dict:
        """Get average latency statistics."""
        def avg(lst):
            return sum(lst) / len(lst) if lst else 0

        stats = {
            "avg_stt_ms": round(avg(self.stt_latencies), 1),
            "avg_llm_ms": round(avg(self.llm_latencies), 1),
            "avg_tts_ms": round(avg(self.tts_latencies), 1),
            "avg_total_ms": round(avg(self.total_latencies), 1),
            "turns": len(self.total_latencies),
            "stt_samples": len(self.stt_latencies),
            "llm_samples": len(self.llm_latencies),
            "tts_samples": len(self.tts_latencies),
        }

        # Log detailed stats for debugging
        logger.info(f"📊 [LATENCY] Final stats: {stats}")

        return stats

# ===================================================================
#  Transcript Logger (for debugging)
# ===================================================================
class TranscriptLogger:
    """Logs all conversation transcripts with timing information for debugging."""

    def __init__(self, room_name: str):
        self.room_name = room_name
        self.transcript_history = []
        self.start_time = time.time()
        self._lock = asyncio.Lock()
        self._turn_count = 0
        self._last_event_time = time.time()

    def _get_timestamp(self) -> float:
        """Get elapsed time since conversation started."""
        return time.time() - self.start_time

    def _get_delta(self) -> float:
        """Get time since last event."""
        now = time.time()
        delta = now - self._last_event_time
        self._last_event_time = now
        return delta

    async def log_user_speech_start(self):
        """Log when user starts speaking."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "user_speech_start",
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_user_speech_end(self):
        """Log when user stops speaking."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "user_speech_end",
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_user_transcript(self, text: str):
        """Log user's transcribed speech (STT output)."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "user_transcript",
                "speaker": "user",
                "text": text,
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_llm_input(self, messages: list):
        """Log what goes INTO the LLM."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()

            # Extract text from messages
            llm_input_text = ""
            if isinstance(messages, list):
                for msg in messages[-3:]:  # Last 3 messages for context
                    if isinstance(msg, dict):
                        role = msg.get("role", "unknown")
                        content = msg.get("content", "")
                        llm_input_text += f"[{role}]: {content}\n"

            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "llm_input",
                "messages": messages[-3:] if isinstance(messages, list) else str(messages)[:500],  # Limit size
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_llm_output(self, text: str):
        """Log what comes OUT of the LLM."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "llm_output",
                "speaker": "assistant",
                "text": text,
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_agent_speech_start(self, text: str):
        """Log when agent starts speaking (TTS input)."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "agent_speech_start",
                "speaker": "agent",
                "text": text,
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

    async def log_agent_speech_end(self):
        """Log when agent finishes speaking."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": "agent_speech_end",
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)

            # Increment turn count after agent finishes
            self._turn_count += 1

    async def log_event(self, event_name: str, data: dict = None):
        """Log a custom event."""
        async with self._lock:
            elapsed = self._get_timestamp()
            delta = self._get_delta()
            entry = {
                "timestamp": elapsed,
                "delta": delta,
                "event": event_name,
                "data": data,
                "turn": self._turn_count,
            }
            self.transcript_history.append(entry)
            logger.debug(f"📌 Event: {event_name}")

    def save_to_file(self):
        """Save transcript history to JSON file."""
        try:
            filename = f"transcript_{self.room_name}_{int(time.time())}.json"
            transcript_data = {
                "room_name": self.room_name,
                "total_duration": self._get_timestamp(),
                "total_turns": self._turn_count,
                "transcript": self.transcript_history
            }

            with open(filename, "w", encoding="utf-8") as f:
                json.dump(transcript_data, f, indent=2, ensure_ascii=False)
            logger.info(f"💾 Transcript saved to {filename}")
            return filename, transcript_data
        except Exception as e:
            logger.error(f"❌ Failed to save transcript: {e}")
            return None, None

    async def upload_to_s3(self, filename: str) -> str | None:
        """Upload transcript to S3 bucket."""
        try:
            import boto3
            from botocore.exceptions import ClientError

            # S3 configuration (same bucket as recordings)
            bucket_name = os.getenv("AWS_S3_BUCKET", "91w")
            s3_key = f"aicaller/transcripts/{os.path.basename(filename)}"

            # Create S3 client
            s3_client = boto3.client('s3')

            # Upload file
            s3_client.upload_file(
                filename,
                bucket_name,
                s3_key,
                ExtraArgs={'ContentType': 'application/json'}
            )

            # Generate S3 URL
            s3_url = f"https://{bucket_name}.s3.ap-south-1.amazonaws.com/{s3_key}"
            logger.info(f"☁️ Transcript uploaded to S3: {s3_url}")
            return s3_url

        except ClientError as e:
            logger.error(f"❌ S3 upload failed: {e}")
            return None
        except Exception as e:
            logger.error(f"❌ Error uploading to S3: {e}")
            return None

    def get_summary(self) -> dict:
        """Get summary statistics."""
        user_turns = len([e for e in self.transcript_history if e.get("event") == "user_transcript"])
        agent_turns = len([e for e in self.transcript_history if e.get("event") == "agent_speech_start"])
        total_duration = self._get_timestamp()

        return {
            "room_name": self.room_name,
            "total_duration": f"{total_duration:.2f}s",
            "total_turns": self._turn_count,
            "user_turns": user_turns,
            "agent_turns": agent_turns,
            "total_events": len(self.transcript_history)
        }

# ===================================================================
#  Global API Client (singleton)
# ===================================================================
class CallTrackingAPI:
    def __init__(self):
        self.api_base_url = os.getenv("API_BASE_URL", "http://localhost:6011/api")
        self.api_timeout = 10  # seconds
        self.session: aiohttp.ClientSession | None = None

    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create HTTP session."""
        if self.session is None or self.session.closed:
            connector = aiohttp.TCPConnector(
                limit=10,
                force_close=False,
                keepalive_timeout=30,
                enable_cleanup_closed=True
            )
            self.session = aiohttp.ClientSession(
                connector=connector,
                timeout=aiohttp.ClientTimeout(total=self.api_timeout),
                # headers={"Content-Type": "application/json"},
            )
            logger.info(f"Created new HTTP session for API calls to {self.api_base_url}")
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


            async with session.post(url, json=payload) as response:
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(f"✅ Call status sent: {status} for {room_name}")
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
            logger.error(f"Traceback: {traceback.format_exc()}")
        except ConnectionError as e:
            logger.error(f"❌ ConnectionError sending call status to {url}: {e}")
        except Exception as e:
            logger.error(
                f"❌ Unexpected error sending call status to {url}: {type(e).__name__} - {e}"
            )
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
                    return result

            except Exception as e:
                logger.warning(f"❌ Error on attempt {attempt + 1}: {e}")

            if attempt < max_retries - 1:
                wait_time = (attempt + 1) * 2  # Exponential backoff: 2s, 4s, 6s
                logger.info(f"⏳ Retrying in {wait_time} seconds...")
                await asyncio.sleep(wait_time)

        logger.error(f"❌ Failed to send call status after {max_retries} attempts")
        return None

    async def send_transcript(
        self,
        room_name: str,
        phone_number: str,
        transcript_data: dict,
        s3_url: str = None,
    ):
        """Send transcript data to the backend."""
        url = f"{self.api_base_url}/call-tracking/transcript"
        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "transcriptData": transcript_data,
                "s3Url": s3_url,
                "timestamp": str(int(time.time() * 1000)),
            }

            # Remove None values
            payload = {k: v for k, v in payload.items() if v is not None}

            async with session.post(url, json=payload) as response:
                if response.status == 200 or response.status == 201:
                    result = await response.json()
                    logger.info(f"✅ Transcript sent to API for {room_name}")
                    return result
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send transcript to {url}: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError as e:
            logger.error(f"⏱️ Timeout sending transcript to {url} for {room_name}: {e}")
        except aiohttp.ClientError as e:
            logger.error(f"❌ aiohttp ClientError sending transcript to {url}: {type(e).__name__} - {e}")
        except Exception as e:
            logger.error(f"❌ Unexpected error sending transcript to {url}: {type(e).__name__} - {e}")

        return None

    async def close(self):
        """Close the HTTP session."""
        if self.session and not self.session.closed:
            await self.session.close()
            logger.info("✅ API client session closed")

    async def send_llm_logs(
        self,
        room_name: str,
        phone_number: str,
        logs: list[dict],
    ):
        """Send raw LLM call/chunk logs for a call to the backend."""
        url = f"{self.api_base_url}/call-tracking/llm-logs"

        if not logs:
            logger.info(f"ℹ️ No LLM logs to send for room={room_name}")
            return None

        try:
            session = await self._get_session()

            payload = {
                "roomName": room_name,
                "phoneNumber": phone_number,
                "logs": logs,
                "timestamp": str(int(time.time() * 1000)),
            }

            # Remove None values, just in case
            payload = {k: v for k, v in payload.items() if v is not None}

            async with session.post(url, json=payload) as response:
                if response.status in (200, 201):
                    result = await response.json()
                    logger.info(
                        f"✅ LLM logs sent to API for {room_name} (count={len(logs)})"
                    )
                    return result
                else:
                    error_text = await response.text()
                    logger.warning(
                        f"⚠️ Failed to send LLM logs to {url}: "
                        f"HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError as e:
            logger.error(f"⏱️ Timeout sending LLM logs to {url} for {room_name}: {e}")
        except aiohttp.ClientError as e:
            logger.error(
                f"❌ aiohttp ClientError sending LLM logs: {type(e).__name__} - {e}"
            )
        except Exception as e:
            logger.error(
                f"❌ Unexpected error sending LLM logs to {url}: {type(e).__name__} - {e}"
            )
            logger.error(f"Traceback: {traceback.format_exc()}")

        return None

    async def send_llm_logs_file(
        self,
        room_name: str,
        phone_number: str,
        file_path: str,
        compressed: bool = True,
        cleanup_on_success: bool = True,
    ):
        """
        Upload LLM logs as a file using multipart/form-data.

        Args:
            room_name: Room identifier
            phone_number: Phone number
            file_path: Path to the log file (.jsonl or .jsonl.gz)
            compressed: Whether the file is gzip compressed
            cleanup_on_success: Delete file after successful upload
        """
        url = f"{self.api_base_url}/call-tracking/llm-logs/upload"

        try:
            import os

            if not os.path.exists(file_path):
                logger.error(f"❌ Log file not found: {file_path}")
                return None

            file_size = os.path.getsize(file_path)
            logger.info(
                f"📤 Uploading LLM log file: {file_path} ({file_size:,} bytes)"
            )

            session = await self._get_session()

            # Build multipart form-data
            data = aiohttp.FormData()
            data.add_field("roomName", room_name)
            data.add_field("phoneNumber", phone_number)
            data.add_field("compressed", str(compressed).lower())
            data.add_field("timestamp", str(int(time.time() * 1000)))

            filename = os.path.basename(file_path)
            with open(file_path, "rb") as f:
                file_content = f.read()

            data.add_field(
                "file",
                file_content,
                filename=filename,
                content_type="application/gzip" if compressed else "application/x-ndjson",
            )

            # ✅ No headers override here – let aiohttp set multipart/form-data correctly
            timeout = aiohttp.ClientTimeout(total=60)
            async with session.post(url, data=data, timeout=timeout) as response:
                if response.status in (200, 201):
                    result = await response.json()
                    logger.info(
                        f"✅ LLM log file uploaded successfully: {result.get('savedCount', 0)} logs"
                    )

                    if cleanup_on_success:
                        try:
                            os.remove(file_path)
                            logger.info(f"🗑️ Deleted local file: {file_path}")
                        except Exception as e:
                            logger.warning(f"⚠️ Failed to delete file: {e}")

                    return result
                else:
                    error_text = await response.text()
                    logger.error(
                        f"❌ Failed to upload LLM log file: HTTP {response.status} - {error_text}"
                    )
                    return None

        except asyncio.TimeoutError:
            logger.error(f"⏱️ Timeout uploading LLM log file to {url}")
        except Exception as e:
            logger.error(f"❌ Error uploading LLM log file: {type(e).__name__} - {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")

        return None


api_client = CallTrackingAPI()

# ===================================================================
#  Helper function to format JSON for logging (first 10 lines only)
# ===================================================================
def format_json_for_logging(data: Any, max_lines: int = 20) -> str:
    """Format data as JSON and return only first max_lines lines"""
    if data is None:
        return 'None'
    try:
        json_str = json.dumps(data, indent=2, default=str)
        lines = json_str.split('\n')
        if len(lines) <= max_lines:
            return json_str
        else:
            truncated = '\n'.join(lines[:max_lines])
            return f"{truncated}\n... (truncated, showing first {max_lines} of {len(lines)} lines) ..."
    except Exception as e:
        return f"Error formatting data: {e}"

# ===================================================================
#  Prompt Builder — Fixed & Robust
# ===================================================================
class PromptBuilder:
    @staticmethod
    def build(conv_data: Dict[str, Any], variables: Dict[str, str]) -> str:
        # Check if we have response_guidance and intent_responses (new flow-based format)
        response_guidance = conv_data.get("response_guidance", {})
        intent_responses = conv_data.get("intent_responses", {})
        
        # Extract identity - it might be directly in conv_data or nested in instructions/instructions_config
        identity = None
        if "identity" in conv_data:
            identity = conv_data["identity"]
        elif "instructions" in conv_data and isinstance(conv_data["instructions"], dict):
            identity = conv_data["instructions"].get("identity")
        elif "instructions_config" in conv_data and isinstance(conv_data["instructions_config"], dict):
            identity = conv_data["instructions_config"].get("identity")
        
        # Extract style - similar nested structure
        style = None
        if "style" in conv_data:
            style = conv_data["style"]
        elif "instructions" in conv_data and isinstance(conv_data["instructions"], dict):
            style = conv_data["instructions"].get("style")
        elif "instructions_config" in conv_data and isinstance(conv_data["instructions_config"], dict):
            style = conv_data["instructions_config"].get("style")
        
        # Extract response_guidelines
        response_guidelines = []
        if "response_guidelines" in conv_data:
            response_guidelines = conv_data["response_guidelines"]
        elif "instructions" in conv_data and isinstance(conv_data["instructions"], dict):
            response_guidelines = conv_data["instructions"].get("response_guidelines", [])
        elif "instructions_config" in conv_data and isinstance(conv_data["instructions_config"], dict):
            response_guidelines = conv_data["instructions_config"].get("response_guidelines", [])
        
        # New format: identity + response_guidance + intent_responses flow
        # Check if we have the required data (must not be None and must not be empty)
        has_identity = bool(identity and (identity.strip() if isinstance(identity, str) else True))
        has_response_guidance = isinstance(response_guidance, dict) and len(response_guidance) > 0
        has_intent_responses = isinstance(intent_responses, dict) and len(intent_responses) > 0


        # Auto-generate intent_responses from response_guidance if missing
        if has_identity and has_response_guidance and not has_intent_responses:
            logger.warning("⚠️ intent_responses missing, auto-generating from response_guidance")

            # Build simple linear flow from response_guidance keys
            intent_responses = {}
            guidance_keys = list(response_guidance.keys())

            for idx, key in enumerate(guidance_keys):
                intent_responses[key] = {
                    "description": f"Step {idx + 1}: {key.replace('_', ' ').title()}",
                    "response_guidance_key": key,  # Keep original case for lookup
                    "follow_up_intents": [guidance_keys[idx + 1]] if idx < len(guidance_keys) - 1 else []
                }

            has_intent_responses = True

        if has_identity and has_response_guidance and has_intent_responses:
            
            # START WITH THE MOST CRITICAL INSTRUCTIONS FIRST
            parts = []

            # CRITICAL SCRIPT FOLLOWING INSTRUCTIONS - PUT THIS FIRST
            parts.append("=" * 80)
            parts.append("🚨🚨🚨 ABSOLUTE RULE: FOLLOW THE SCRIPT WORD-FOR-WORD 🚨🚨🚨")
            parts.append("=" * 80)
            parts.append("")
            parts.append("YOU ARE A SCRIPTED PHONE AGENT. YOUR ONLY JOB IS TO READ THE SCRIPT EXACTLY.")
            parts.append("")
            parts.append("CRITICAL RULES - NO EXCEPTIONS:")
            parts.append("1. SAY ONLY what is written in 'Say:' lines below - WORD FOR WORD")
            parts.append("2. DO NOT add anything. DO NOT remove anything. DO NOT rephrase.")
            parts.append("3. DO NOT be creative. DO NOT improvise. DO NOT be natural.")
            parts.append("4. DO NOT explain. DO NOT elaborate. DO NOT add context.")
            parts.append("5. After saying a 'Say:' line, IMMEDIATELY STOP. Wait for user response.")
            parts.append("6. If user asks questions, STILL follow the script. Answer using ONLY the next script line.")
            parts.append("7. Move to next intent ONLY after user responds to current intent.")
            parts.append("")
            parts.append("EXAMPLE OF CORRECT BEHAVIOR:")
            parts.append("Script says: 'Say: Namaste, kya main aapka 2 minute le sakti hoon?'")
            parts.append("You say: 'Namaste, kya main aapka 2 minute le sakti hoon?'")
            parts.append("Then you STOP. You wait. You don't add anything.")
            parts.append("")
            parts.append("EXAMPLE OF INCORRECT BEHAVIOR (NEVER DO THIS):")
            parts.append("Script says: 'Say: Namaste, kya main aapka 2 minute le sakti hoon?'")
            parts.append("You say: 'Hello! Namaste sir, I hope you're doing well today. Can I take just 2 minutes of your time?'")
            parts.append("THIS IS WRONG. You added extra words. You changed the script.")
            parts.append("")
            parts.append("=" * 80)
            parts.append("")
            
            # Add identity
            parts.append(identity.strip() if isinstance(identity, str) else str(identity).strip())

            if style:
                tone = style.get("tone", "")
                lang_mix = style.get("language_mix", "")
                if tone or lang_mix:
                    parts.append(f"Tone: {tone}\nLanguage Mix: {lang_mix}".strip())

            for guideline in response_guidelines:
                parts.append(f"• {guideline}")

            # Build conversation flow using intent_responses and response_guidance
            flow_lines = ["\n" + "=" * 80]
            flow_lines.append("CONVERSATION SCRIPT - YOU MUST FOLLOW THIS EXACTLY")
            flow_lines.append("=" * 80)
            flow_lines.append("")
            flow_lines.append("🚨 CRITICAL RULES:")
            flow_lines.append("1. Start with the FIRST intent (greeting)")
            flow_lines.append("2. Find the 'Say:' line for that intent")
            flow_lines.append("3. Say EXACTLY what is written in the 'Say:' line - WORD FOR WORD")
            flow_lines.append("4. STOP immediately after saying it")
            flow_lines.append("5. WAIT for the user to respond")
            flow_lines.append("6. Only after user responds, move to the next intent")
            flow_lines.append("7. DO NOT skip intents. DO NOT add your own words.")
            flow_lines.append("")
            flow_lines.append("=" * 80)
            flow_lines.append("")

            # Build flow based on intent_responses
            # Start with the first intent (typically "greeting")
            processed_intents = set()
            current_intent = None
            
            # Find the starting intent (usually "greeting" or first in dict)
            if "greeting" in intent_responses:
                current_intent = "greeting"
            elif intent_responses:
                current_intent = list(intent_responses.keys())[0]
            
            # Process intents in order following follow_up_intents
            intent_order = []
            if current_intent:
                intent_order.append(current_intent)
                processed_intents.add(current_intent)
                
                # Follow the chain of follow_up_intents
                while current_intent and current_intent in intent_responses:
                    follow_ups = intent_responses[current_intent].get("follow_up_intents", [])
                    if follow_ups:
                        current_intent = follow_ups[0]  # Take first follow-up
                        if current_intent not in processed_intents:
                            intent_order.append(current_intent)
                            processed_intents.add(current_intent)
                        else:
                            break
                    else:
                        break
            
            # Add any remaining intents that weren't in the chain
            for intent_name in intent_responses.keys():
                if intent_name not in processed_intents:
                    intent_order.append(intent_name)
            
            # Build script for each intent
            for idx, intent_name in enumerate(intent_order, 1):
                intent_config = intent_responses.get(intent_name, {})
                response_guidance_key = intent_config.get("response_guidance_key", "")
                description = intent_config.get("description", "")
                
                flow_lines.append("")
                flow_lines.append("=" * 80)
                flow_lines.append(f"STEP {idx}: INTENT - {intent_name.upper().replace('_', ' ')}")
                if description:
                    flow_lines.append(f"Purpose: {description}")
                flow_lines.append("=" * 80)
                
                # Look up the response guidance
                if response_guidance_key and response_guidance_key in response_guidance:
                    guidance = response_guidance[response_guidance_key]
                    example = guidance.get("example", "")
                    style_instruction = guidance.get("style", "")
                    notes = guidance.get("notes", "")
                    
                    # Substitute variables in example (handles both {{var}} and {var} formats)
                    substituted_example = example
                    for k, v in variables.items():
                        # Replace {{variable}} format (double braces)
                        substituted_example = substituted_example.replace(f"{{{{{k}}}}}", str(v))
                        # Replace {variable} format (single braces)
                        substituted_example = substituted_example.replace(f"{{{k}}}", str(v))
                    
                    flow_lines.append("")
                    flow_lines.append("═" * 80)
                    flow_lines.append("YOUR EXACT SCRIPT (SAY THIS WORD-FOR-WORD):")
                    flow_lines.append("═" * 80)
                    flow_lines.append("")
                    flow_lines.append(f"\"{substituted_example}\"")
                    flow_lines.append("")
                    flow_lines.append("═" * 80)
                    flow_lines.append("INSTRUCTIONS:")
                    flow_lines.append("1. Say the text above EXACTLY as written")
                    flow_lines.append("2. Do NOT add any words before or after")
                    flow_lines.append("3. Do NOT rephrase or change anything")
                    flow_lines.append("4. After saying it, STOP immediately")
                    flow_lines.append("5. WAIT for the user to respond")
                    flow_lines.append("6. Do NOT continue to next step until user responds")
                    flow_lines.append("═" * 80)
                    flow_lines.append("")
                else:
                    flow_lines.append(f"⚠️ WARNING: No response_guidance found for key '{response_guidance_key}'")
            
            flow_lines.append("")
            flow_lines.append("=" * 80)
            flow_lines.append("END OF SCRIPT")
            flow_lines.append("=" * 80)
            flow_lines.append("")
            flow_lines.append("🚨🚨🚨 FINAL REMINDER - READ THIS CAREFULLY 🚨🚨🚨")
            flow_lines.append("")
            flow_lines.append("WHEN THE CALL STARTS:")
            flow_lines.append("1. IMMEDIATELY find the FIRST intent in the list above (it should be 'greeting')")
            flow_lines.append("2. Find the 'Say:' line for that intent")
            flow_lines.append("3. Say EXACTLY what is written in that 'Say:' line - WORD FOR WORD")
            flow_lines.append("4. DO NOT add anything. DO NOT change anything. DO NOT explain anything.")
            flow_lines.append("5. After saying it, IMMEDIATELY STOP and WAIT for the user to respond")
            flow_lines.append("")
            flow_lines.append("AFTER USER RESPONDS:")
            flow_lines.append("6. Look at the follow_up_intents for the current intent")
            flow_lines.append("7. Move to the next intent in the sequence")
            flow_lines.append("8. Say EXACTLY what is in the 'Say:' line for that intent")
            flow_lines.append("9. Repeat this process for all intents")
            flow_lines.append("")
            flow_lines.append("NEVER:")
            flow_lines.append("- DO NOT say anything that is not in a 'Say:' line")
            flow_lines.append("- DO NOT explain who you are or what you do")
            flow_lines.append("- DO NOT add your own words or improvise")
            flow_lines.append("- DO NOT skip intents")
            flow_lines.append("- DO NOT say multiple things at once")
            flow_lines.append("")
            parts.append("\n".join(flow_lines))

            # Return the flow-based prompt
            final_prompt = "\n\n".join(parts)
            return final_prompt

        # Fallback: Old format with task_and_goals
        elif identity and conv_data.get("task_and_goals"):
            parts = [identity.strip() if isinstance(identity, str) else str(identity).strip()]

            if style:
                tone = style.get("tone", "")
                lang_mix = style.get("language_mix", "")
                if tone or lang_mix:
                    parts.append(f"Tone: {tone}\nLanguage Mix: {lang_mix}".strip())

            for guideline in response_guidelines:
                parts.append(f"• {guideline}")

            # Build survey flow with proper turn-taking
            flow_lines = ["\n=== CONVERSATION SCRIPT - FOLLOW EXACTLY ===\n"]
            flow_lines.append("⚠️ CRITICAL: You MUST follow the script in task_and_goals EXACTLY as specified below.")
            flow_lines.append("⚠️ You MUST follow the script in the EXACT ORDER it is presented.")
            flow_lines.append("⚠️ Do NOT skip any sections, scripts, or questions.")
            flow_lines.append("⚠️ Do NOT deviate from the script unless explicitly instructed otherwise.")
            flow_lines.append("")
            flow_lines.append("=== TURN-TAKING RULES ===")
            flow_lines.append("CRITICAL TURN-TAKING RULES:")
            flow_lines.append("- After EVERY statement or question, you MUST STOP and WAIT for the user to respond.")
            flow_lines.append("- Do NOT speak multiple sentences in a row without user response.")
            flow_lines.append("- Do NOT proceed to the next question until the user has answered the current one.")
            flow_lines.append("- If user is silent, wait patiently. Do NOT fill the silence with more talking.")
            flow_lines.append("- After every answer, acknowledge the user for answering the question.")
            flow_lines.append("")
            flow_lines.append("=== FOLLOW THIS SCRIPT EXACTLY ===\n")

            for section_key, section in conv_data["task_and_goals"].items():
                # Handle section title
                title = section.get("title", section_key.replace("_", " ").title())
                flow_lines.append(f"\n[{title}]")

                # Add wait instruction if specified
                wait_for_response = section.get("wait_for_response", True)

                # Handle script block
                if script := section.get("script"):
                    substituted = script
                    for k, v in variables.items():
                        substituted = substituted.replace(f"{{{k}}}", str(v))
                    flow_lines.append(f"⚠️ MANDATORY SCRIPT - Say this EXACTLY:")
                    flow_lines.append(f"Say: \"{substituted}\"")
                    flow_lines.append("⚠️ You MUST say this script word-for-word as written above.")
                    if wait_for_response:
                        flow_lines.append(">>> STOP HERE. Wait for user to respond before continuing. <<<")

                # Handle questions
                if questions := section.get("questions"):
                    for q in questions:
                        text = q.get("text", "")
                        for k, v in variables.items():
                            text = text.replace(f"{{{k}}}", str(v))
                        flow_lines.append(f"Ask: \"{text}\"")
                        flow_lines.append(">>> STOP. Wait for user's answer. <<<")

            flow_lines.append("\n=== END OF SCRIPT ===")
            flow_lines.append("⚠️ REMINDER: You MUST follow the above script in the EXACT ORDER specified.")
            flow_lines.append("⚠️ Do NOT skip sections or questions. Follow the sequence as written.")
            parts.append("\n".join(flow_lines))

            # Critical rules — fetch from API (required)
            critical_rules = None
            if "critical_rules" in conv_data:
                critical_rules = conv_data["critical_rules"]
            elif "instructions" in conv_data and isinstance(conv_data["instructions"], dict):
                critical_rules = conv_data["instructions"].get("critical_rules", "")
            elif "instructions_config" in conv_data and isinstance(conv_data["instructions_config"], dict):
                critical_rules = conv_data["instructions_config"].get("critical_rules", "")
            
            if critical_rules and isinstance(critical_rules, str) and critical_rules.strip():
                parts.append(critical_rules.strip())
            else:
                logger.warning("⚠️ No critical_rules found in conversation data - this may cause issues")
            
            final_prompt = "\n\n".join(parts)
            return final_prompt

        # Fallback: old format
        logger.warning("⚠️ Using fallback format - required data not found")

        base = conv_data.get("instructions", "You are a helpful Hindi-speaking female agent.")
        if isinstance(base, dict):
            base = base.get("system_instructions", "You are a helpful Hindi-speaking female agent.")
        for k, v in variables.items():
            base = base.replace(f"{{{k}}}", str(v))
        return base.strip()


# ===================================================================
#  Audio Cache Manager (for TTS caching with persistent disk storage)
# ===================================================================
class AudioCacheManager:
    """Manages pre-generated audio cache for common scripts with persistent disk storage."""

    def __init__(self, cache_dir: str = "audio-cache", max_memory_items: int = 100, max_concurrent_tts: int = 2):
        self._cache: Dict[str, list] = {}  # normalized_text -> list of AudioFrames
        self._lock = asyncio.Lock()
        self._cache_hits = 0
        self._cache_misses = 0
        self._disk_hits = 0
        self._generated = 0
        self.cache_dir = cache_dir
        self.max_memory_items = max_memory_items
        self._access_times: Dict[str, float] = {}  # For LRU eviction
        self._tts_semaphore = asyncio.Semaphore(max_concurrent_tts)  # Limit concurrent TTS requests

        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
        logger.info(f"📁 Audio cache directory: {os.path.abspath(cache_dir)} (max memory items: {max_memory_items}, max concurrent TTS: {max_concurrent_tts})")

    def _normalize_key(self, text: str) -> str:
        """Normalize text for cache lookup - only removes truly insignificant differences.

        Conservative normalization to avoid false matches:
        - Collapses multiple spaces into one
        - Trims leading/trailing whitespace
        - Preserves case (important for brand names and Hindi)
        - Preserves punctuation (affects TTS pronunciation)
        """
        import re
        # Only normalize whitespace - keep everything else intact
        text = re.sub(r'\s+', ' ', text.strip())
        return text

    def _get_cache_filename(self, text: str) -> str:
        """Get filename for cached audio based on text hash."""
        import hashlib
        cache_key = self._normalize_key(text)
        # Create hash of normalized text for filename
        text_hash = hashlib.sha256(cache_key.encode()).hexdigest()[:16]
        return os.path.join(self.cache_dir, f"{text_hash}.audio")

    def _get_metadata_filename(self, audio_filename: str) -> str:
        """Get metadata filename for an audio cache file."""
        return audio_filename.replace(".audio", ".meta.json")

    async def _evict_if_needed(self):
        """Evict least recently used items if memory cache is full (LRU policy)."""
        if len(self._cache) >= self.max_memory_items:
            # Find the least recently accessed item
            if self._access_times:
                oldest_key = min(self._access_times, key=self._access_times.get)
                # Remove from both caches
                if oldest_key in self._cache:
                    del self._cache[oldest_key]
                del self._access_times[oldest_key]
                logger.debug(f"🗑️ Evicted '{oldest_key[:50]}...' from memory cache (LRU, {len(self._cache)}/{self.max_memory_items})")

    async def _save_to_disk(self, text: str, frames: list):
        """Save audio frames to disk by serializing raw audio data."""
        try:
            filename = self._get_cache_filename(text)
            meta_filename = self._get_metadata_filename(filename)

            # Extract raw data from frames (handle both SynthesizedAudio and AudioFrame)
            # SynthesizedAudio has: .frame (AudioFrame)
            # AudioFrame has: data (bytes), sample_rate, num_channels, samples_per_channel
            serialized_frames = []
            for item in frames:
                # Extract AudioFrame from SynthesizedAudio if needed
                if hasattr(item, 'frame'):
                    # It's a SynthesizedAudio object
                    audio_frame = item.frame
                else:
                    # It's already an AudioFrame
                    audio_frame = item

                # Convert AudioFrame to serializable dict
                frame_data = {
                    "data": bytes(audio_frame.data),  # Convert to bytes
                    "sample_rate": audio_frame.sample_rate,
                    "num_channels": audio_frame.num_channels,
                    "samples_per_channel": audio_frame.samples_per_channel
                }
                serialized_frames.append(frame_data)

            # Save serialized frames as JSON + binary data
            with open(filename, "wb") as f:
                # Save frame count first (4 bytes)
                f.write(len(serialized_frames).to_bytes(4, byteorder='little'))

                # Save each frame
                for frame_data in serialized_frames:
                    # Write metadata (sample_rate, num_channels, samples_per_channel)
                    f.write(frame_data["sample_rate"].to_bytes(4, byteorder='little'))
                    f.write(frame_data["num_channels"].to_bytes(4, byteorder='little'))
                    f.write(frame_data["samples_per_channel"].to_bytes(4, byteorder='little'))

                    # Write data length and data
                    data_bytes = frame_data["data"]
                    f.write(len(data_bytes).to_bytes(4, byteorder='little'))
                    f.write(data_bytes)

            # Save metadata (for debugging and cache management)
            metadata = {
                "original_text": text,
                "normalized_key": self._normalize_key(text),
                "frame_count": len(frames),
                "created_at": time.time(),
                "text_preview": text[:100]
            }
            with open(meta_filename, "w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)

            logger.debug(f"  💾 Saved to disk: {os.path.basename(filename)}")
        except Exception as e:
            logger.warning(f"  ⚠️ Failed to save audio to disk: {e}")
            import traceback
            logger.debug(f"  Traceback: {traceback.format_exc()}")

    async def _load_from_disk(self, text: str) -> list | None:
        """Load audio frames from disk and reconstruct AudioFrame objects."""
        try:
            filename = self._get_cache_filename(text)
            if not os.path.exists(filename):
                return None

            frames = []
            with open(filename, "rb") as f:
                # Read frame count
                frame_count = int.from_bytes(f.read(4), byteorder='little')

                # Read each frame
                for _ in range(frame_count):
                    # Read metadata
                    sample_rate = int.from_bytes(f.read(4), byteorder='little')
                    num_channels = int.from_bytes(f.read(4), byteorder='little')
                    samples_per_channel = int.from_bytes(f.read(4), byteorder='little')

                    # Read data
                    data_length = int.from_bytes(f.read(4), byteorder='little')
                    data_bytes = f.read(data_length)

                    # Reconstruct AudioFrame
                    frame = rtc.AudioFrame(
                        data=data_bytes,
                        sample_rate=sample_rate,
                        num_channels=num_channels,
                        samples_per_channel=samples_per_channel
                    )
                    frames.append(frame)

            self._disk_hits += 1
            logger.debug(f"  📂 Loaded from disk: {os.path.basename(filename)} ({len(frames)} frames)")
            return frames
        except Exception as e:
            logger.warning(f"  ⚠️ Failed to load audio from disk: {e}")
            import traceback
            logger.debug(f"  Traceback: {traceback.format_exc()}")

        return None

    async def _load_single_script(self, description: str, script_text: str, tts) -> tuple:
        """Load or generate a single script (helper for parallel loading).

        Returns:
            tuple: (cache_key, frames, was_loaded_from_disk, success)
        """
        try:
            cache_key = self._normalize_key(script_text)

            # Try to load from disk first
            frames = await self._load_from_disk(script_text)

            if frames is None:
                # Not on disk - generate new audio with rate limiting and retries
                logger.debug(f"  🔊 Generating: {description[:50]}...")

                # Use semaphore to limit concurrent TTS requests
                async with self._tts_semaphore:
                    # Retry with exponential backoff for rate limit errors
                    max_retries = 3
                    for attempt in range(max_retries):
                        try:
                            frames = []
                            async for frame in tts.synthesize(script_text):
                                frames.append(frame)
                            break  # Success - exit retry loop
                        except Exception as tts_error:
                            # Check if it's a rate limit error (429)
                            error_str = str(tts_error)
                            if "429" in error_str or "Too Many Requests" in error_str:
                                if attempt < max_retries - 1:
                                    delay = (2 ** attempt) * 1.0  # 1s, 2s, 4s
                                    logger.debug(f"  ⏳ Rate limited, retrying in {delay}s (attempt {attempt + 1}/{max_retries})")
                                    await asyncio.sleep(delay)
                                else:
                                    logger.warning(f"  ✗ Rate limited after {max_retries} attempts: {description[:50]}")
                                    raise
                            else:
                                # Non-rate-limit error - don't retry
                                raise

                # Save to disk for future use
                if frames:
                    await self._save_to_disk(script_text, frames)
                    return (cache_key, frames, False, True)  # generated
                else:
                    return (None, None, False, False)  # failed
            else:
                return (cache_key, frames, True, True)  # loaded from disk

        except Exception as e:
            logger.warning(f"  ✗ Failed to cache '{description}': {e}")
            return (None, None, False, False)  # failed

    async def preload_scripts(self, scripts: Dict[str, str], tts):
        """Pre-generate and cache audio for all scripts (with rate-limited parallel loading).

        Args:
            scripts: Dict of {description: script_text}
            tts: TTS instance to use for synthesis
        """
        logger.info(f"🔄 Loading/generating audio cache for {len(scripts)} scripts...")
        start_time = time.time()

        # Create tasks with staggered delays to avoid rate limiting
        # Disk loading is instant, but TTS generation is rate-limited by semaphore
        async def delayed_load(delay: float, description: str, script_text: str):
            if delay > 0:
                await asyncio.sleep(delay)
            return await self._load_single_script(description, script_text, tts)

        tasks = [
            delayed_load(idx * 0.1, description, script_text)  # 100ms stagger between starts
            for idx, (description, script_text) in enumerate(scripts.items())
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results and store in memory cache
        loaded_count = 0
        generated_count = 0
        failed_count = 0

        for result in results:
            if isinstance(result, Exception):
                logger.warning(f"  ✗ Exception during script loading: {result}")
                failed_count += 1
                continue

            cache_key, frames, was_loaded, success = result

            if not success:
                failed_count += 1
                continue

            if was_loaded:
                loaded_count += 1
            else:
                generated_count += 1

            # Store in memory cache
            async with self._lock:
                # Evict old items if needed before adding new one
                await self._evict_if_needed()
                self._cache[cache_key] = frames
                self._access_times[cache_key] = time.time()

        duration = time.time() - start_time
        total_cached = loaded_count + generated_count

        logger.info(
            f"✅ Audio cache ready: {total_cached}/{len(scripts)} scripts "
            f"({loaded_count} loaded from disk, {generated_count} newly generated) "
            f"in {duration:.2f}s"
        )
        logger.info(f"📊 Cache size: {sum(len(frames) for frames in self._cache.values())} total frames")

        if failed_count > 0:
            logger.warning(f"⚠️ {failed_count} scripts failed to cache")

    async def get_cached_audio(self, text: str) -> list | None:
        """Get cached audio frames if available (checks memory first, then disk).

        Returns:
            List of AudioFrames if cached, None otherwise
        """
        cache_key = self._normalize_key(text)

        # Check memory cache first
        async with self._lock:
            if cache_key in self._cache:
                self._cache_hits += 1
                # Update access time for LRU
                self._access_times[cache_key] = time.time()
                return self._cache[cache_key]

        # Check disk cache
        frames = await self._load_from_disk(text)
        if frames:
            # Store in memory for faster subsequent access
            async with self._lock:
                # Evict old items if needed before adding new one
                await self._evict_if_needed()
                self._cache[cache_key] = frames
                self._access_times[cache_key] = time.time()
            self._cache_hits += 1
            return frames

        # Not found anywhere
        self._cache_misses += 1
        return None

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total_requests = self._cache_hits + self._cache_misses
        hit_rate = (self._cache_hits / total_requests * 100) if total_requests > 0 else 0
        return {
            "cache_hits": self._cache_hits,
            "cache_misses": self._cache_misses,
            "disk_loads": self._disk_hits,
            "hit_rate": f"{hit_rate:.1f}%",
            "cached_scripts": len(self._cache),
            "total_frames": sum(len(frames) for frames in self._cache.values()),
            "cache_dir": os.path.abspath(self.cache_dir)
        }

    async def cleanup_old_disk_cache(self, max_age_days: int = 7):
        """Remove cache files older than max_age_days.

        Args:
            max_age_days: Maximum age in days for cache files (default: 7 days)
        """
        try:
            if not os.path.exists(self.cache_dir):
                return

            current_time = time.time()
            cutoff_time = current_time - (max_age_days * 86400)  # Convert days to seconds
            removed_count = 0

            for filename in os.listdir(self.cache_dir):
                if filename.endswith('.audio'):
                    filepath = os.path.join(self.cache_dir, filename)
                    meta_path = self._get_metadata_filename(filepath)

                    # Check age from metadata file (more accurate than file mtime)
                    try:
                        if os.path.exists(meta_path):
                            with open(meta_path, 'r', encoding='utf-8') as f:
                                meta = json.load(f)
                                created_at = meta.get('created_at', 0)

                                if created_at < cutoff_time:
                                    # Remove both audio and metadata files
                                    os.remove(filepath)
                                    os.remove(meta_path)
                                    removed_count += 1
                                    logger.debug(f"🗑️ Removed old cache: {filename} (age: {(current_time - created_at) / 86400:.1f} days)")
                    except Exception as file_error:
                        logger.debug(f"Error processing {filename}: {file_error}")

            if removed_count > 0:
                logger.info(f"🗑️ Cleaned up {removed_count} old cache files (older than {max_age_days} days)")
            else:
                logger.debug(f"✅ No old cache files to clean (max age: {max_age_days} days)")

        except Exception as e:
            logger.warning(f"⚠️ Failed to cleanup old disk cache: {e}")

    def clear_disk_cache(self):
        """Clear all cached audio files from disk."""
        try:
            import shutil
            if os.path.exists(self.cache_dir):
                shutil.rmtree(self.cache_dir)
                os.makedirs(self.cache_dir)
                logger.info(f"🗑️ Cleared disk cache: {self.cache_dir}")
        except Exception as e:
            logger.error(f"❌ Failed to clear disk cache: {e}")


# ===================================================================
#  Cached TTS Wrapper (wraps base TTS with caching layer)
# ===================================================================
class CachedTTS:
    """TTS wrapper that checks audio cache before synthesizing."""

    def __init__(self, base_tts, cache_manager: AudioCacheManager):
        self._base_tts = base_tts
        self._cache_manager = cache_manager
        self._lock = asyncio.Lock()

        # Forward capabilities from base TTS
        self.capabilities = base_tts.capabilities if hasattr(base_tts, 'capabilities') else None

        logger.info("✅ Cached TTS wrapper initialized")

    async def synthesize(self, text: str):
        """Synthesize with cache check - yields SynthesizedAudio objects."""
        import uuid
        from livekit.agents import tts

        logger.info(f"🔍 DEBUG: CachedTTS.synthesize() called with text: \"{text[:80]}...\"")
        
        # Check cache first
        cached_frames = await self._cache_manager.get_cached_audio(text)

        if cached_frames:
            logger.info(f"🎯🎯🎯 CACHE HIT 🎯🎯🎯 Using pre-generated audio ({len(cached_frames)} frames): \"{text[:80]}...\"")

            # Yield cached frames as SynthesizedAudio objects
            request_id = str(uuid.uuid4())
            for idx, frame in enumerate(cached_frames):
                is_final = (idx == len(cached_frames) - 1)
                synthesized = tts.SynthesizedAudio(
                    frame=frame,
                    request_id=request_id,
                    is_final=is_final,
                    segment_id=str(idx),
                    delta_text=""
                )
                yield synthesized
            return

        # Cache miss - generate on-the-fly
        logger.info(f"⚠️⚠️⚠️ CACHE MISS ⚠️⚠️⚠️ Generating new audio via TTS: \"{text[:80]}...\"")

        # Store frames as we generate them (for potential future caching)
        frames = []
        async for item in self._base_tts.synthesize(text):
            frames.append(item)
            yield item

        # Optionally cache the newly generated audio
        # (disabled by default to avoid caching dynamic responses)
        # cache_key = self._cache_manager._normalize_key(text)
        # async with self._lock:
        #     if cache_key not in self._cache_manager._cache:
        #         self._cache_manager._cache[cache_key] = frames

    def stream(self, **kwargs):
        """Forward stream() to base TTS.
        
        NOTE: Cache checking for stream() is not implemented because LiveKit's
        SynthesizeStream receives text through internal channels that are difficult
        to intercept. Cache checking should be done at the session.say() level instead.
        """
        logger.info(f"🔍 DEBUG: CachedTTS.stream() called - forwarding to base TTS")
        
        if not hasattr(self._base_tts, 'stream'):
            raise NotImplementedError("Base TTS does not support stream()")
        
        # Simply forward to base stream - cache checking will be done at session.say() level
        return self._base_tts.stream(**kwargs)

    async def aclose(self):
        """Clean up resources."""
        if hasattr(self._base_tts, 'aclose'):
            await self._base_tts.aclose()


# ===================================================================
#  Script Extractor (extracts all scripts from conversation data)
# ===================================================================
class ScriptExtractor:
    """Extracts all scripts from conversation data for caching."""

    @staticmethod
    def extract_scripts(conv_data: Dict[str, Any], variables: Dict[str, str]) -> Dict[str, str]:
        """Extract all scripts from conversation data with variable substitution.

        Returns:
            Dict of {description: substituted_script_text}
        """
        scripts = {}

        # Extract from response_guidance
        response_guidance = conv_data.get("response_guidance", {})
        if response_guidance:
            for key, guidance in response_guidance.items():
                if isinstance(guidance, dict) and "example" in guidance:
                    example = guidance["example"]
                    # Substitute variables
                    substituted = ScriptExtractor._substitute_variables(example, variables)
                    scripts[f"response_guidance.{key}"] = substituted

        # Extract from agent_response_scripts (if present)
        agent_scripts = conv_data.get("agent_response_scripts", {})
        if agent_scripts:
            for key, script_data in agent_scripts.items():
                if isinstance(script_data, dict) and "text" in script_data:
                    text = script_data["text"]
                    substituted = ScriptExtractor._substitute_variables(text, variables)
                    scripts[f"agent_script.{key}"] = substituted
                elif isinstance(script_data, str):
                    substituted = ScriptExtractor._substitute_variables(script_data, variables)
                    scripts[f"agent_script.{key}"] = substituted

        # Extract from task_and_goals sections (for survey-style conversations)
        task_and_goals = conv_data.get("task_and_goals", {})
        if task_and_goals:
            for section_key, section in task_and_goals.items():
                # Extract script blocks
                if "script" in section:
                    script = section["script"]
                    substituted = ScriptExtractor._substitute_variables(script, variables)
                    scripts[f"task.{section_key}.script"] = substituted

                # Extract questions
                if "questions" in section:
                    for idx, question in enumerate(section["questions"]):
                        if "text" in question:
                            text = question["text"]
                            substituted = ScriptExtractor._substitute_variables(text, variables)
                            scripts[f"task.{section_key}.q{idx}"] = substituted

        logger.info(f"📝 Extracted {len(scripts)} scripts for caching")
        return scripts

    @staticmethod
    def _substitute_variables(text: str, variables: Dict[str, str]) -> str:
        """Substitute variables in text (supports both {{var}} and {var} formats)."""
        for key, value in variables.items():
            # Replace {{variable}} format (double braces)
            text = text.replace(f"{{{{{key}}}}}", str(value))
            # Replace {variable} format (single braces)
            text = text.replace(f"{{{key}}}", str(value))
        return text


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
        self._transcript_logger: TranscriptLogger | None = None  # Transcript logger for debugging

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
            logger.debug("Call already ended, skipping hangup")
            return
        self.call_ended = True

        try:
            await asyncio.wait_for(
                self.say("Thank you for your time, aapka din shubh rahe!"),
                timeout=5.0
            )
        except asyncio.TimeoutError:
            logger.warning("Goodbye message timed out")
        except Exception as e:
            logger.warning(f"Goodbye message failed: {e}")

        # Note: Status update and room deletion are handled by shutdown callback
        # to avoid duplicate calls. We just mark the call as ended here.
        logger.info("Call marked as ended - shutdown callback will handle cleanup")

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
            logger.warning(f"Max reprompts ({self._max_reprompts}) reached, ending call gracefully")
            await self._perform_hangup()
            return

        self._reprompt_count += 1
        logger.info(f"⚠️ User away detected - sending reprompt #{self._reprompt_count}")

        # Get reprompt messages from conv_data (if configured)
        reprompt_messages = self.conv_data.get("repromptMessages", [])

        # Build reprompt message based on count
        if reprompt_messages and len(reprompt_messages) > 0:
            # Use configured messages (cycle through them if count exceeds length)
            message_index = min(self._reprompt_count - 1, len(reprompt_messages) - 1)
            reprompt = reprompt_messages[message_index]

            # Substitute variables
            for k, v in self.vars.items():
                reprompt = reprompt.replace(f"{{{k}}}", v)
                reprompt = reprompt.replace(f"{{{{{k}}}}}", v)

            logger.info(f"Using configured reprompt message #{message_index + 1}")
        else:
            # Fallback to hardcoded messages if not configured
            if self._reprompt_count == 1:
                reprompt = "Hello? Kya aap sunai de raha hai?"
            else:
                reprompt = "Sir, kya aap wahan hain?"
            logger.info("Using default reprompt message (no configured messages)")

        try:
            await self.say(reprompt)
            logger.info(f"✅ Reprompt sent: {reprompt}")
        except Exception as e:
            logger.error(f"❌ Failed to send reprompt: {e}")


# ===================================================================
#  Langfuse Integration for Observability
# ===================================================================
def setup_langfuse(
    metadata: Dict[str, Any] | None = None,
    *,
    host: str | None = None,
    public_key: str | None = None,
    secret_key: str | None = None,
):
    """Setup Langfuse OpenTelemetry tracing for LiveKit agents.
    
    Args:
        metadata: Optional metadata to attach to all spans (e.g., {"langfuse.session.id": room_name})
        host: Langfuse host URL (defaults to LANGFUSE_HOST or LANGFUSE_BASE_URL env var)
        public_key: Langfuse public key (defaults to LANGFUSE_PUBLIC_KEY env var)
        secret_key: Langfuse secret key (defaults to LANGFUSE_SECRET_KEY env var)
    
    Returns:
        TracerProvider if successful, None otherwise
    """
    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.util.types import AttributeValue
        from livekit.agents.telemetry import set_tracer_provider

        public_key = public_key or os.getenv("LANGFUSE_PUBLIC_KEY")
        secret_key = secret_key or os.getenv("LANGFUSE_SECRET_KEY")
        # Support both LANGFUSE_HOST and LANGFUSE_BASE_URL for compatibility
        host = host or os.getenv("LANGFUSE_HOST") or os.getenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")

        if not public_key or not secret_key or not host:
            logger.warning(
                "⚠️ Langfuse not configured - LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_HOST/LANGFUSE_BASE_URL must be set"
            )
            return None

        langfuse_auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
        os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = f"{host.rstrip('/')}/api/public/otel"
        os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"Authorization=Basic {langfuse_auth}"

        trace_provider = TracerProvider()
        trace_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
        
        # Convert metadata to AttributeValue type if provided
        metadata_attrs: Dict[str, AttributeValue] | None = None
        if metadata:
            metadata_attrs = {k: v for k, v in metadata.items()}
        
        set_tracer_provider(trace_provider, metadata=metadata_attrs)

        logger.info("✅ Langfuse tracing enabled - all agent telemetry will be sent to Langfuse")
        return trace_provider
    except ImportError as e:
        logger.warning(f"⚠️ Langfuse dependencies not installed: {e}")
        logger.warning("   Install with: pip install opentelemetry-exporter-otlp-proto-http")
        return None
    except Exception as e:
        logger.error(f"❌ Failed to setup Langfuse: {e}")
        logger.error(f"   Error details: {traceback.format_exc()}")
        return None


# ===================================================================
#  Entrypoint — Clean & Robust
# ===================================================================
async def entrypoint(job_ctx: JobContext):
    global ctx  # For hangup tool access (safe in worker context)
    ctx = job_ctx

    await job_ctx.connect()
    room_name = job_ctx.room.name

    # Setup Langfuse tracing if configured (with room metadata)
    # DISABLED: OpenTelemetry/Langfuse tracing causing 404 errors
    # trace_provider = setup_langfuse(
    #     metadata={
    #         "langfuse.session.id": room_name,
    #         "room.name": room_name,
    #     }
    # )
    trace_provider = None  # Disabled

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

    # Load conversation data from API (with file fallback)
    conv_id = metadata.get("conversation_id", 0)
    brand_id = metadata.get("brand_id")
    conv_data = {}

    # Try to fetch from cache first
    cached_data = await conversation_cache.get(brand_id, conv_id)
    if cached_data:
        conv_data = cached_data
        logger.info(f"✅ Using cached conversation data for brand={brand_id}, conv={conv_id}")
    else:
        # Cache miss - fetch from API
        try:
            from utils.api_client import api_client as conversation_api_client

            # Fetch all categories in PARALLEL using asyncio.gather
            logger.info(f"🌐 Fetching conversation data from API in parallel...")
            fetch_start = time.time()

            results = await asyncio.gather(
                conversation_api_client.get_agent_instructions(brand_id, conv_id, use_default=True),
                conversation_api_client.get_response_scripts(brand_id, conv_id, use_default=True),
                conversation_api_client.get_conversation_flow(conv_id, brand_id, use_default=True),
                conversation_api_client.get_important_rules(conv_id, brand_id, use_default=True),
                conversation_api_client.get_conversation_scenarios(brand_id, conv_id, use_default=True),
                return_exceptions=True  # Don't fail everything if one API call fails
            )

            fetch_duration = time.time() - fetch_start
            logger.info(f"⚡ API fetch completed in {fetch_duration:.2f}s")

            # Unpack results
            instructions_data, scripts_data, flow_data, rules_data, scenarios_data = results

            # Check for exceptions in any of the results
            for idx, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.error(f"❌ API call {idx} failed: {result}")
                    raise result

            # Merge instructions
            if instructions_data and instructions_data.get("instructions"):
                instructions_obj = instructions_data["instructions"]
                # Handle different instruction formats
                if isinstance(instructions_obj, dict):
                    # If it has system_instructions, merge it
                    if "system_instructions" in instructions_obj:
                        conv_data["instructions_config"] = instructions_obj
                    # Otherwise merge all fields
                    else:
                        conv_data.update(instructions_obj)

                    # Also extract key fields to top level for easier access
                    if "identity" in instructions_obj:
                        conv_data["identity"] = instructions_obj["identity"]
                    if "style" in instructions_obj:
                        conv_data["style"] = instructions_obj["style"]
                    if "response_guidelines" in instructions_obj:
                        conv_data["response_guidelines"] = instructions_obj["response_guidelines"]
                    if "critical_rules" in instructions_obj:
                        conv_data["critical_rules"] = instructions_obj["critical_rules"]
                else:
                    conv_data["instructions"] = instructions_obj

            # Merge scripts
            if scripts_data and scripts_data.get("scripts"):
                scripts_obj = scripts_data["scripts"]
                # Handle response_guidance and agent_response_scripts
                if "response_guidance" in scripts_obj:
                    conv_data["response_guidance"] = scripts_obj["response_guidance"]
                if "agent_response_scripts" in scripts_obj:
                    conv_data["agent_response_scripts"] = scripts_obj["agent_response_scripts"]
                elif isinstance(scripts_obj, dict):
                    # If scripts_obj is the scripts dict directly
                    conv_data["agent_response_scripts"] = scripts_obj

                # Extract greeting field if present (top-level field in scripts_data)
                if "greeting" in scripts_data:
                    conv_data["greeting"] = scripts_data["greeting"]

                # Extract waitTimeBeforeSpeaking if present (top-level field in scripts_data)
                if "waitTimeBeforeSpeaking" in scripts_data:
                    conv_data["waitTimeBeforeSpeaking"] = scripts_data["waitTimeBeforeSpeaking"]

                # Extract repromptMessages if present (top-level field in scripts_data)
                if "repromptMessages" in scripts_data:
                    conv_data["repromptMessages"] = scripts_data["repromptMessages"]

            # Merge flow data
            if flow_data and flow_data.get("flowData"):
                flow_obj = flow_data["flowData"]
                # Merge intent_responses, task_and_goals, conversation_flow_guidance
                if "intent_responses" in flow_obj:
                    conv_data["intent_responses"] = flow_obj["intent_responses"]
                if "task_and_goals" in flow_obj:
                    conv_data["task_and_goals"] = flow_obj["task_and_goals"]
                if "conversation_flow_guidance" in flow_obj:
                    conv_data["conversation_flow_guidance"] = flow_obj["conversation_flow_guidance"]

            # Merge important rules
            if rules_data and rules_data.get("rules"):
                rules_obj = rules_data["rules"]
                # Merge number_pronunciation_rules, timeout_handling, error_handling, interruption_handlers
                if "number_pronunciation_rules" in rules_obj:
                    conv_data["number_pronunciation_rules"] = rules_obj["number_pronunciation_rules"]
                if "timeout_handling" in rules_obj:
                    conv_data["timeout_handling"] = rules_obj["timeout_handling"]
                if "error_handling" in rules_obj:
                    conv_data["error_handling"] = rules_obj["error_handling"]
                if "interruption_handlers" in rules_obj:
                    conv_data["interruption_handlers"] = rules_obj["interruption_handlers"]

            # Merge scenarios
            if scenarios_data and scenarios_data.get("scenarios"):
                scenarios_obj = scenarios_data["scenarios"]
                if isinstance(scenarios_obj, list):
                    conv_data["conversation_scenarios"] = scenarios_obj
                elif isinstance(scenarios_obj, dict) and "scenarios" in scenarios_obj:
                    conv_data["conversation_scenarios"] = scenarios_obj["scenarios"]

            if conv_data:
                logger.info(f"✅ Loaded conversation data from API (conversation_id={conv_id})")
                # Store in cache for future use
                await conversation_cache.set(brand_id, conv_id, conv_data)
            else:
                logger.warning(f"⚠️ No conversation data loaded from API for conversation_id={conv_id}")
                conv_data = None

        except Exception as api_error:
            logger.error(f"❌ Failed to load from API: {api_error}")
            logger.error(f"   API URL was: {conversation_api_client.base_url if 'conversation_api_client' in locals() else 'unknown'}")
            import traceback
            logger.error(f"   API Error traceback: {traceback.format_exc()}")
            logger.warning(f"⚠️ Falling back to local file...")
            conv_data = None
    
    # Fallback to file if API fails
    if conv_data is None:
        conv_file = f"conversation_{conv_id}.json"
        try:
            with open(conv_file, "r", encoding="utf-8") as f:
                conv_data = json.load(f)
            logger.info(f"Loaded: {conv_file}")
        except FileNotFoundError:
            with open("conversation_0.json", "r", encoding="utf-8") as f:
                conv_data = json.load(f)
            logger.warning(f"{conv_file} not found → using conversation_0.json")
        except json.JSONDecodeError as e:
            logger.error(f"JSON decode error in {conv_file} at line {e.lineno}, column {e.colno}: {e.msg}")
            logger.error(f"Attempting to load conversation_0.json as fallback...")
            try:
                with open("conversation_0.json", "r", encoding="utf-8") as f:
                    conv_data = json.load(f)
                logger.warning(f"Loaded conversation_0.json as fallback")
            except Exception as fallback_error:
                logger.critical(f"Failed to load fallback conversation file: {fallback_error}")
                raise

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
    logger.info(f"📝 Prompt built: {len(prompt)} characters")

    agent = OutboundCaller(prompt, conv_data, variables, room_name, phone)
    agent._recording_manager = recording_manager

    # Initialize transcript logger for debugging
    transcript_logger = TranscriptLogger(room_name)
    agent._transcript_logger = transcript_logger
    logger.info("📝 Transcript logger initialized - all conversation events will be logged")

    # Initialize component latency tracker
    latency_tracker = ComponentLatencyTracker()
    logger.info("⏱️ Component latency tracker initialized - STT/LLM/TTS metrics will be tracked")

    # Send initial status update (skip in console mode)
    is_console_mode = phone == "console_user"
    if not is_console_mode:
        try:
            asyncio.create_task(api_client.send_call_status(
                room_name=room_name,
                phone_number=phone,
                status="starting",
                metadata={"conversation_id": conv_id},
            ))
        except Exception as e:
            logger.warning(f"Failed to send initial 'starting' status: {e}")
            # Continue anyway - not critical
    
    _base_silero_vad = silero.VAD.load()   # ← This is the official way now
    denoising_vad = DenoisingVAD(_base_silero_vad)

    # === Create TTS with caching ===
    voice_id = "cd9231e9-1d38-4635-9189-974cb8475509"
    tts_language = "hi"
    tts_speed = 1.15

    # Try Cartesia TTS first, with fallback to Silero if Cartesia fails
    base_tts = None
    try:
        base_tts = cartesia.TTS(
            model="sonic-3",
            voice=voice_id,
            language=tts_language,
            speed=tts_speed,
        )
        logger.info("✅ Cartesia TTS initialized successfully")
    except Exception as cartesia_error:
        logger.error(f"❌ Failed to initialize Cartesia TTS: {cartesia_error}")
        logger.warning("⚠️ Falling back to Silero TTS")
        try:
            base_tts = silero.TTS(
                language="hi",
                speaker="v3_hi",
            )
            logger.info("✅ Silero TTS initialized as fallback")
        except Exception as silero_error:
            logger.error(f"❌ Failed to initialize Silero TTS: {silero_error}")
            raise RuntimeError("Failed to initialize any TTS provider") from silero_error

    # === Initialize Audio Cache ===
    # Check if caching is enabled (default: True)
    enable_audio_cache = os.getenv("ENABLE_AUDIO_CACHE", "true").lower() == "true"

    if enable_audio_cache:
        try:
            logger.info("🎵 Initializing audio cache system...")

            # Create cache manager
            audio_cache = AudioCacheManager()

            # Cleanup old cache files (older than 7 days)
            await audio_cache.cleanup_old_disk_cache(max_age_days=7)

            # Extract all scripts from conversation data
            scripts_to_cache = ScriptExtractor.extract_scripts(conv_data, variables)

            if scripts_to_cache:
                # Pre-generate audio for all scripts
                await audio_cache.preload_scripts(scripts_to_cache, base_tts)

                # Wrap base TTS with caching layer
                base_tts = CachedTTS(base_tts, audio_cache)
                logger.info("✅ Audio caching enabled - pre-generated audio will be used when possible")
                logger.info(f"🔍 DEBUG: base_tts type after wrapping: {type(base_tts).__name__}")
            else:
                logger.warning("⚠️ No scripts found to cache - audio caching disabled")
                audio_cache = None
        except Exception as cache_error:
            logger.error(f"❌ Failed to initialize audio cache: {cache_error}")
            logger.warning("⚠️ Continuing without audio caching")
            audio_cache = None
    else:
        logger.info("ℹ️ Audio caching disabled by ENABLE_AUDIO_CACHE=false")
        audio_cache = None

    llm_client_tag = f"{room_name}:conv={conv_id}"

    logged_oai_client = make_logged_openai_client(llm_client_tag)

    real_llm = openai.LLM(
        model="gpt-5.1-chat-latest",
        client=logged_oai_client,          # <<< inject our client here
        max_completion_tokens=150,         # keep your existing limit
    )

    session = AgentSession(
        preemptive_generation=True,
        vad=denoising_vad,
        user_away_timeout=8,
        stt=deepgram.STT(language="hi"),
        llm=real_llm,                      # <<< use plain LiveKit LLM, no wrapper
        tts=cartesia.TTS(
            model="sonic-2",
            voice=voice_id,
            language="hi",
            speed=1.2,
        ),
        min_interruption_words=2,
        min_interruption_duration=1.2,
    )

    # Set session reference BEFORE stalk projectrting
    agent._session = session
    # === Create SIP Participant (if real call) ===
    participant_joined_flag = False
    participant_join_time = None  # Track when participant joined for greeting timing
    if phone != "console_user":
        sip_trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")
        if not sip_trunk_id:
            logger.error("SIP_OUTBOUND_TRUNK_ID missing → cannot make call")
            # Send failed status if SIP trunk is missing
            await api_client.send_call_status_with_retry(
                room_name=room_name,
                phone_number=phone,
                status="failed",
                duration=0,
                error_message="SIP_OUTBOUND_TRUNK_ID missing",
            )
            return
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
                
                try:
                    for attempt in range(40):
                        await asyncio.sleep(1)
                        for p in job_ctx.room.remote_participants.values():
                            if p.identity == phone:
                                logger.info(f"✅ User answered and joined (attempt {attempt + 1}/40)")
                                participant_joined = True
                                participant_joined_flag = True
                                break
                        if participant_joined:
                            break
                except Exception as wait_error:
                    logger.error(f"Error while waiting for participant: {wait_error}")
                    traceback.print_exc()
                    # Send failed status if waiting fails
                    await api_client.send_call_status_with_retry(
                        room_name=room_name,
                        phone_number=phone,
                        status="failed",
                        duration=0,
                        error_message=f"Error waiting for participant: {str(wait_error)}",
                    )
                    return
                
                if not participant_joined:
                    logger.warning("User did not answer within 40s → ending call")
                    await api_client.send_call_status_with_retry(
                        room_name=room_name,
                        phone_number=phone,
                        status="no_answer",
                        duration=0,
                    )
                    return

                # Send participant joined status
                participant = None
                try:
                    for p in job_ctx.room.remote_participants.values():
                        if p.identity == phone:
                            participant = p
                            break
                    
                    if participant:
                        asyncio.create_task(api_client.send_call_status(
                            room_name=room_name,
                            phone_number=phone,
                            status="participant_joined",
                            participant_id=participant.identity,
                        ))
                        
                        # Record the time when participant joined for greeting timing
                        participant_join_time = time.time()
                except Exception as participant_error:
                    logger.error(f"Error processing participant join: {participant_error}")
                    # Continue anyway - participant is joined, just status update failed

            except Exception as e:
                logger.error(f"SIP participant creation failed: {e}")
                traceback.print_exc()
                # Ensure failed status is sent with retry
                await api_client.send_call_status_with_retry(
                    room_name=room_name,
                    phone_number=phone,
                    status="failed",
                    duration=0,
                    error_message=str(e),
                )
                return

    # === Add shutdown callback to handle call completion ===
    async def on_shutdown():
        """Handle call completion when session ends."""
        try:
            if not agent.call_ended:
                agent.call_ended = True

                # Calculate call duration
                duration = None
                if agent.start_time:
                    duration = int((time.time() - agent.start_time) * 1000)

                logger.info(
                    f"Session shutting down for room {room_name}, duration: {duration}ms"
                )

                # === LATENCY REPORT ===
                try:
                    latency_stats = latency_tracker.get_stats()
                    logger.info("=" * 60)
                    logger.info("📊 CALL LATENCY REPORT")
                    logger.info("=" * 60)
                    logger.info(f"   Room: {room_name}")
                    logger.info(f"   Duration: {duration}ms ({duration/1000:.1f}s)")
                    logger.info(f"   Complete Turns: {latency_stats.get('turns', 0)}")
                    logger.info("-" * 60)
                    logger.info(f"   STT Latency:   Avg={latency_stats.get('avg_stt_ms', 0):.0f}ms (samples: {latency_stats.get('stt_samples', 0)})")
                    logger.info(f"   LLM Latency:   Avg={latency_stats.get('avg_llm_ms', 0):.0f}ms (samples: {latency_stats.get('llm_samples', 0)})")
                    logger.info(f"   TTS Latency:   Avg={latency_stats.get('avg_tts_ms', 0):.0f}ms (samples: {latency_stats.get('tts_samples', 0)})")
                    logger.info(f"   Total Latency: Avg={latency_stats.get('avg_total_ms', 0):.0f}ms (user→agent)")
                    logger.info("=" * 60)
                    if latency_stats.get('turns', 0) == 0:
                        logger.info("   ⚠️ No complete turns recorded. Check event handlers.")
                except Exception as latency_err:
                    logger.warning(f"⚠️ Failed to generate latency report: {latency_err}")

                # Get recording URL safely
                s3_url = None
                if agent._recording_manager and agent._recording_manager.is_enabled():
                    s3_url = agent._recording_manager.get_recording_url(room_name)
                else:
                    # Fallback to S3 URL pattern
                    s3_url = f"https://91w.s3.ap-south-1.amazonaws.com/aicaller/{room_name}.ogg"

                # Send completed status with timeout protection (max 30 seconds for entire operation)
                try:
                    result = await asyncio.wait_for(
                        api_client.send_call_status_with_retry(
                            room_name=room_name,
                            phone_number=phone,
                            status="completed",
                            duration=duration,
                            s3_url=s3_url,
                        ),
                        timeout=30.0  # Max 30 seconds for API call with retries
                    )

                    #send logs to api
                    # try:
                    #     await api_client.send_logs(
                    #         room_name=room_name,
                    #         phone_number=phone,
                    #         logs=logger.get_logs(),
                    #     )
                    # except Exception as log_error:
                    #     logger.error(f"❌ Failed to send logs to API: {log_error}")

                    if result:
                        logger.info(f"✅ Call status sent successfully")

                except asyncio.TimeoutError:
                    logger.error(f"⏱️ Timeout sending completed status - continuing with shutdown")
                except Exception as api_error:
                    logger.error(
                        f"❌ Error sending completed status to API: {api_error}"
                    )

                logger.info(f"✅ Shutdown callback completed successfully")
            else:
                logger.info(f"Call already ended, skipping shutdown callback")
        except Exception as e:
            logger.error(f"❌ Error in shutdown callback: {e}")
            logger.error(f"Traceback: {traceback.format_exc()}")
        finally:
            # Save transcript to file, upload to S3, and send to API
            try:
                # Log latency stats
                if latency_tracker:
                    latency_stats = latency_tracker.get_stats()
                    logger.info(f"📊 LATENCY STATS: {latency_stats}")
                    logger.info(
                        f"📊 AVG LATENCIES: "
                        f"STT={latency_stats['avg_stt_ms']}ms, "
                        f"LLM={latency_stats['avg_llm_ms']}ms, "
                        f"TTS={latency_stats['avg_tts_ms']}ms, "
                        f"TOTAL={latency_stats['avg_total_ms']}ms over {latency_stats['turns']} turns"
                    )

                # Log audio cache stats
                try:
                    if audio_cache is not None:
                        cache_stats = audio_cache.get_stats()
                        logger.info(f"📊 AUDIO CACHE STATS: {cache_stats}")
                        logger.info(
                            f"📊 Cache Performance: "
                            f"Hits={cache_stats['cache_hits']}, "
                            f"Misses={cache_stats['cache_misses']}, "
                            f"Disk Loads={cache_stats['disk_loads']}, "
                            f"Hit Rate={cache_stats['hit_rate']}, "
                            f"Cached Scripts={cache_stats['cached_scripts']}"
                        )
                except NameError:
                    # audio_cache not defined (caching was disabled)
                    logger.debug("Audio cache not initialized - skipping cache stats")

                if transcript_logger:
                    # Get summary stats
                    summary = transcript_logger.get_summary()
                    logger.info(f"📊 Transcript Summary: {summary}")

                    # Save to local file
                    filename, transcript_data = transcript_logger.save_to_file()
                    if filename and transcript_data:
                        logger.info(f"💾 Full transcript saved to: {filename}")

                        # Upload to S3
                        transcript_s3_url = await transcript_logger.upload_to_s3(filename)

                        # Send to API
                        try:
                            await api_client.send_transcript(
                                room_name=room_name,
                                phone_number=phone,
                                transcript_data=transcript_data,
                                s3_url=transcript_s3_url,
                            )
                        except Exception as api_err:
                            logger.error(f"❌ Failed to send transcript to API: {api_err}")

                        # Optionally clean up local file after upload
                        # os.remove(filename)
                try:
                    from llm_http_logger import export_logs_to_file, compress_log_file, clear_tag_logs
                    import os

                    logger.info(f"🔍 Starting LLM log export for tag: {llm_client_tag}")

                    # Export logs to file
                    log_file, log_count = export_logs_to_file(llm_client_tag, output_dir="llm_logs")
                    logger.info(f"🔍 Export result: file={log_file}, count={log_count}")

                    if log_file and log_count > 0:
                        logger.info(f"📝 Exported {log_count} LLM logs to {log_file}")

                        # Compress file (optional but recommended)
                        logger.info(f"🗜️ Compressing log file...")
                        compressed_file = compress_log_file(log_file)
                        logger.info(f"🗜️ Compressed to: {compressed_file}")

                        # Upload compressed file
                        logger.info(f"📤 Starting upload to backend...")
                        result = await api_client.send_llm_logs_file(
                            room_name=room_name,
                            phone_number=phone,
                            file_path=compressed_file,
                            compressed=True,
                            cleanup_on_success=True  # Delete after upload
                        )
                        logger.info(f"🔍 Upload result: {result}")

                        if result:
                            logger.info(f"✅ LLM logs uploaded successfully")

                            # Clear in-memory logs
                            clear_tag_logs(llm_client_tag)

                            # Delete uncompressed file if compression was used
                            if compressed_file != log_file:
                                try:
                                    os.remove(log_file)
                                except Exception:
                                    pass
                        else:
                            logger.warning(f"⚠️ LLM log upload failed, keeping file: {compressed_file}")
                    else:
                        logger.info(f"ℹ️ No LLM logs to upload for tag={llm_client_tag}")

                except Exception as e:
                    logger.error(f"❌ Failed to export/upload LLM logs: {e}")
                    logger.error(f"Traceback: {traceback.format_exc()}")
            
            except Exception as e:
                logger.error(f"❌ Failed to save/upload transcript: {e}")
                logger.error(f"Traceback: {traceback.format_exc()}")

            # Close API session AFTER all requests are complete
            try:
                await asyncio.wait_for(api_client.close(), timeout=5.0)
                logger.info(f"✅ API client session closed")
            except asyncio.TimeoutError:
                logger.warning(f"⏱️ Timeout closing API client session")
            except Exception as e:
                logger.error(f"❌ Error closing API client: {e}")

    job_ctx.add_shutdown_callback(on_shutdown)
    
    # Add trace flush callback if Langfuse is enabled
    if trace_provider:
        async def flush_trace():
            """Flush traces to Langfuse before shutdown."""
            try:
                trace_provider.force_flush()
                logger.info("✅ Langfuse traces flushed")
            except Exception as e:
                logger.warning(f"⚠️ Failed to flush Langfuse traces: {e}")
        
        job_ctx.add_shutdown_callback(flush_trace)

    # === Set up Comprehensive Event Handlers with Transcript Logging ===

    # DEBUG: Log ALL events to see what LiveKit is actually firing
    EVENT_DEBUG = os.getenv("EVENT_DEBUG", "false").lower() == "true"

    # List of all possible LiveKit session events
    ALL_EVENTS = [
        "user_started_speaking", "user_stopped_speaking", "user_speech_committed",
        "user_input_transcribed", "agent_started_speaking", "agent_stopped_speaking",
        "agent_speech_committed", "llm_response_started", "llm_response_done",
        "conversation_item_added", "user_state_changed", "agent_state_changed",
        "metrics_collected", "turn_started", "turn_ended"
    ]

    if EVENT_DEBUG:
        for event_name in ALL_EVENTS:
            def make_debug_handler(evt_name):
                def handler(event):
                    logger.info(f"🔍 EVENT FIRED: {evt_name} | Event data: {type(event).__name__}")
                return handler
            session.on(event_name)(make_debug_handler(event_name))

    @session.on("user_started_speaking")
    def on_user_started_speaking(event):
        """Handle when user starts speaking."""
        try:
            logger.debug("🎤 User started speaking")
            asyncio.create_task(transcript_logger.log_user_speech_start())
        except Exception as e:
            logger.error(f"Error logging user speech start: {e}")

    @session.on("user_stopped_speaking")
    def on_user_stopped_speaking(event):
        """Handle when user stops speaking - EOU (End of Utterance) detected."""
        try:
            logger.debug("🛑 User stopped speaking (EOU)")
            asyncio.create_task(transcript_logger.log_user_speech_end())
            asyncio.create_task(latency_tracker.mark_user_stopped_speaking())
        except Exception as e:
            logger.error(f"Error logging user speech end: {e}")

    @session.on("user_speech_committed")
    def on_user_speech_committed(event):
        """Handle final user transcript (STT output)."""
        try:
            if hasattr(event, 'text') and event.text:
                user_input = event.text.strip()
                # logger.info(f"👤 USER: \"{user_input}\"")
                asyncio.create_task(transcript_logger.log_user_transcript(user_input))
                asyncio.create_task(latency_tracker.mark_user_transcript_received(user_input))
                # Ensure LLM is triggered after user input
                # This is critical for the first user response after manual greeting
                asyncio.create_task(latency_tracker.mark_llm_input())
                
                # Explicitly trigger LLM response to ensure agent responds
                # The session should auto-trigger, but we ensure it happens
                async def trigger_llm_response():
                    try:
                        # Small delay to ensure transcript is fully committed to conversation
                        await asyncio.sleep(0.2)
                        # Explicitly trigger LLM to generate response
                        if session and hasattr(session, 'generate_reply'):
                            logger.info("🔄 Triggering LLM response after user input")
                            await session.generate_reply()
                        else:
                            logger.warning("⚠️ Session.generate_reply() not available")
                    except Exception as trigger_error:
                        logger.error(f"❌ Failed to trigger LLM response: {trigger_error}")
                        logger.error(f"   Error type: {type(trigger_error).__name__}")
                
                asyncio.create_task(trigger_llm_response())
        except Exception as e:
            logger.error(f"Error logging user transcript: {e}")

    @session.on("user_input_transcribed")
    def on_user_input_transcribed(event):
        """Handle when user input is transcribed (alternative event)."""
        try:
            if hasattr(event, 'text') and event.text:
                user_input = event.text.strip()
                # logger.debug(f"STT transcription: \"{user_input[:60]}...\"")
                # Also log to transcript if not already logged
                asyncio.create_task(transcript_logger.log_user_transcript(user_input))
        except Exception as e:
            logger.error(f"Error handling user input: {e}")

    @session.on("agent_started_speaking")
    def on_agent_started_speaking(event):
        """Handle when agent starts speaking (TTS input)."""
        try:
            if hasattr(event, 'text') and event.text:
                # logger.info(f"🤖 AGENT: \"{event.text}\"")
                asyncio.create_task(transcript_logger.log_agent_speech_start(event.text))
                asyncio.create_task(latency_tracker.mark_tts_start(event.text))
        except Exception as e:
            logger.error(f"Error logging agent speech start: {e}")

    @session.on("agent_stopped_speaking")
    def on_agent_stopped_speaking(event):
        """Handle when agent stops speaking."""
        try:
            logger.debug("🔇 Agent stopped speaking")
            asyncio.create_task(transcript_logger.log_agent_speech_end())
        except Exception as e:
            logger.error(f"Error logging agent speech end: {e}")

    @session.on("agent_speech_committed")
    def on_agent_speech_committed(event):
        """Handle when agent speech is committed."""
        try:
            if hasattr(event, 'text') and event.text:
                asyncio.create_task(transcript_logger.log_event("agent_speech_committed", {"text": event.text}))
        except Exception as e:
            logger.error(f"Error logging agent speech committed: {e}")

    @session.on("llm_response_started")
    def on_llm_response_started(event):
        """Handle when LLM starts generating response."""
        try:
            logger.debug("🤖 LLM processing started")
            asyncio.create_task(transcript_logger.log_event("llm_response_started"))
        except Exception as e:
            logger.error(f"Error logging LLM response start: {e}")

    @session.on("llm_response_done")
    def on_llm_response_done(event):
        """Handle when LLM finishes generating response."""
        try:
            if hasattr(event, 'text') and event.text:
                # logger.debug(f"LLM response: \"{event.text[:60]}...\"")
                asyncio.create_task(transcript_logger.log_llm_output(event.text))
                asyncio.create_task(latency_tracker.mark_llm_output(event.text))
        except Exception as e:
            logger.error(f"Error logging LLM output: {e}")

    @session.on("conversation_item_added")
    def on_conversation_item_added(event):
        """
        Handle when conversation items are committed to chat history.
        This gives us access to the full context sent to LLM.
        """
        try:
            item = event.item if hasattr(event, 'item') else None
            if item:
                # Log the conversation item with role and content
                role = getattr(item, 'role', 'unknown')
                content = getattr(item, 'content', '')

                event_data = {
                    "role": role,
                    "content": content[:200] if isinstance(content, str) else str(content)[:200]  # Truncate for logging
                }

                asyncio.create_task(transcript_logger.log_event("conversation_item_added", event_data))

                # If this is a user message, it means LLM will be called next
                if role == 'user':
                    # logger.debug(f"📝 User message → LLM: \"{content[:60]}...\"")
                    # Mark LLM input time when user message is added (this is the most accurate timing)
                    asyncio.create_task(latency_tracker.mark_llm_input())
        except Exception as e:
            logger.error(f"Error logging conversation item: {e}")

    # === Set up Metrics Collection Handler ===
    @session.on("metrics_collected")
    def on_metrics_collected(event: MetricsCollectedEvent):
        """Handle metrics collection events - log component performance metrics.

        Note: OpenTelemetry automatically captures metrics via the telemetry system.
        We log them here for debugging and observability.
        """
        try:
            # Handle both single metric and iterable cases safely
            metrics_iter = event.metrics
            if not hasattr(metrics_iter, '__iter__') or isinstance(metrics_iter, str):
                # If it's a single metric, wrap it in a list
                metrics_iter = [metrics_iter]
            elif not isinstance(metrics_iter, (list, tuple)):
                # If it's iterable but not a list/tuple, convert to list safely
                try:
                    metrics_iter = list(metrics_iter)
                except Exception:
                    logger.warning(f"⚠️ Could not convert metrics to list, skipping")
                    return

            # Log individual metric details for observability (condensed format)
            for metric in metrics_iter:
                try:
                    metric_type = type(metric).__name__
                    if metric_type == "TTSMetrics":
                        logger.debug(f"📊 TTS: TTFB={metric.ttfb:.3f}s, Duration={metric.audio_duration:.2f}s")
                    elif metric_type == "STTMetrics":
                        logger.debug(f"📊 STT: Duration={metric.audio_duration:.2f}s")
                    elif metric_type == "LLMMetrics":
                        logger.debug(f"📊 LLM: TTFT={metric.ttft:.3f}s, Tokens={metric.total_tokens}")
                    elif metric_type == "EOUMetrics":
                        logger.debug(f"📊 EOU: Delay={metric.end_of_utterance_delay:.3f}s")
                except Exception as metric_error:
                    logger.debug(f"Could not log metric: {metric_error}")
        except Exception as e:
            logger.warning(f"⚠️ Error in metrics collection handler: {e}")
            # Don't let metrics errors break the agent

    # === Set up User Away Event Handler ===
    @session.on("user_state_changed")
    def on_user_state_changed(event):
        """
        Handle user state changes.
        event.new_state can be: 'speaking', 'listening', or 'away'
        """
        try:
            asyncio.create_task(transcript_logger.log_event("user_state_changed", {"state": event.new_state}))

            if event.new_state == "away":
                # Only trigger away handler if user hasn't just spoken
                # Check if we recently received a transcript to avoid false "away" triggers
                logger.info(f"👤 User state changed to: {event.new_state}")
                # Add a small delay to check if transcript is coming
                async def check_and_reprompt():
                    await asyncio.sleep(0.5)  # Wait 500ms to see if transcript arrives
                    # Only reprompt if we still think user is away
                    # (This prevents reprompting right when user is speaking)
                    asyncio.create_task(agent._on_user_away())
                asyncio.create_task(check_and_reprompt())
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
        logger.info("Agent session started")

        # Send in-progress status (skip in console mode)
        if not is_console_mode:
            asyncio.create_task(api_client.send_call_status(
                room_name=room_name,
                phone_number=phone,
                status="in_progress",
            ))

        # For outbound calls, trigger initial agent greeting
        if participant_joined_flag and not is_console_mode and participant_join_time is not None:
            # Get wait time from config (default: 2.0 seconds)
            wait_time = conv_data.get("waitTimeBeforeSpeaking", 2.0)
            logger.info(f"⏱️ Configured wait time before speaking: {wait_time}s")

            # Calculate remaining wait time
            elapsed = time.time() - participant_join_time
            remaining_wait = max(0, wait_time - elapsed)
            if remaining_wait > 0:
                logger.info(f"⏳ Waiting {remaining_wait:.2f}s for participant audio setup...")
                await asyncio.sleep(remaining_wait)

            logger.info("✅ Participant ready - sending initial greeting")
            # Use greeting from conversation data (already cached)
            # Priority: 1) Direct greeting field from API, 2) GREETING_PERMISSION from response_guidance
            greeting = conv_data.get("greeting")

            if not greeting:
                # Fallback to old behavior: Extract from response_guidance (GREETING_PERMISSION)
                response_guidance = conv_data.get("response_guidance", {})
                greeting_data = response_guidance.get("GREETING_PERMISSION", {})
                greeting = greeting_data.get("example", "Namaste. Main Honda two-wheelers se Priya bol rahi hoon.")
                logger.info("Using greeting from response_guidance (GREETING_PERMISSION)")
            else:
                logger.info("Using greeting from direct API field")

            # Remove [WAIT for customer response] markers from greeting
            greeting = greeting.replace("[WAIT for customer response]", "").strip()

            # Substitute variables if any
            for k, v in variables.items():
                greeting = greeting.replace(f"{{{k}}}", str(v))
                greeting = greeting.replace(f"{{{{{k}}}}}", str(v))

            logger.info(f"👋 Sending initial greeting: {greeting}")
            logger.info(f"🔍 DEBUG: TTS type in session: {type(session._tts).__name__ if hasattr(session, '_tts') else 'unknown'}")
            
            try:
                # Check cache first before calling session.say()
                if audio_cache is not None:
                    cached_frames = await audio_cache.get_cached_audio(greeting)
                    if cached_frames:
                        logger.info(f"🎯🎯🎯 CACHE HIT for greeting 🎯🎯🎯 Found cached audio ({len(cached_frames)} frames): \"{greeting[:80]}...\"")
                        logger.info("⚠️ NOTE: Cache integration with session.say() pending - using TTS synthesis for now")
                        # TODO: Integrate cached audio to actually use it instead of synthesizing
                        await session.say(greeting)
                    else:
                        logger.info(f"⚠️⚠️⚠️ CACHE MISS for greeting ⚠️⚠️⚠️ Using TTS synthesis: \"{greeting[:80]}...\"")
                        await session.say(greeting)
                else:
                    # No cache available, use session.say() directly
                    logger.info(f"🔍 DEBUG: Calling session.say() with greeting...")
                    await session.say(greeting)
                
                await transcript_logger.log_event("initial_greeting", {"text": greeting})
                logger.info("✅ Initial greeting sent successfully")
                # After greeting, ensure the agent is ready to respond to user input
                # The session will automatically handle the next turn when user speaks
            except Exception as greeting_error:
                logger.error(f"❌ Failed to send initial greeting: {greeting_error}")
                traceback.print_exc()
                # Fallback: try agent.say() if session.say() fails
                try:
                    await agent.say(greeting)
                    logger.info("✅ Initial greeting sent via agent.say() fallback")
                except Exception as fallback_error:
                    logger.error(f"❌ Fallback greeting also failed: {fallback_error}")

    except Exception as e:
        logger.error(f"Failed to start agent session: {e}")
        traceback.print_exc()
        
        # Send failed status with retry to ensure it's sent
        await api_client.send_call_status_with_retry(
            room_name=room_name,
            phone_number=phone,
            status="failed",
            duration=0,
            error_message=str(e),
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
            shutdown_process_timeout=120.0,  # Increase from default 60s to allow shutdown callbacks to complete
        )
    )


# Update: Calls between the llm and agent are now being stored in the db. Will push this in production with the help of hitesh in a while.