"""
PROBLEM 1: stream_from_tokens blocks on all TTS finishing
PROBLEM 2: You only start yielding AFTER EndOfUtterance
PROBLEM 3: say() and say_streaming() re-buffer audio
"""

"""
Low-Latency Streaming TTS Pipeline

Implements token-level streaming from LLM → chunk buffering → cache lookup →
Cartesia TTS with continuations → ordered audio playback.

Architecture:
    LLM Tokens → ChunkBuffer → ChunkAudioCache → CartesiaStreamingTTS → AudioQueue → Playback

Key Features:
    - Semantic chunk boundaries (punctuation, word count, timeout)
    - Two-layer cache (memory LRU + disk persistence)
    - Cartesia continuations for prosody preservation
    - Ordered playback with out-of-order handling
    - Backpressure and failure recovery
"""

import asyncio
import hashlib
import json
import os
import re
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import AsyncIterator, Callable, Dict, List, Optional, Tuple

import logging
import aiofiles

logger = logging.getLogger("agent")


# =============================================================================
# DATA STRUCTURES
# =============================================================================


class BoundaryType(Enum):
    """Type of boundary that triggered a chunk flush."""
    NONE = "none"
    SENTENCE_END = "sentence_end"
    CLAUSE_BOUNDARY = "clause_boundary"
    WORD_COUNT = "word_count"
    TIMEOUT = "timeout"
    STREAM_END = "stream_end"
    FORCE = "force"


@dataclass
class Chunk:
    """A semantic chunk of text ready for TTS synthesis."""
    text: str
    index: int
    is_first: bool = True
    is_final: bool = False
    boundary_type: BoundaryType = BoundaryType.NONE
    context: str = ""  # Previous chunk's tail for prosody context
    created_at: float = field(default_factory=time.time)

    def __repr__(self):
        return f"Chunk({self.index}, '{self.text[:30]}...', {self.boundary_type.value})"


@dataclass
class AudioSegment:
    """Audio data for a chunk, ready for playback."""
    chunk_index: int
    audio_data: bytes
    is_cached: bool = False
    is_partial: bool = False
    is_complete: bool = True
    sample_rate: int = 24000
    num_channels: int = 1


@dataclass
class CacheEntry:
    """Entry in the audio cache."""
    audio_data: bytes
    created_at: float
    expires_at: float
    text_preview: str = ""
    sample_rate: int = 24000

    def is_expired(self) -> bool:
        return time.time() > self.expires_at


class EndOfUtteranceMarker:
    """Marker indicating end of an utterance in the audio queue."""
    pass


# =============================================================================
# CHUNK BUFFER - Token to Semantic Chunk Conversion
# =============================================================================


class ChunkBuffer:
    """
    Buffers LLM tokens and emits semantic chunks suitable for TTS.

    Flush Rules (priority order):
    1. Sentence end (.!?) - flush immediately
    2. Clause boundary (,;:) with 2+ words - flush
    3. Word count >= MAX_WORDS - force flush
    4. Timeout elapsed - flush what we have
    5. Stream end - flush remaining
    """

    # Configuration
    MIN_WORDS = 1           # Minimum words before allowing flush
    MAX_WORDS = 5           # Force flush at this word count
    TIMEOUT_MS = 200        # Max wait for semantic boundary
    CONTEXT_CHARS = 0      # Characters to keep as context for next chunk

    # Boundary markers
    SENTENCE_ENDERS = {'.', '!', '?', '।'}
    CLAUSE_MARKERS = {',', ';', ':'}

    def __init__(self):
        self.buffer: str = ""
        self.word_count: int = 0
        self.last_flush_time: float = time.time()
        self.context_window: str = ""
        self.chunk_index: int = 0
        self.is_first_chunk: bool = True
        self._pending_chunks: List[Chunk] = []

    def reset(self):
        """Reset buffer state for new utterance."""
        self.buffer = ""
        self.word_count = 0
        self.last_flush_time = time.time()
        self.context_window = ""
        self.chunk_index = 0
        self.is_first_chunk = True
        self._pending_chunks.clear()

    def add_token(self, token: str) -> List[Chunk]:
        """
        Add a token to the buffer and return any chunks ready for synthesis.

        Args:
            token: Raw token from LLM stream

        Returns:
            List of Chunk objects ready for TTS (usually 0 or 1)
        """
        self.buffer += token
        self.word_count = self._count_words(self.buffer)

        chunks = []

        # Check flush conditions
        should_flush, boundary_type = self._check_flush_conditions()

        while should_flush and self.buffer.strip():
            chunk = self._extract_chunk(boundary_type)
            if chunk:
                chunks.append(chunk)

            # Check if remaining buffer also needs flushing
            should_flush, boundary_type = self._check_flush_conditions()

        return chunks

    def flush_remaining(self) -> List[Chunk]:
        """Flush any remaining content in buffer (called at stream end)."""
        chunks = []

        if self.buffer.strip():
            chunk = self._extract_chunk(BoundaryType.STREAM_END)
            if chunk:
                chunk.is_final = True
                chunks.append(chunk)

        return chunks

    def force_flush(self) -> List[Chunk]:
        """Force flush current buffer (used for timeout)."""
        chunks = []

        if self.buffer.strip() and self.word_count >= self.MIN_WORDS:
            chunk = self._extract_chunk(BoundaryType.FORCE)
            if chunk:
                chunks.append(chunk)

        return chunks

    def should_timeout_flush(self) -> bool:
        """Check if buffer should be flushed due to timeout."""
        if not self.buffer.strip():
            return False

        if self.word_count < self.MIN_WORDS:
            return False

        elapsed_ms = (time.time() - self.last_flush_time) * 1000
        return elapsed_ms >= self.TIMEOUT_MS

    def _check_flush_conditions(self) -> Tuple[bool, BoundaryType]:
        """Check if buffer should be flushed and why."""

        # Priority 1: Sentence end
        if self._contains_sentence_end() and self.word_count >= self.MIN_WORDS:
            return True, BoundaryType.SENTENCE_END

        # Priority 3: Word count threshold
        if self.word_count >= self.MAX_WORDS:
            return True, BoundaryType.WORD_COUNT
        
        # Priority 2: Clause boundary with enough content
        if self._contains_clause_marker() and self.word_count >= self.MIN_WORDS:
            return True, BoundaryType.CLAUSE_BOUNDARY

        

        # Priority 4: Timeout (checked externally via should_timeout_flush)

        return False, BoundaryType.NONE

    def _contains_sentence_end(self) -> bool:
        """Check if buffer contains a sentence-ending boundary."""
        for i, char in enumerate(self.buffer):
            if char in self.SENTENCE_ENDERS:
                # Must be followed by space or end of buffer
                next_char = self.buffer[i + 1] if i + 1 < len(self.buffer) else None
                if next_char is None or next_char.isspace():
                    return True
        return False

    def _contains_clause_marker(self) -> bool:
        """Check if buffer contains a clause boundary marker."""
        for i, char in enumerate(self.buffer):
            if char in self.CLAUSE_MARKERS:
                # Must be followed by space
                next_char = self.buffer[i + 1] if i + 1 < len(self.buffer) else None
                if next_char and next_char.isspace():
                    return True
        return False

    def _find_boundary_position(self, boundary_type: BoundaryType) -> int:
        """Find the position to split the buffer."""

        if boundary_type == BoundaryType.SENTENCE_END:
            # Find sentence ender followed by space/end
            for i, char in enumerate(self.buffer):
                if char in self.SENTENCE_ENDERS:
                    next_char = self.buffer[i + 1] if i + 1 < len(self.buffer) else None
                    if next_char is None or next_char.isspace():
                        return i + 1  # Include the punctuation

        elif boundary_type == BoundaryType.CLAUSE_BOUNDARY:
            # Find clause marker followed by space
            for i, char in enumerate(self.buffer):
                if char in self.CLAUSE_MARKERS:
                    next_char = self.buffer[i + 1] if i + 1 < len(self.buffer) else None
                    if next_char and next_char.isspace():
                        return i + 1  # Include the punctuation

        # Default: flush entire buffer
        return len(self.buffer)

    def _extract_chunk(self, boundary_type: BoundaryType) -> Optional[Chunk]:
        """Extract a chunk from the buffer."""

        if not self.buffer.strip():
            return None

        pos = self._find_boundary_position(boundary_type)

        chunk_text = self.buffer[:pos]

        # Include trailing whitespace for continuation compatibility
        if pos < len(self.buffer) and self.buffer[pos].isspace():
            chunk_text += self.buffer[pos]
            pos += 1

        # Skip if chunk is empty after stripping
        if not chunk_text.strip():
            self.buffer = self.buffer[pos:]
            return None

        chunk = Chunk(
            text=chunk_text,
            index=self.chunk_index,
            is_first=self.is_first_chunk,
            boundary_type=boundary_type,
            context=self.context_window
        )

        # Update state
        self.buffer = self.buffer[pos:]
        self.word_count = self._count_words(self.buffer)
        self.context_window = chunk_text[-self.CONTEXT_CHARS:]
        self.chunk_index += 1
        self.is_first_chunk = False
        self.last_flush_time = time.time()

        return chunk

    @staticmethod
    def _count_words(text: str) -> int:
        """Count words in text."""
        return len(text.split())


# =============================================================================
# CHUNK AUDIO CACHE - Two-Layer Caching (Memory + Disk)
# =============================================================================


class ChunkAudioCache:
    """
    Two-layer audio cache for TTS chunks.

    Layer 1 (Memory): LRU cache with TTL, O(1) lookup
    Layer 2 (Disk): Persistent storage with sharded directories

    Cache Key: SHA256(normalized_text + voice_id + language)[:16]
    """

    # Configuration
    MEMORY_MAX_ITEMS = 500
    DISK_MAX_SIZE_MB = 1024
    ENTRY_TTL_SECONDS = 3600  # 1 hour
    CACHE_DIR = "streaming-audio-cache"

    def __init__(
        self,
        voice_id: str,
        language: str = "en",
        cache_dir: Optional[str] = None,
        max_memory_items: int = MEMORY_MAX_ITEMS,
        ttl_seconds: int = ENTRY_TTL_SECONDS
    ):
        self.voice_id = voice_id
        self.language = language
        self.cache_dir = Path(cache_dir or self.CACHE_DIR)
        self.max_memory_items = max_memory_items
        self.ttl_seconds = ttl_seconds

        # Memory cache (LRU via OrderedDict)
        self._memory_cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._memory_lock = asyncio.Lock()

        # Disk I/O semaphore to limit concurrent operations
        self._disk_semaphore = asyncio.Semaphore(10)

        # Statistics
        self._stats = {
            "memory_hits": 0,
            "disk_hits": 0,
            "misses": 0,
            "writes": 0
        }

        # Create cache directory
        os.makedirs(self.cache_dir, exist_ok=True)
        logger.info(f"ChunkAudioCache initialized: {self.cache_dir.absolute()}")

    def generate_cache_key(self, text: str) -> str:
        """Generate cache key from text."""
        normalized = self._normalize_text(text)
        key_material = f"{normalized}|{self.voice_id}|{self.language}"
        return hashlib.sha256(key_material.encode()).hexdigest()[:16]

    async def get(self, key: str) -> Optional[bytes]:
        """
        Lookup audio data by key. Checks memory first, then disk.

        Returns:
            Audio bytes if found, None otherwise
        """
        # Layer 1: Memory cache
        async with self._memory_lock:
            if key in self._memory_cache:
                entry = self._memory_cache[key]

                if entry.is_expired():
                    del self._memory_cache[key]
                else:
                    # Move to end (most recently used)
                    self._memory_cache.move_to_end(key)
                    self._stats["memory_hits"] += 1
                    logger.debug(f"Cache HIT (memory): {key}")
                    return entry.audio_data

        # Layer 2: Disk cache
        disk_path = self._get_disk_path(key)

        if disk_path.exists():
            try:
                async with self._disk_semaphore:
                    async with aiofiles.open(disk_path, 'rb') as f:
                        audio_data = await f.read()

                # Validate audio data
                if self._validate_audio(audio_data):
                    # Promote to memory cache
                    await self._put_memory(key, audio_data)
                    self._stats["disk_hits"] += 1
                    logger.debug(f"Cache HIT (disk): {key}")
                    return audio_data
                else:
                    # Corrupted cache entry, remove it
                    logger.warning(f"Cache CORRUPTED, removing: {key}")
                    await self._remove_disk(key)
            except Exception as e:
                logger.warning(f"Disk cache read error: {e}")

        # Cache miss
        self._stats["misses"] += 1
        logger.debug(f"Cache MISS: {key}")
        return None

    async def put(self, key: str, audio_data: bytes, text_preview: str = ""):
        """
        Store audio data in both memory and disk cache.

        Args:
            key: Cache key
            audio_data: PCM audio bytes
            text_preview: Original text (for metadata)
        """
        # Validate before caching
        if not self._validate_audio(audio_data):
            logger.warning(f"Refusing to cache invalid audio: {key}")
            return

        # Layer 1: Memory (synchronous part)
        await self._put_memory(key, audio_data, text_preview)

        # Layer 2: Disk (async, non-blocking)
        asyncio.create_task(self._put_disk(key, audio_data, text_preview))

        self._stats["writes"] += 1

    async def _put_memory(self, key: str, audio_data: bytes, text_preview: str = ""):
        """Store in memory cache with LRU eviction."""
        async with self._memory_lock:
            # Evict if at capacity
            while len(self._memory_cache) >= self.max_memory_items:
                # Remove oldest (first item)
                oldest_key = next(iter(self._memory_cache))
                del self._memory_cache[oldest_key]
                logger.debug(f"Cache evicted (LRU): {oldest_key}")

            self._memory_cache[key] = CacheEntry(
                audio_data=audio_data,
                created_at=time.time(),
                expires_at=time.time() + self.ttl_seconds,
                text_preview=text_preview[:50]
            )

    async def _put_disk(self, key: str, audio_data: bytes, text_preview: str = ""):
        """Persist to disk cache."""
        try:
            disk_path = self._get_disk_path(key)
            meta_path = disk_path.with_suffix('.meta.json')

            # Ensure directory exists
            disk_path.parent.mkdir(parents=True, exist_ok=True)

            async with self._disk_semaphore:
                # Write audio
                async with aiofiles.open(disk_path, 'wb') as f:
                    await f.write(audio_data)

                # Write metadata
                metadata = {
                    "key": key,
                    "size_bytes": len(audio_data),
                    "created_at": time.time(),
                    "voice_id": self.voice_id,
                    "language": self.language,
                    "text_preview": text_preview[:100]
                }
                async with aiofiles.open(meta_path, 'w') as f:
                    await f.write(json.dumps(metadata, indent=2))

            logger.debug(f"Cache written to disk: {key}")
        except Exception as e:
            logger.warning(f"Disk cache write error: {e}")

    async def _remove_disk(self, key: str):
        """Remove entry from disk cache."""
        try:
            disk_path = self._get_disk_path(key)
            meta_path = disk_path.with_suffix('.meta.json')

            if disk_path.exists():
                os.remove(disk_path)
            if meta_path.exists():
                os.remove(meta_path)
        except Exception as e:
            logger.warning(f"Disk cache remove error: {e}")

    def _get_disk_path(self, key: str) -> Path:
        """Get disk path for a cache key (sharded directory structure)."""
        shard = key[:2]
        return self.cache_dir / shard / f"{key}.pcm"

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalize text for cache key generation."""
        normalized = text.lower()
        normalized = re.sub(r'\s+', ' ', normalized)
        normalized = normalized.strip()
        return normalized

    @staticmethod
    def _validate_audio(audio_data: bytes) -> bool:
        """Validate audio data is not corrupted."""
        # Minimum size check
        if len(audio_data) < 100:
            return False

        # Could add more validation (header check, sample validation)
        return True

    def get_stats(self) -> dict:
        """Get cache statistics."""
        total = self._stats["memory_hits"] + self._stats["disk_hits"] + self._stats["misses"]
        hit_rate = (
            (self._stats["memory_hits"] + self._stats["disk_hits"]) / total * 100
            if total > 0 else 0
        )

        return {
            "memory_hits": self._stats["memory_hits"],
            "disk_hits": self._stats["disk_hits"],
            "misses": self._stats["misses"],
            "writes": self._stats["writes"],
            "hit_rate": f"{hit_rate:.1f}%",
            "memory_entries": len(self._memory_cache),
            "cache_dir": str(self.cache_dir.absolute())
        }

    async def clear_memory(self):
        """Clear memory cache."""
        async with self._memory_lock:
            self._memory_cache.clear()
        logger.info("Memory cache cleared")


# =============================================================================
# CARTESIA STREAMING TTS - WebSocket Client with Continuations
# =============================================================================


class CartesiaStreamingTTS:
    """
    Streaming TTS client for Cartesia with continuation support.

    Uses WebSocket for low-latency streaming synthesis.
    Supports context_id for prosody continuity across chunks.
    """

    def __init__(
        self,
        api_key: str,
        voice_id: str,
        model_id: str = "sonic-3",
        language: str = "en",
        sample_rate: int = 24000
    ):
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id
        self.language = language
        self.sample_rate = sample_rate

        self._ws = None
        self._context_id: Optional[str] = None
        self._is_connected = False

    def new_context(self) -> str:
        """Generate new context ID for a new utterance."""
        self._context_id = str(uuid.uuid4())
        return self._context_id

    @property
    def context_id(self) -> Optional[str]:
        return self._context_id

    async def synthesize(
        self,
        text: str,
        is_continuation: bool = False
    ) -> AsyncIterator[bytes]:
        """
        Synthesize text to audio, yielding PCM chunks as they arrive.

        Args:
            text: Text to synthesize
            is_continuation: If True, uses continue=true for prosody continuity

        Yields:
            PCM audio bytes chunks
        """
        # For now, use the synchronous cartesia SDK
        # In production, this would use WebSocket for true streaming
        from cartesia import Cartesia

        client = Cartesia(api_key=self.api_key)

        try:
            # Use the bytes iterator for streaming
            audio_iter = client.tts.bytes(
                model_id=self.model_id,
                transcript=text,
                voice={"mode": "id", "id": self.voice_id},
                language=self.language,
                output_format={
                    "container": "raw",
                    "encoding": "pcm_s16le",
                    "sample_rate": self.sample_rate
                },
                # Note: continuation support depends on Cartesia SDK version
                # context_id=self._context_id,
                # _experimental_continuation=is_continuation,
            )

            for chunk in audio_iter:
                yield chunk

        except Exception as e:
            logger.error(f"TTS synthesis error: {e}")
            raise

    async def synthesize_full(self, text: str, is_continuation: bool = False) -> bytes:
        """Synthesize text and return complete audio."""
        chunks = []
        async for chunk in self.synthesize(text, is_continuation):
            chunks.append(chunk)
        return b''.join(chunks)


# =============================================================================
# STREAMING TTS ENGINE - Main Orchestrator
# =============================================================================


class StreamingTTSEngine:
    """
    Main orchestrator for low-latency streaming TTS.

    Coordinates:
    - Token buffering into semantic chunks
    - Cache lookup for each chunk
    - TTS synthesis with continuations
    - Ordered audio playback queue

    Usage:
        engine = StreamingTTSEngine(voice_id="...", api_key="...")

        async for audio_segment in engine.stream_from_tokens(llm_token_stream):
            await play_audio(audio_segment.audio_data)
    """

    # Configuration
    MAX_PENDING_TTS = 3      # Max concurrent TTS requests
    AUDIO_QUEUE_SIZE = 10    # Max queued audio segments
    TIMEOUT_CHECK_MS = 50    # How often to check for buffer timeout

    def __init__(
        self,
        voice_id: str,
        api_key: str,
        language: str = "en",
        model_id: str = "sonic-3",
        sample_rate: int = 24000,
        cache_dir: Optional[str] = None,
        enable_cache: bool = True
    ):
        self.voice_id = voice_id
        self.api_key = api_key
        self.language = language
        self.sample_rate = sample_rate
        self.enable_cache = enable_cache

        # Components
        self.buffer = ChunkBuffer()
        self.cache = ChunkAudioCache(
            voice_id=voice_id,
            language=language,
            cache_dir=cache_dir
        ) if enable_cache else None
        self.tts = CartesiaStreamingTTS(
            api_key=api_key,
            voice_id=voice_id,
            model_id=model_id,
            language=language,
            sample_rate=sample_rate
        )

        # State
        self._audio_queue: asyncio.Queue[AudioSegment | EndOfUtteranceMarker] = asyncio.Queue(
            maxsize=self.AUDIO_QUEUE_SIZE
        )
        self._pending_tts: Dict[int, asyncio.Task] = {}
        self._is_cancelled = False
        self._tts_semaphore = asyncio.Semaphore(self.MAX_PENDING_TTS)

        # Statistics
        self._stats = {
            "chunks_processed": 0,
            "cache_hits": 0,
            "tts_calls": 0,
            "total_latency_ms": 0
        }

    async def stream_from_tokens(
        self,
        token_stream: AsyncIterator[str]
    ) -> AsyncIterator[AudioSegment]:
        """
        Stream audio segments from an LLM token stream.

        Args:
            token_stream: Async iterator yielding LLM tokens

        Yields:
            AudioSegment objects in order
        """
        # Reset state for new utterance
        self._reset()
        self.tts.new_context()
        logger.debug("[stream_from_tokens] Started processing token stream")

        # Start timeout monitor
        timeout_task = asyncio.create_task(self._timeout_monitor())

        try:
            # Process tokens
            token_count = 0
            async for token in token_stream:
                token_count += 1
                if self._is_cancelled:
                    break

                # Add to buffer and get any ready chunks
                chunks = self.buffer.add_token(token)

                for chunk in chunks:
                    logger.debug(f"[stream_from_tokens] Scheduling chunk {chunk.index}: '{chunk.text[:30]}...'")
                    await self._schedule_chunk(chunk)

            logger.debug(f"[stream_from_tokens] Processed {token_count} tokens, buffer has: '{self.buffer.buffer[:30]}...'")

            # Flush remaining buffer
            final_chunks = self.buffer.flush_remaining()
            logger.debug(f"[stream_from_tokens] Flushing {len(final_chunks)} final chunks")
            for chunk in final_chunks:
                logger.debug(f"[stream_from_tokens] Scheduling final chunk {chunk.index}: '{chunk.text[:30]}...'")
                await self._schedule_chunk(chunk)

            # Wait for all pending TTS to complete
            if self._pending_tts:
                await asyncio.gather(*self._pending_tts.values(), return_exceptions=True)

            # Signal end of utterance
            await self._audio_queue.put(EndOfUtteranceMarker())

            # Yield all audio segments in order
            next_expected = 0
            out_of_order: Dict[int, AudioSegment] = {}

            while True:
                item = await self._audio_queue.get()

                if isinstance(item, EndOfUtteranceMarker):
                    break

                segment = item

                if segment.chunk_index == next_expected:
                    yield segment
                    next_expected += 1

                    # Yield any buffered segments that are now in order
                    while next_expected in out_of_order:
                        yield out_of_order.pop(next_expected)
                        next_expected += 1
                else:
                    # Buffer for later
                    out_of_order[segment.chunk_index] = segment

            # Yield any remaining out-of-order segments
            for idx in sorted(out_of_order.keys()):
                yield out_of_order[idx]

        finally:
            timeout_task.cancel()
            try:
                await timeout_task
            except asyncio.CancelledError:
                pass

    async def synthesize_text(self, text: str) -> AsyncIterator[AudioSegment]:
        """
        Synthesize a complete text string (non-streaming mode).

        Useful for static prompts or pre-generated responses.
        """
        logger.debug(f"[synthesize_text] Starting synthesis for: {text[:50]}...")

        # Create a simple token stream from the text
        async def text_tokens():
            # Emit text word by word to simulate streaming
            words = text.split()
            logger.debug(f"[synthesize_text] Emitting {len(words)} words as tokens")
            for i, word in enumerate(words):
                if i > 0:
                    yield " "
                yield word

        segment_count = 0
        async for segment in self.stream_from_tokens(text_tokens()):
            segment_count += 1
            logger.debug(f"[synthesize_text] Yielding segment {segment_count}: {len(segment.audio_data)} bytes, cached={segment.is_cached}")
            yield segment

        logger.debug(f"[synthesize_text] Completed with {segment_count} segments")

    async def synthesize_text_full(self, text: str) -> bytes:
        """Synthesize text and return complete audio bytes."""
        chunks = []
        async for segment in self.synthesize_text(text):
            chunks.append(segment.audio_data)
        return b''.join(chunks)

    async def _schedule_chunk(self, chunk: Chunk):
        """Schedule a chunk for synthesis (with cache check)."""
        start_time = time.time()

        cache_key = self.cache.generate_cache_key(chunk.text) if self.cache else None

        # Check cache
        cached_audio = None
        if self.cache and cache_key:
            cached_audio = await self.cache.get(cache_key)

        if cached_audio is not None:
            # Cache hit - queue immediately
            self._stats["cache_hits"] += 1
            segment = AudioSegment(
                chunk_index=chunk.index,
                audio_data=cached_audio,
                is_cached=True,
                sample_rate=self.sample_rate
            )
            await self._audio_queue.put(segment)

            latency = (time.time() - start_time) * 1000
            self._stats["total_latency_ms"] += latency
            logger.info(f"CACHE HIT chunk {chunk.index}: {latency:.1f}ms")
        else:
            # Cache miss - synthesize
            self._stats["tts_calls"] += 1
            task = asyncio.create_task(
                self._synthesize_and_queue(chunk, cache_key, start_time)
            )
            self._pending_tts[chunk.index] = task

        self._stats["chunks_processed"] += 1

    async def _synthesize_and_queue(
        self,
        chunk: Chunk,
        cache_key: Optional[str],
        start_time: float
    ):
        """Synthesize a chunk and add to queue."""
        try:
            async with self._tts_semaphore:
                audio_data = await self.tts.synthesize_full(
                    chunk.text,
                    is_continuation=not chunk.is_first
                )

            # Cache the result
            if self.cache and cache_key and audio_data:
                await self.cache.put(cache_key, audio_data, chunk.text)

            # Queue for playback
            segment = AudioSegment(
                chunk_index=chunk.index,
                audio_data=audio_data,
                is_cached=False,
                sample_rate=self.sample_rate
            )
            await self._audio_queue.put(segment)

            latency = (time.time() - start_time) * 1000
            self._stats["total_latency_ms"] += latency
            logger.info(f"TTS chunk {chunk.index}: {latency:.1f}ms, {len(audio_data)} bytes")

        except Exception as e:
            logger.error(f"TTS error for chunk {chunk.index}: {e}")
            # Put empty segment to maintain ordering
            segment = AudioSegment(
                chunk_index=chunk.index,
                audio_data=b'',
                is_cached=False
            )
            await self._audio_queue.put(segment)

        finally:
            self._pending_tts.pop(chunk.index, None)

    async def _timeout_monitor(self):
        """Periodically check for buffer timeout."""
        while True:
            await asyncio.sleep(self.TIMEOUT_CHECK_MS / 1000)

            if self.buffer.should_timeout_flush():
                chunks = self.buffer.force_flush()
                for chunk in chunks:
                    await self._schedule_chunk(chunk)

    def _reset(self):
        """Reset state for new utterance."""
        self.buffer.reset()
        self._pending_tts.clear()
        self._is_cancelled = False

        # Clear queue
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def cancel(self):
        """Cancel ongoing synthesis."""
        self._is_cancelled = True

        for task in self._pending_tts.values():
            task.cancel()

        self._pending_tts.clear()

    def get_stats(self) -> dict:
        """Get engine statistics."""
        stats = dict(self._stats)

        if stats["chunks_processed"] > 0:
            stats["avg_latency_ms"] = stats["total_latency_ms"] / stats["chunks_processed"]
            stats["cache_hit_rate"] = f"{stats['cache_hits'] / stats['chunks_processed'] * 100:.1f}%"
        else:
            stats["avg_latency_ms"] = 0
            stats["cache_hit_rate"] = "0%"

        if self.cache:
            stats["cache"] = self.cache.get_stats()

        return stats

    async def close(self):
        """Clean up resources and cancel pending tasks."""
        logger.debug("[StreamingTTSEngine] Closing and cleaning up")
        self._is_cancelled = True

        # Cancel all pending TTS tasks
        for task in list(self._pending_tts.values()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._pending_tts.clear()

        # Clear the audio queue
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        logger.debug("[StreamingTTSEngine] Cleanup complete")


# =============================================================================
# LIVEKIT INTEGRATION - Wrapper for AgentSession
# =============================================================================


class StreamingTTSWrapper:
    """
    Wrapper that integrates StreamingTTSEngine with LiveKit AgentSession.

    Provides a say() method that uses streaming TTS with caching.
    """

    def __init__(
        self,
        engine: StreamingTTSEngine,
        session  # AgentSession
    ):
        self.engine = engine
        self.session = session
        self._stats = {"utterances": 0}

    async def say(self, text: str):
        """
        Speak text using streaming TTS with caching.

        Converts text to audio segments and plays through session.
        """
        from livekit import rtc

        audio_frames = []

        async for segment in self.engine.synthesize_text(text):
            if segment.audio_data:
                # Convert to AudioFrame
                frame = rtc.AudioFrame(
                    data=segment.audio_data,
                    sample_rate=segment.sample_rate,
                    num_channels=segment.num_channels,
                    samples_per_channel=len(segment.audio_data) // 2  # 16-bit samples
                )
                audio_frames.append(frame)

        if audio_frames:
            # Create audio generator
            async def audio_generator():
                for frame in audio_frames:
                    yield frame

            # Play through session
            await self.session.say(text, audio=audio_generator())

        self._stats["utterances"] += 1

    async def say_streaming(
        self,
        token_stream: AsyncIterator[str],
        text_for_context: str = ""
    ):
        """
        Speak from an LLM token stream with real-time TTS.

        This provides the lowest latency by starting playback
        before the full response is available.
        """
        from livekit import rtc

        collected_text = []

        # Wrap token stream to collect text
        async def collecting_stream():
            async for token in token_stream:
                collected_text.append(token)
                yield token

        audio_frames = []

        async for segment in self.engine.stream_from_tokens(collecting_stream()):
            if segment.audio_data:
                frame = rtc.AudioFrame(
                    data=segment.audio_data,
                    sample_rate=segment.sample_rate,
                    num_channels=segment.num_channels,
                    samples_per_channel=len(segment.audio_data) // 2
                )
                audio_frames.append(frame)

        if audio_frames:
            full_text = text_for_context or ''.join(collected_text)

            async def audio_generator():
                for frame in audio_frames:
                    yield frame

            await self.session.say(full_text, audio=audio_generator())

        self._stats["utterances"] += 1

    def get_stats(self) -> dict:
        """Get wrapper statistics."""
        return {
            **self._stats,
            "engine": self.engine.get_stats()
        }


# =============================================================================
# FACTORY FUNCTIONS
# =============================================================================


def create_streaming_tts_engine(
    voice_id: str,
    api_key: Optional[str] = None,
    language: str = "en",
    enable_cache: bool = True,
    cache_dir: Optional[str] = None
) -> StreamingTTSEngine:
    """
    Factory function to create a StreamingTTSEngine.

    Args:
        voice_id: Cartesia voice ID
        api_key: Cartesia API key (defaults to CARTESIA_API_KEY env var)
        language: Language code
        enable_cache: Whether to enable caching
        cache_dir: Custom cache directory

    Returns:
        Configured StreamingTTSEngine instance
    """
    if api_key is None:
        api_key = os.getenv("CARTESIA_API_KEY")
        if not api_key:
            raise ValueError("CARTESIA_API_KEY not set")

    return StreamingTTSEngine(
        voice_id=voice_id,
        api_key=api_key,
        language=language,
        enable_cache=enable_cache,
        cache_dir=cache_dir
    )


async def test_streaming_engine():
    """Test the streaming TTS engine."""

    # Mock LLM token stream
    async def mock_llm_stream():
        text = "Hello, my name is Sarah. How can I help you today? I'm here to assist with any questions you might have about our services."

        words = text.split()
        for i, word in enumerate(words):
            if i > 0:
                yield " "
            yield word
            await asyncio.sleep(0.05)  # Simulate LLM token delay

    # Create engine
    engine = StreamingTTSEngine(
        voice_id="test-voice-id",
        api_key="test-api-key",
        enable_cache=False  # Disable cache for testing without real TTS
    )

    print("Testing ChunkBuffer...")

    # Test buffer
    buffer = ChunkBuffer()
    chunks = []

    async for token in mock_llm_stream():
        token_chunks = buffer.add_token(token)
        chunks.extend(token_chunks)

    # Flush remaining
    chunks.extend(buffer.flush_remaining())

    print(f"Generated {len(chunks)} chunks:")
    for chunk in chunks:
        print(f"  {chunk}")

    print("\nChunkBuffer test complete!")


if __name__ == "__main__":
    asyncio.run(test_streaming_engine())
