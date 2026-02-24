import os
import json
import time
import asyncio
from typing import Any, Optional

# from . import agent  # if needed for logger, or just import logger directly if it's global
import logging

logger = logging.getLogger("outbound-caller")

LLM_LOG_DIR = os.getenv("LLM_LOG_DIR", "./llm_logs")
os.makedirs(LLM_LOG_DIR, exist_ok=True)

LLM_LOG_ENABLE = os.getenv("LLM_LOG_ENABLE", "true").lower() == "true"


async def _write_jsonl(path: str, data: dict):
    """Write one JSON line asynchronously so we don't block the event loop."""
    def _write():
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
    await asyncio.to_thread(_write)


class LoggingLLM:
    """
    Wraps a LiveKit/OpenAI LLM client and logs every request/response pair to a JSONL file.
    """

    def __init__(
        self,
        inner_llm: Any,
        *,
        room_name: Optional[str] = None,
        conv_id: Optional[int] = None,
        agent_name: Optional[str] = None,
    ):
        self._inner = inner_llm
        self.room_name = room_name
        self.conv_id = conv_id
        self.agent_name = agent_name

    async def generate(self, *args, **kwargs):
        """Intercept generate() calls; adapt this if your LLM uses a different main method."""
        if not LLM_LOG_ENABLE:
            return await self._inner.generate(*args, **kwargs)

        start = time.time()
        log_entry = {
            "ts": int(start * 1000),
            "room": self.room_name,
            "conv_id": self.conv_id,
            "agent_name": self.agent_name,
            "method": "generate",
            "request": {
                "args": [repr(a)[:500] for a in args],    # keep size small
                "kwargs": {k: repr(v)[:500] for k, v in kwargs.items()},
            },
        }

        try:
            response = await self._inner.generate(*args, **kwargs)
            end = time.time()
            log_entry["latency_ms"] = round((end - start) * 1000, 1)
            # Try to extract text; fall back to repr
            try:
                if isinstance(response, dict) and "text" in response:
                    text = response["text"]
                else:
                    text = repr(response)
            except Exception:
                text = repr(response)
            log_entry["response"] = str(text)[:2000]  # truncate

            filename = os.path.join(
                LLM_LOG_DIR,
                f"llm_calls_{time.strftime('%Y%m%d')}.jsonl",
            )
            await _write_jsonl(filename, log_entry)

            return response
        except Exception as e:
            end = time.time()
            log_entry["latency_ms"] = round((end - start) * 1000, 1)
            log_entry["error"] = str(e)
            filename = os.path.join(
                LLM_LOG_DIR,
                f"llm_calls_{time.strftime('%Y%m%d')}.jsonl",
            )
            await _write_jsonl(filename, log_entry)
            logger.error(f"LLM call failed, logged to {filename}: {e}")
            raise

    def __getattr__(self, name: str):
        """
        Forward all other attributes/methods to the underlying LLM.
        If you need to wrap more methods (like .chat()), add them explicitly.
        """
        return getattr(self._inner, name)
