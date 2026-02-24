# llm_http_logger.py
import json
import time
import httpx
import openai as openai_sdk  # <- official OpenAI SDK, NOT livekit.plugins.openai
from collections import defaultdict
from typing import Any, Dict, List
import os
import tempfile

# In-memory log storage per tag (per call)
_in_memory_logs: Dict[str, List[dict]] = defaultdict(list)

# Base directory: the folder where agent.py / llm_http_logger.py live
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Prefer env, else default to ./llm_http_logs under the project root
env_dir = os.getenv("LLM_HTTP_LOG_DIR")  # might be None
if env_dir:
    base_dir = env_dir
else:
    base_dir = os.path.join(PROJECT_ROOT, "llm_http_logs")

# Make it absolute
LLM_HTTP_LOG_DIR = os.path.abspath(base_dir)

# Try to create it; on failure, fall back to /tmp
try:
    os.makedirs(LLM_HTTP_LOG_DIR, exist_ok=True)
except OSError as e:
    # print(f"[LLM-INIT] Failed to create log dir {LLM_HTTP_LOG_DIR}: {e}")  # DISABLED: Verbose logging
    fallback = os.path.join(tempfile.gettempdir(), "llm_http_logs")
    # print(f"[LLM-INIT] Falling back to temp dir: {fallback}")  # DISABLED: Verbose logging
    LLM_HTTP_LOG_DIR = fallback
    os.makedirs(LLM_HTTP_LOG_DIR, exist_ok=True)

# print(f"[LLM-INIT] HTTP logs will be written under: {LLM_HTTP_LOG_DIR}")  # DISABLED: Verbose logging


def _now_ms() -> int:
    return int(time.time() * 1000)


def _safe_truncate(s: str, limit: int = 4000) -> str:
    return s if len(s) <= limit else s[:limit] + "...(truncated)"


def _log_jsonl(record: dict):
    """Append one JSON object as a line into a date-based file."""
    fname = os.path.join(
        LLM_HTTP_LOG_DIR,
        time.strftime("%Y%m%d") + ".jsonl",  # e.g. 20251204.jsonl
    )
    try:
        def _default(o):
            # try model_dump if it's a pydantic-style object, else fallback to str
            try:
                if hasattr(o, "model_dump"):
                    return o.model_dump()
            except Exception:
                pass
            return str(o)

        # Debug: show where we are writing
        # print(f"[LLM-FILE-LOG] writing record to {fname}")  # DISABLED: Verbose logging
        with open(fname, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=_default) + "\n")
    except Exception as e:
        # Last-resort: don't break the call if logging fails
        pass  # print(f"[LLM-FILE-LOG-ERROR] {e}")  # DISABLED: Verbose logging


def append_log_record(tag: str, record: dict):
    """
    Append a log record to both:
      - the in-memory list for this tag (used to send to API later)
      - the JSONL file on disk (for debugging)
    """
    _in_memory_logs[tag].append(record)
    _log_jsonl(record)


def get_in_memory_logs_for_tag(tag: str) -> List[dict]:
    """Return a copy of all log records for a given tag."""
    return list(_in_memory_logs.get(tag, []))


def export_logs_to_file(
    tag: str,
    output_dir: str = "llm_logs"
) -> tuple:
    """
    Export all logs for a tag to a dedicated JSONL file.

    Args:
        tag: The tag to export logs for
        output_dir: Directory to save the file (default: "llm_logs")

    Returns:
        tuple: (filepath, log_count) or (None, 0) if no logs
    """
    logs = _in_memory_logs.get(tag, [])

    if not logs:
        return None, 0

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Generate filename: llm_logs/call-{tag}-{timestamp}.jsonl
    timestamp = int(time.time())
    safe_tag = tag.replace('/', '_').replace(':', '_')
    filename = os.path.join(output_dir, f"call-{safe_tag}-{timestamp}.jsonl")

    try:
        with open(filename, 'w', encoding='utf-8') as f:
            # Write metadata header (first line)
            metadata = {
                "export_type": "llm_logs",
                "tag": tag,
                "exported_at": timestamp,
                "log_count": len(logs),
                "version": "1.0"
            }
            f.write(json.dumps(metadata, ensure_ascii=False) + '\n')

            # Write each log as a line
            for log in logs:
                f.write(json.dumps(log, ensure_ascii=False, default=str) + '\n')

        # print(f"[LLM-EXPORT] Exported {len(logs)} logs to {filename}")  # DISABLED: Verbose logging
        return filename, len(logs)

    except Exception as e:
        # print(f"[LLM-EXPORT-ERROR] Failed to export logs: {e}")  # DISABLED: Verbose logging
        return None, 0


def compress_log_file(filepath: str) -> str:
    """
    Compress a JSONL file with gzip.

    Args:
        filepath: Path to the file to compress

    Returns:
        str: Path to compressed file (.gz) or original path if compression fails
    """
    import gzip
    from pathlib import Path

    try:
        compressed_path = f"{filepath}.gz"

        with open(filepath, 'rb') as f_in:
            with gzip.open(compressed_path, 'wb', compresslevel=6) as f_out:
                f_out.writelines(f_in)

        # Get compression stats
        original_size = Path(filepath).stat().st_size
        compressed_size = Path(compressed_path).stat().st_size
        ratio = (1 - compressed_size / original_size) * 100

        # DISABLED: Verbose logging
        # print(f"[LLM-COMPRESS] {os.path.basename(filepath)} -> {os.path.basename(compressed_path)}")
        # print(f"  Original: {original_size:,} bytes")
        # print(f"  Compressed: {compressed_size:,} bytes")
        # print(f"  Saved: {ratio:.1f}%")

        return compressed_path

    except Exception as e:
        # print(f"[LLM-COMPRESS-ERROR] {e}")  # DISABLED: Verbose logging
        pass
        return filepath  # Return original if compression fails


def clear_tag_logs(tag: str):
    """Clear in-memory logs for a specific tag after successful upload."""
    if tag in _in_memory_logs:
        count = len(_in_memory_logs[tag])
        del _in_memory_logs[tag]
        print(f"[LLM-CLEAR] Cleared {count} logs from memory for tag={tag}")


def make_logged_openai_client(tag: str) -> openai_sdk.AsyncClient:
    """
    Create an OpenAI AsyncClient whose chat.completions.create calls
    are logged (both request payload and streaming chunks).

    `tag` can be something like f"{room_name}:conv={conv_id}" for easier filtering.
    """

    # Optional: HTTP-level logging via httpx hooks (careful with streaming bodies)
    async def on_request(request: httpx.Request) -> None:
        try:
            body = request.content
            if isinstance(body, (bytes, bytearray)):
                body = body.decode("utf-8", errors="ignore")
        except Exception:
            body = "<unreadable body>"
        # print(
        #     f"[LLM-HTTP-REQ] tag={tag} {request.method} {request.url}\n"
        #     f"  body={_safe_truncate(str(body))}"
        # )

    async def on_response(response: httpx.Response) -> None:
        # Don't eagerly read the body here to avoid interfering with streaming
        print(
            f"[LLM-HTTP-RESP] tag={tag} status={response.status_code} {response.url}"
        )

    http_client = httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=30.0, write=10.0, pool=5.0),
        follow_redirects=True,
        limits=httpx.Limits(
            max_connections=50,
            max_keepalive_connections=50,
            keepalive_expiry=120,
        ),
        event_hooks={
            "request": [on_request],
            "response": [on_response],
        },
    )

    client = openai_sdk.AsyncClient(http_client=http_client)

    # --- Monkey-patch chat.completions.create to log "logical" payload & chunks ---
    orig_create = client.chat.completions.create

    async def logged_create(*args: Any, **kwargs: Any):
        # Each create() is one "call" — give it a simple request_id
        request_id = f"{_now_ms()}_{os.getpid()}"

        # Log the high-level payload that will be sent to OpenAI
        try:
            raw_payload = dict(kwargs)
            if args:
                raw_payload["__args__"] = args

            # Make a JSON-safe version once, use it everywhere
            payload_json = json.dumps(raw_payload, default=str, ensure_ascii=False)
            payload = json.loads(payload_json)  # back to dict, now fully serializable
        except Exception:
            raw_payload = {"__raw_kwargs__": str(kwargs), "__raw_args__": str(args)}
            payload_json = json.dumps(raw_payload, ensure_ascii=False)
            payload = raw_payload

        # Write CALL record (memory + file)
        call_record = {
            "type": "CALL",
            "tag": tag,
            "request_id": request_id,
            "ts": _now_ms(),
            "payload": payload,
        }
        append_log_record(tag, call_record)

        # Also optionally print a short line to terminal
        # print(
        #     f"[LLM-CALL] tag={tag} req={request_id} "
        #     f"payload={_safe_truncate(payload_json, 500)}"
        # )

        # Do the actual OpenAI streaming call
        stream = await orig_create(*args, **kwargs)

        # Wrap the AsyncStream so we can log each chunk to file + memory
        class LoggingStream:
            def __init__(self, inner):
                self._inner = inner

            async def __aenter__(self):
                return await self._inner.__aenter__()

            async def __aexit__(self, exc_type, exc, tb):
                return await self._inner.__aexit__(exc_type, exc, tb)

            def __aiter__(self):
                async def gen():
                    async for chunk in self._inner:
                        # Serialize chunk safely
                        try:
                            if hasattr(chunk, "model_dump"):
                                raw = chunk.model_dump()
                            else:
                                raw = {"repr": repr(chunk)}
                        except Exception:
                            raw = {"repr": repr(chunk)}

                        record = {
                            "type": "CHUNK",
                            "tag": tag,
                            "request_id": request_id,
                            "ts": _now_ms(),
                            "chunk": raw,
                        }
                        append_log_record(tag, record)

                        # print(
                        #     f"[LLM-CHUNK] tag={tag} req={request_id} "
                        #     f"{_safe_truncate(json.dumps(raw, default=str), 200)}"
                        # )

                        yield chunk

                return gen()

        return LoggingStream(stream)

    client.chat.completions.create = logged_create  # type: ignore[attr-defined]
    return client
