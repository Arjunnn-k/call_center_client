"""
Function tools for the Nissan Service Agent.

This module provides @function_tool decorated functions that the LLM can call
to perform specific actions like checking calendar availability and looking up
information from the knowledge base.
"""

from livekit.agents import function_tool, RunContext
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
from typing import Literal, Optional
import logging
import re

logger = logging.getLogger("tools")

# Timezone for India
IST = ZoneInfo("Asia/Kolkata")


# ============================================================================
# KNOWLEDGE BASE LOOKUP TOOL
# ============================================================================

def load_knowledge_base() -> str:
    """Load knowledge base from markdown file."""
    from pathlib import Path
    kb_path = Path(__file__).parent / "knowledge_base.md"
    if kb_path.exists():
        return kb_path.read_text(encoding="utf-8")
    return ""

KNOWLEDGE_BASE_CONTENT = load_knowledge_base()

def search_kb_content(query: str, language: str = "hi") -> str:
    """
    Search knowledge base for relevant answer.

    Uses keyword matching to find relevant sections.
    For production, consider upgrading to vector search (LlamaIndex, Pinecone, etc.)

    Args:
        query: User's question
        language: "hi" for Hindi/Hinglish, "en" for English

    Returns:
        Relevant answer or empty string
    """
    query_lower = query.lower()

    # Enhanced keywords mapping
    keyword_mappings = {
        "location": ["location", "address", "kahaan", "kahan", "where", "centre", "center"],
        "cost": ["cost", "price", "charges", "kitna", "estimate", "expensive", "mehenga"],
        "timing": ["timing", "time", "hours", "kab", "khulta", "open", "closed", "sunday"],
        "duration": ["duration", "kitna time", "how long", "lagega", "kab milegi"],
        "trust": ["number", "phone", "scam", "fraud", "kahan se", "mila", "data"],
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

    # Extract answer based on language
    response_marker = "[Hinglish Response]:" if language == "hi" else "[English Response]:"

    lines = KNOWLEDGE_BASE_CONTENT.split('\n')
    for i, line in enumerate(lines):
        if response_marker in line:
            # Check if this section matches our query
            section_text = '\n'.join(lines[max(0, i-10):i]).lower()
            if any(kw in section_text for kw in keyword_mappings.get(best_match, [])):
                # Found the right section, extract the response
                if i + 1 < len(lines):
                    response = lines[i + 1].strip()
                    if response and not response.startswith('#'):
                        return response

    return ""

@function_tool
async def kb_lookup(
    context: RunContext,
    query: str,
    language: str = "hi"
) -> dict:
    """
    Look up information from the knowledge base.

    The knowledge base contains official answers about:
    - Service center locations and timings
    - Service pricing and packages
    - Trust and data privacy information
    - Common service procedures

    Uses keyword-based search. For production, consider upgrading to:
    - Vector search with embeddings (LlamaIndex, Pinecone, Weaviate)
    - Semantic search for better understanding

    Args:
        query: User's question
        language: "hi" for Hindi/Hinglish, "en" for English

    Returns:
        {
            "found": bool,
            "answer": str | None,  # Answer in requested language
            "query": str  # Original query for logging
        }
    """
    logger.info(f"KB lookup: '{query}' (language: {language})")

    # Search knowledge base
    answer = search_kb_content(query, language)

    if answer:
        logger.info(f"KB lookup successful for: '{query}'")
        return {
            "found": True,
            "answer": answer,
            "query": query
        }
    else:
        logger.info(f"KB lookup - no match found for: '{query}'")
        return {
            "found": False,
            "answer": None,
            "query": query
        }


# ============================================================================
# DATETIME PARSING HELPER - LLM-BASED
# ============================================================================

async def parse_datetime_with_llm(utterance: str, llm) -> dict:
    """
    Parse AND validate date/time from natural language using LLM in one shot.

    The LLM handles:
    1. Parsing all date/time formats (Hindi/Hinglish/English)
    2. Validating against business rules (Mon-Sat, 9:30-18:30, future dates)
    3. Providing specific error codes

    Args:
        utterance: User's natural language input
        llm: LLM instance for parsing and validation

    Returns:
        {
            "valid": bool,  # Whether appointment is valid
            "date": str | None,  # "DD/MM/YYYY"
            "time": str | None,  # "HH:MM" in 24-hour format
            "error_code": str | None,  # sunday, past_date, too_early, too_late, incomplete, none
            "parsed_dt": datetime | None  # Full datetime object in IST
        }
    """
    now = datetime.now(IST)

    # Build calendar context for next 2 weeks
    calendar_context = []
    for i in range(14):
        future_date = now + timedelta(days=i)
        day_name_en = future_date.strftime("%A")
        day_name_hi = {
            "Monday": "सोमवार", "Tuesday": "मंगलवार", "Wednesday": "बुधवार",
            "Thursday": "गुरुवार", "Friday": "शुक्रवार", "Saturday": "शनिवार",
            "Sunday": "रविवार"
        }[day_name_en]

        calendar_context.append({
            "date": future_date.strftime("%d/%m/%Y"),
            "day": day_name_en,
            "day_hindi": day_name_hi,
            "is_sunday": future_date.weekday() == 6
        })

    # Format calendar for LLM
    calendar_text = "\n".join([
        f"- {item['date']} ({item['day']}, {item['day_hindi']}){' [CLOSED - Sunday]' if item['is_sunday'] else ''}"
        for item in calendar_context
    ])

    prompt = f"""You are a smart appointment validator for a service center in India.

**CURRENT DATE AND TIME (Asia/Kolkata):**
- Current Date: {now.strftime("%d/%m/%Y")}
- Current Time: {now.strftime("%H:%M")}
- Current Day: {now.strftime("%A")}

**NEXT 14 DAYS CALENDAR:**
{calendar_text}

**BUSINESS RULES (ALL MUST BE SATISFIED):**
1. Open: Monday to Saturday ONLY
2. Closed: Sunday (no appointments allowed)
3. Working Hours: 9:30 AM to 6:30 PM (09:30 to 18:30)
4. Only FUTURE appointments (no past dates/times)

**USER'S REQUEST:** "{utterance}"

**YOUR TASK:**
1. Parse the date and time from user's input (support Hindi/Hinglish/English)
2. Check against ALL 4 business rules above
3. If ANY rule is violated, set Valid: NO and specify the Error

**PARSING HELP:**
- "Friday 10 AM" → next Friday at 10:00
- "25 January morning" → 25/01/2026 at 10:00 (morning = 10:00)
- "कल शाम 5 बजे" → tomorrow at 17:00 (शाम = 17:00)
- "Sunday 2pm" → next Sunday at 14:00 (INVALID - Sunday)
- "सुबह" = 10:00, "दोपहर" = 14:00, "शाम" = 17:00
- "X बजे" = X:00 in 24-hour format
- "Xpm" = X+12 (unless X=12)

**VALIDATION CHECKS (in order):**
1. Is date/time missing? → Valid: NO, Error: incomplete
2. Is the date a Sunday? (check calendar above) → Valid: NO, Error: sunday
3. Is date/time in the past? (compare with current date/time) → Valid: NO, Error: past_date
4. Is time before 09:30? → Valid: NO, Error: too_early
5. Is time after 18:30? → Valid: NO, Error: too_late
6. All checks passed? → Valid: YES, Error: none

**CRITICAL RULE:** If Error is anything OTHER than "none", then Valid MUST be NO!

**RESPONSE FORMAT (MUST FOLLOW EXACTLY):**
Valid: [YES or NO]
Date: [DD/MM/YYYY or INCOMPLETE]
Time: [HH:MM or INCOMPLETE]
Error: [sunday / past_date / too_early / too_late / incomplete / none]

**CORRECT EXAMPLES:**

Input: "Friday 10 AM"
Valid: YES
Date: 17/01/2026
Time: 10:00
Error: none

Input: "Sunday 2pm"
Valid: NO
Date: 19/01/2026
Time: 14:00
Error: sunday

Input: "tomorrow 8 AM"
Valid: NO
Date: 16/01/2026
Time: 08:00
Error: too_early

Input: "yesterday 3pm"
Valid: NO
Date: 14/01/2026
Time: 15:00
Error: past_date

Now validate: "{utterance}"
"""

    try:
        # Use LLM to parse and validate
        from livekit.agents import ChatContext

        chat_ctx = ChatContext()
        chat_ctx.add_message(role="system", content=prompt)

        # Call LLM - this returns an async iterable stream
        stream = llm.chat(chat_ctx=chat_ctx)

        # Collect the full response from the stream
        response_text = ""
        chunk_count = 0

        async for chunk in stream:
            chunk_count += 1

            # Debug: Log chunk structure on first chunk
            if chunk_count == 1:
                logger.debug(f"First chunk type: {type(chunk)}, attributes: {dir(chunk)}")

            # Try different ways to extract content based on LiveKit's ChatChunk structure
            content_added = False

            # Method 1: Direct content attribute
            if hasattr(chunk, 'content') and chunk.content:
                response_text += str(chunk.content)
                content_added = True

            # Method 2: choices[0].delta.content (OpenAI style)
            if not content_added and hasattr(chunk, 'choices'):
                try:
                    if len(chunk.choices) > 0:
                        delta = chunk.choices[0].delta
                        if hasattr(delta, 'content') and delta.content:
                            response_text += str(delta.content)
                            content_added = True
                except (IndexError, AttributeError):
                    pass

            # Method 3: delta.content directly
            if not content_added and hasattr(chunk, 'delta'):
                if hasattr(chunk.delta, 'content') and chunk.delta.content:
                    response_text += str(chunk.delta.content)
                    content_added = True

        response_text = response_text.strip()

        if not response_text:
            logger.error(f"No response text collected from LLM after {chunk_count} chunks")
            raise ValueError("LLM returned empty response")

        logger.info(f"LLM validation response ({chunk_count} chunks): {response_text[:100]}...")

        # Parse LLM response
        valid = False
        result_date = None
        result_time = None
        error_code = None

        for line in response_text.split('\n'):
            line = line.strip()
            if line.startswith("Valid:"):
                valid = "YES" in line.upper()
            elif line.startswith("Date:"):
                date_val = line.split(":", 1)[1].strip()
                if date_val not in ["INCOMPLETE", "MISSING", ""]:
                    result_date = date_val
            elif line.startswith("Time:"):
                time_val = line.split(":", 1)[1].strip()
                if time_val not in ["INCOMPLETE", "MISSING", ""]:
                    result_time = time_val
            elif line.startswith("Error:"):
                error_val = line.split(":", 1)[1].strip().lower()
                if error_val != "none":
                    error_code = error_val

        # Safety check: If there's an error code, valid must be False
        if error_code and error_code != "none":
            valid = False
            logger.info(f"Overriding valid=False due to error_code={error_code}")

        # Build datetime object if we have both
        parsed_dt = None
        if result_date and result_time:
            try:
                dt_str = f"{result_date} {result_time}"
                parsed_dt = datetime.strptime(dt_str, "%d/%m/%Y %H:%M").replace(tzinfo=IST)
            except ValueError as e:
                logger.warning(f"Could not parse combined datetime: {dt_str} - {e}")

        logger.info(f"Validated '{utterance}' → valid={valid}, date={result_date}, time={result_time}, error={error_code}")

        return {
            "valid": valid,
            "date": result_date,
            "time": result_time,
            "error_code": error_code,
            "parsed_dt": parsed_dt
        }

    except Exception as e:
        logger.error(f"LLM datetime parsing/validation failed: {e}")
        return {
            "valid": False,
            "date": None,
            "time": None,
            "error_code": "system_error",
            "parsed_dt": None
        }


# ============================================================================
# COMBINED APPOINTMENT VALIDATION TOOL
# ============================================================================

@function_tool
async def validate_and_parse_appointment(
    context: RunContext,
    user_input: str
) -> dict:
    """
    Parse and validate appointment date/time using LLM in one shot.

    The LLM:
    1. Parses natural language (Hindi/Hinglish/English including month names)
    2. Validates against business rules using current date/time and calendar context
    3. Returns specific error codes

    Args:
        user_input: User's natural language input (e.g., "Friday 10 AM", "25 January morning")

    Returns:
        {
            "valid": bool,
            "date": str | None,  # "DD/MM/YYYY" if valid
            "time": str | None,  # "HH:MM" if valid
            "error_code": str | None,
            "error_message_hi": str | None,
            "error_message_en": str | None
        }
    """
    logger.info(f"Validating appointment from user input: '{user_input}'")

    # Get LLM from session
    llm = context.session._llm

    # LLM does BOTH parsing and validation in one shot
    result = await parse_datetime_with_llm(user_input, llm)

    # Define error messages
    error_messages = {
        "sunday": {
            "hi": "हम रविवार को बंद रहते हैं। कृपया Monday से Saturday के बीच कोई दिन चुनें।",
            "en": "We are closed on Sundays. Please choose a day between Monday and Saturday."
        },
        "past_date": {
            "hi": "यह date/time पहले का है। कृपया future की date और time चुनें।",
            "en": "This date/time is in the past. Please choose a future date and time."
        },
        "too_early": {
            "hi": "यह time हमारे खुलने से पहले का है। हमारा timing सुबह 9:30 बजे से है।",
            "en": "This is before our opening time. We open at 9:30 AM."
        },
        "too_late": {
            "hi": "यह time हमारे बंद होने के बाद का है। हमारा timing शाम 6:30 बजे तक है।",
            "en": "This is after our closing time. We close at 6:30 PM."
        },
        "incomplete": {
            "hi": "कृपया date और time दोनों बताइए।",
            "en": "Please provide both date and time."
        },
        "system_error": {
            "hi": "एक technical error हुई है। कृपया दूसरी date/time try करें।",
            "en": "A technical error occurred. Please try another date/time."
        }
    }

    # Get error messages if there's an error
    error_msg_hi = None
    error_msg_en = None
    if result["error_code"] and result["error_code"] in error_messages:
        error_msg_hi = error_messages[result["error_code"]]["hi"]
        error_msg_en = error_messages[result["error_code"]]["en"]
    elif not result["valid"]:
        # Fallback error message when validation fails but no specific error code
        # This handles edge cases like LLM returning Valid: NO with Error: none
        error_msg_hi = "कृपया एक valid date और time बताइए। Monday से Saturday, सुबह 9:30 से शाम 6:30 तक।"
        error_msg_en = "Please provide a valid date and time. Monday to Saturday, 9:30 AM to 6:30 PM."
        logger.warning(f"Validation failed without specific error code. valid={result['valid']}, error_code={result['error_code']}")

    return {
        "valid": result["valid"],
        "date": result["date"],
        "time": result["time"],
        "error_code": result["error_code"],
        "error_message_hi": error_msg_hi,
        "error_message_en": error_msg_en
    }


# ============================================================================
# REGISTRATION NUMBER VALIDATION
# ============================================================================

def validate_registration_number(input_str: str) -> dict:
    """
    Validate registration number format.

    Requirements:
    - Must be exactly 4 digits
    - No letters mixed with numbers
    - Only numeric characters

    Args:
        input_str: User's input

    Returns:
        {
            "valid": bool,
            "digits": str | None,  # Extracted 4 digits if valid
            "error": str | None    # Error message if invalid
        }
    """
    # Remove spaces and common separators
    cleaned = input_str.replace(" ", "").replace("-", "").replace("_", "")

    # Check if it's exactly 4 digits
    if len(cleaned) == 4 and cleaned.isdigit():
        logger.info(f"Valid registration number: {cleaned}")
        return {
            "valid": True,
            "digits": cleaned,
            "error": None
        }

    # Check if it has letters mixed
    if any(c.isalpha() for c in cleaned):
        logger.warning(f"Invalid registration number (has letters): {input_str}")
        return {
            "valid": False,
            "digits": None,
            "error": "has_letters"
        }

    # Check if length is wrong
    if len(cleaned) != 4:
        logger.warning(f"Invalid registration number (wrong length): {input_str}")
        return {
            "valid": False,
            "digits": None,
            "error": "wrong_length"
        }

    # Other validation errors
    logger.warning(f"Invalid registration number: {input_str}")
    return {
        "valid": False,
        "digits": None,
        "error": "invalid_format"
    }


# NOTE: Business hours validation is now handled by the LLM in parse_datetime_with_llm()
# The LLM has full context about current date/time, calendar, and business rules
