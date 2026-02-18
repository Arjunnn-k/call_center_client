# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a LiveKit-based AI phone calling agent built with Python. The agent handles outbound calls with dynamic conversation flows, supporting mixed Hindi-English dialogues for automotive sales inquiries.

## Development Commands

### Environment Setup

```bash
source venv/bin/activate                # Activate virtual environment
pip install -r requirements.txt         # Install dependencies
```

### Running the Agent

```bash
python3 agent.py dev                    # Development mode (for frontend/telephony integration)
python3 agent.py console                # Console mode (terminal-based testing)
python3 agent.py start                  # Production mode
```

### Testing

```bash
python3 test_conversation.py            # Test conversation loading system
python3 test_new_conversation_style.py  # Test new conversation features
python3 example_usage.py                # Run example usage scenarios
```

### Making Test Calls

**Sales Inquiry Call (Default - conversation_id: 0):**

```bash
lk dispatch create \
  --new-room \
  --agent-name outbound-caller \
  --metadata '{
    "phone_number": "+1234567890",
    "sip_trunk_id": "ST_xxxxx",
    "dial_info": {"name": "Customer", "gender": "male"},
    "vehicle_info": {"model": "Honda Activa", "price": "₹78000"}
  }'
```

**Post-Purchase Survey Call (conversation_id: 1):**

```bash
lk dispatch create \
  --new-room \
  --agent-name outbound-caller \
  --metadata '{
    "conversation_id": 1,
    "phone_number": "+1234567890",
    "sip_trunk_id": "ST_xxxxx",
    "dial_info": {"name": "Customer", "gender": "male"},
    "vehicle_info": {"model": "Honda Activa"}
  }'
```

**Notes:**

- The `conversation_id` field determines which conversation flow to use (defaults to 0 if not provided)
- The `sip_trunk_id` in metadata is optional. If not provided, the agent will use the `SIP_OUTBOUND_TRUNK_ID` environment variable as a fallback.

## Architecture

### Core Components

**agent.py** - Main agent implementation with four key systems:

1. **ConversationManager** (lines 68-190)

   - Loads conversation data from multiple conversation files based on `conversation_id`
   - Supports metadata overrides for per-call customization
   - Handles intent-based conversation flows with variable substitution
   - Priority: conversation_id → File → File+Metadata → Metadata only
   - Default conversation_id is 0 (Honda sales pitch)

2. **CallTrackingAPI** (lines 173-295)

   - REST API integration for call status tracking
   - Logs conversation transcripts and intents
   - Maintains persistent HTTP session with timeout handling
   - Endpoints: `/call-tracking/status`, `/call-tracking/conversation`

3. **AudioTimingTracker** (lines 298+)

   - OpenTelemetry-based metrics for audio timing
   - Tracks silence, speech, and turn transitions
   - Performance monitoring for call quality

4. **OutboundCallerAgent** (lines 322+)
   - Main agent orchestration class
   - Dynamic instruction building from conversation scenarios
   - Function tools for dealership lookup and script playback
   - Error handling and recovery mechanisms

### Conversation System

The agent supports multiple conversation types, selected via `conversation_id` in metadata:

#### Available Conversation Types

| ID  | File                  | Use Case                    | Description                                                                                |
| --- | --------------------- | --------------------------- | ------------------------------------------------------------------------------------------ |
| 0   | `conversation_0.json` | **Sales Inquiry** (Default) | Outbound call for product inquiry, handles price questions, test drives, dealership lookup |
| 1   | `conversation_1.json` | **Post-Purchase Survey**    | Customer satisfaction survey for recent buyers (5-7 minute survey)                         |

#### Conversation Structure

Each conversation file is intent-based and contains:

- **instructions**: Main agent behavior guidance and context
- **intent_responses**: Mapping of customer intents to response guidance and follow-up intents
- **response_guidance**: Examples and style guidance for each response type
- **conversation_flow_guidance**: Overall flow rules and best practices
- **number_pronunciation_rules**: TTS-specific pronunciation rules

#### Variable Substitution

Variables automatically substituted in responses:

- `{sir_madam}`, `{mr_mrs}` - Gender-based honorifics
- `{customer_name}`, `{agent_name}` - Person names
- `{model_name}`, `{on_road_price}`, `{city_name}` - Product details
- `{raha_rahi}`, `{chahta_chahti}`, `{sakte_sakti}` - Gender-inflected verbs (Hindi)

#### Adding New Conversation Types

1. Create a new conversation file: `conversation_2.json`, `conversation_3.json`, etc.
2. Update `CONVERSATION_FILES` mapping in agent.py (lines 72-78)
3. Use it by passing `"conversation_id": 2` in dispatch metadata

### Function Tools

The agent exposes three function tools to the LLM:

1. **use_agent_script** - Play pre-defined script templates
2. **find_dealership_by_pincode** - Lookup dealership by pincode
3. **find_dealership_by_city** - Lookup dealership by city
4. **hangup_call** - End the call gracefully

### SSL Certificate Handling

The agent includes SSL patches at the top of `agent.py` (lines 1-26) to ensure HTTPS requests work correctly:

- Sets certifi CA bundle as default for all SSL connections
- Configures gRPC SSL roots for LiveKit connections
- Optional aiohttp monkey-patching via `PATCH_AIOHTTP=1` env var

## Configuration

### Required Environment Variables

```bash
# LiveKit Configuration
LIVEKIT_URL=wss://your-project.livekit.cloud
LIVEKIT_API_KEY=API...
LIVEKIT_API_SECRET=secret...

# OpenAI for LLM
OPENAI_API_KEY=sk-...

# SIP Trunk (for outbound calls) - OPTIONAL if providing via metadata
SIP_OUTBOUND_TRUNK_ID=ST_...

# Optional: Backend API
CALL_TRACKING_API_URL=http://localhost:3001/api
```

**Dynamic SIP Trunk Configuration:**
The agent supports dynamic SIP trunk selection via metadata. You can provide `sip_trunk_id` in the job metadata to use different trunks for different calls. If not provided in metadata, the agent falls back to the `SIP_OUTBOUND_TRUNK_ID` environment variable.

Example with dynamic trunk ID:

```json
{
  "phone_number": "+1234567890",
  "sip_trunk_id": "ST_CustomTrunk123",
  "dial_info": { "name": "Customer", "gender": "male" },
  "vehicle_info": { "model": "Honda Activa", "price": "₹78000" }
}
```

### LiveKit Configuration

- **livekit.toml** - Project subdomain and agent ID configuration
- Configured for `call-agent-0w038rtg.livekit.cloud`

### Conversation Data Sources

The agent selects conversation files based on `conversation_id` from metadata:

1. Extract `conversation_id` from metadata (defaults to 0)
2. Load corresponding conversation file (`conversation_0.json`, `conversation_1.json`, etc.)
3. Optionally merge metadata overrides with file data
4. Fallback to metadata-only if file fails

**Selection Priority:**

- `conversation_id` in metadata → specific conversation file
- No `conversation_id` → defaults to 0 (Honda sales pitch)
- CONVERSATION_FILE environment variable (overrides all)
- Metadata `conversation_data` field (complete override)

## Key Dependencies

- **livekit-agents** - Main framework with OpenAI, Deepgram, Cartesia plugins
- **livekit-plugins-turn-detector** - Multilingual turn detection
- **livekit-plugins-noise-cancellation** - Audio quality enhancement
- **google-genai** - Alternative LLM option
- **opentelemetry-api/sdk** - Metrics and tracing

## Important Files

- **conversation_0.json** - Sales inquiry conversation (default)
- **conversation_1.json** - Post-purchase survey conversation
- **agent.py** - Main agent implementation (includes CONVERSATION_FILES mapping at lines 72-78)
- **livekit.toml** - LiveKit project configuration
- **requirements.txt** - Python dependencies
- **CONVERSATION_SETUP.md** - Detailed conversation system documentation
- **sipParticipant.json**, **outbound-trunk.json** - SIP configuration examples
- **91wheels_dealers.json** - Dealership data for lookup tools

## Development Notes

- The agent runs asyncio event loop for real-time processing
- All logging uses Python's logging module with logger name "outbound-caller"
- Error handling includes try-except blocks for API timeouts and network issues
- The agent automatically closes API sessions on shutdown
- Supports both web frontend connections and SIP-based telephony

- Always check for syntax errors
