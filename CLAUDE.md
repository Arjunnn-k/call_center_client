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

**Note:** The `sip_trunk_id` in metadata is optional. If not provided, the agent will use the `SIP_OUTBOUND_TRUNK_ID` environment variable as a fallback.

## Architecture

### Core Components

**agent.py** - Main agent implementation with four key systems:

1. **ConversationManager** (lines 68-172)
   - Loads conversation data from local `conversation.json` file
   - Supports metadata overrides for per-call customization
   - Handles scenario-based conversation flows with variable substitution
   - Priority: File → File+Metadata → Metadata only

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

The agent uses a scenario-based conversation system defined in `conversation.json`:

- **conversation_scenarios**: Array of different call flow scenarios (price inquiry, test drive, etc.)
- **agent_response_scripts**: Reusable script templates with variable substitution
- **conversation_flow**: Sequence of agent/customer interactions per scenario

Variables automatically substituted in scripts:
- `{sir_madam}`, `{mr_mrs}` - Gender-based honorifics
- `{customer_name}`, `{agent_name}` - Person names
- `{model_name}`, `{on_road_price}`, `{city_name}` - Product details
- `{raha_rahi}`, `{chahta_chahti}`, `{sakte_sakti}` - Gender-inflected verbs (Hindi)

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
  "dial_info": {"name": "Customer", "gender": "male"},
  "vehicle_info": {"model": "Honda Activa", "price": "₹78000"}
}
```

### LiveKit Configuration
- **livekit.toml** - Project subdomain and agent ID configuration
- Configured for `call-agent-0w038rtg.livekit.cloud`

### Conversation Data Sources

Priority order (see CONVERSATION_SETUP.md for details):
1. Job metadata (`conversation_data` field)
2. Metadata overrides merged with file data
3. Local `conversation.json` file (default)

## Key Dependencies

- **livekit-agents** - Main framework with OpenAI, Deepgram, Cartesia plugins
- **livekit-plugins-turn-detector** - Multilingual turn detection
- **livekit-plugins-noise-cancellation** - Audio quality enhancement
- **google-genai** - Alternative LLM option
- **opentelemetry-api/sdk** - Metrics and tracing

## Important Files

- **conversation.json** - Conversation scenarios and scripts
- **agent.py** - Main agent implementation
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