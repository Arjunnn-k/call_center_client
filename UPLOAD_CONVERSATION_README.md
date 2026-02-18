# Upload Conversation JSON to API

This guide explains how to upload conversation JSON files (like conversation_1.json) to your 91w_aicallcenter API server.

## Overview

The upload system allows you to take a conversation JSON file with the `task_and_goals` format and automatically split it into the appropriate API collections:

- **Agent Instructions** - Identity, style, guidelines, agent info
- **Response Scripts** - Converted from task_and_goals to response_guidance format
- **Conversation Flow** - Converted from task_and_goals to intent_responses format
- **Important Rules** - Error handling, timeout handling
- **Conversation Scenarios** - Interruption handlers

## API Endpoint

### Upload Conversation
```
POST http://localhost:6011/api/conversation-templates/upload
```

#### Request Body
```json
{
  "conversationId": 1,
  "brandId": "68d13d162c65473076134bc3",
  "name": "Post Purchase Survey",
  "description": "Customer satisfaction survey",
  "data": {
    // ... conversation_1.json contents ...
  }
}
```

#### Response
```json
{
  "success": true,
  "message": "Conversation uploaded successfully",
  "data": {
    "conversationId": 1,
    "agentInstructions": { ... },
    "responseScripts": { ... },
    "conversationFlow": { ... },
    "importantRules": { ... },
    "conversationScenarios": { ... }
  }
}
```

## Using the Python Upload Script

### 1. Install dependencies
```bash
pip install requests python-dotenv
```

### 2. Set up environment variables
Create `.env.local` file:
```bash
AICALL_CENTER_API_URL=http://localhost:6011/api
```

### 3. Upload conversation_1.json
```bash
python3 upload_conversation_to_api.py conversation_1.json 1
```

The script will:
1. Read conversation_1.json
2. Parse and convert the task_and_goals structure
3. Create entries in all 5 collections
4. Show the results

### Output Example
```
================================================================================
UPLOADING CONVERSATION FROM conversation_1.json
================================================================================
✅ Loaded conversation file: conversation_1.json
📋 Conversation keys: ['identity', 'style', 'response_guidelines', ...]

================================================================================
📤 UPLOADING AGENT INSTRUCTIONS...
================================================================================
✅ Agent instructions uploaded successfully

================================================================================
📤 UPLOADING RESPONSE SCRIPTS...
================================================================================
✅ Converted task_and_goals to 45 response guidance entries
✅ Response scripts uploaded successfully

... (continues for all collections)

================================================================================
✅ CONVERSATION 1 UPLOADED SUCCESSFULLY!
================================================================================
```

## Updating the Greeting

The greeting has been updated to say **"Namaste {customer_name} ji"** at the start of the call.

### Update Greeting Script
```bash
python3 update_greeting.py
```

This will:
1. Fetch current response scripts for conversation_id = 1
2. Update the GREETING_PERMISSION to:
   ```
   "Namaste {customer_name} ji, main Priya bol rahi hoon Honda se. Aap kaise hain?"
   ```
3. Save the updated greeting back to the API

## How It Works

### 1. Conversion: task_and_goals → response_guidance

**Before (conversation_1.json):**
```json
{
  "task_and_goals": {
    "0_opening_and_intro": {
      "script": "Hello, {{customer_name}} ji?",
      "wait_for_response": true,
      "description": "Initial greeting"
    },
    "1_hook": {
      "script": "Namaste {{sir_madam}}, main Priya...",
      "note": "Wait for 'Thanks' or 'Ji'"
    }
  }
}
```

**After (response_guidance in API):**
```json
{
  "response_guidance": {
    "0_OPENING_AND_INTRO": {
      "example": "Hello, {{customer_name}} ji?",
      "style": "",
      "notes": "Initial greeting"
    },
    "1_HOOK": {
      "example": "Namaste {{sir_madam}}, main Priya...",
      "style": "Wait for 'Thanks' or 'Ji'",
      "notes": ""
    }
  }
}
```

### 2. Conversion: task_and_goals → intent_responses

**Before (conversation_1.json):**
```json
{
  "task_and_goals": {
    "0_opening_and_intro": { ... },
    "1_hook": { ... },
    "2_pivot": { ... }
  }
}
```

**After (intent_responses in API):**
```json
{
  "intent_responses": {
    "0_opening_and_intro": {
      "description": "Initial greeting",
      "response_guidance_key": "0_OPENING_AND_INTRO",
      "follow_up_intents": ["1_hook"]
    },
    "1_hook": {
      "description": "...",
      "response_guidance_key": "1_HOOK",
      "follow_up_intents": ["2_pivot"]
    }
  }
}
```

## Testing the Upload

### Test with curl
```bash
curl -X POST http://localhost:6011/api/conversation-templates/upload \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer YOUR_JWT_TOKEN" \
  -d '{
    "conversationId": 1,
    "brandId": "68d13d162c65473076134bc3",
    "name": "Post Purchase Survey",
    "description": "Survey for recent buyers",
    "data": {
      "identity": "You are a voice assistant...",
      "style": {...},
      "task_and_goals": {...}
    }
  }'
```

### Test with Postman
1. Create a POST request to `/api/conversation-templates/upload`
2. Add Authorization header with JWT token
3. Add the request body (see above)
4. Send and check the response

## Verification

After uploading, verify the data is correct:

### 1. Check Agent Instructions
```bash
curl http://localhost:6011/api/agent-instructions/default?conversationId=1
```

### 2. Check Response Scripts
```bash
curl http://localhost:6011/api/response-scripts/default?conversationId=1
```

### 3. Check Conversation Flow
```bash
curl http://localhost:6011/api/conversation-flow/default?conversationId=1
```

### 4. Test with Agent
```bash
# In the client directory
python3 agent.py console
```

The agent should now:
1. Start with: **"Namaste {customer_name} ji, main Priya bol rahi hoon Honda se..."**
2. Follow the exact script from the uploaded conversation
3. Use the task_and_goals flow correctly

## Troubleshooting

### Upload fails with 401 Unauthorized
- The endpoint requires JWT authentication
- Make sure you're logged in or bypass the `@UseGuards(JwtAuthGuard)` decorator for testing

### Upload fails with 400 Bad Request
- Check the request body format
- Ensure `conversationId` is a number
- Ensure `data` field contains the conversation JSON

### Greeting not updated
- Make sure the response_scripts entry exists for conversationId = 1
- Check if the PATCH request is successful
- Verify with GET request that the change persisted

### Agent not following the script
- Check that `preemptive_generation=False` in agent.py:927
- Verify the prompt builder returns the full script (should be ~20k+ characters)
- Check agent logs for "Built flow-based prompt"

## Additional Scripts

### List all conversation templates
```bash
curl http://localhost:6011/api/conversation-templates
```

### Delete a conversation's data
```bash
# Delete agent instructions
curl -X DELETE http://localhost:6011/api/agent-instructions/{id}

# Delete response scripts
curl -X DELETE http://localhost:6011/api/response-scripts/{id}

# (Repeat for other collections)
```

## Next Steps

1. Upload conversation_1.json using the script
2. Update the greeting to say "Namaste {customer_name} ji"
3. Test the agent in console mode
4. Make a test call to verify the greeting

The agent should now properly greet with the customer's name at the start of the call!
