# API Endpoint for Uploading Conversation JSON

## Overview
This document describes the API endpoint to upload conversation data from JSON files (like conversation_1.json) to the 91w_aicallcenter server.

## Endpoint Specification

### Upload Conversation Template
```
POST /api/conversation-templates/upload
```

#### Request Body
The entire conversation JSON file as shown in conversation_1.json format.

```json
{
  "conversationId": 1,
  "brandId": "68d13d162c65473076134bc3",
  "name": "Post Purchase Survey",
  "description": "Customer satisfaction survey for recent buyers",
  "data": {
    "identity": "You are a voice assistant...",
    "style": { ... },
    "response_guidelines": [ ... ],
    "contextual_awareness": { ... },
    "task_and_goals": { ... },
    "error_handling": [ ... ],
    "timeout_handling": { ... },
    "interruption_handlers": { ... },
    "agent_info": { ... },
    "dial_info": { ... },
    "vehicle_info": { ... }
  }
}
```

#### Response
```json
{
  "success": true,
  "message": "Conversation template uploaded successfully",
  "conversationId": 1,
  "data": {
    "agentInstructionsId": "...",
    "responseScriptsId": "...",
    "conversationFlowId": "...",
    "importantRulesId": "...",
    "conversationScenariosId": "..."
  }
}
```

### Data Mapping Strategy

The upload endpoint should parse the conversation JSON and split it into the appropriate collections:

#### 1. Agent Instructions
Extract from:
- `identity`
- `style`
- `response_guidelines`
- `contextual_awareness`
- `agent_info`

Map to:
```json
{
  "name": "Instructions for conversation {conversationId}",
  "conversationId": 1,
  "brandId": "...",
  "instructions": {
    "identity": "...",
    "style": { ... },
    "response_guidelines": [ ... ],
    "contextual_awareness": { ... },
    "agent_info": { ... }
  }
}
```

#### 2. Response Scripts
Extract from:
- `task_and_goals` → Convert each section to response_guidance format

For conversation_1.json with task_and_goals, create response_guidance entries:

```json
{
  "name": "Scripts for conversation {conversationId}",
  "conversationId": 1,
  "brandId": "...",
  "scripts": {
    "response_guidance": {
      "OPENING_AND_INTRO": {
        "example": "Hello, {{customer_name}} ji?",
        "style": "Initial greeting",
        "notes": "Say it once and wait for customer to respond"
      },
      "HOOK": {
        "example": "Namaste {{sir_madam}}, main Priya bol rahi hoon Honda se...",
        "style": "Wait for 'Thanks' or 'Ji'",
        "notes": "Create a small moment of connection"
      },
      ...
    }
  }
}
```

#### 3. Conversation Flow
Extract from:
- `task_and_goals` structure → Convert to intent_responses

Map sections to intents:
```json
{
  "name": "Flow for conversation {conversationId}",
  "conversationId": 1,
  "brandId": "...",
  "flowData": {
    "intent_responses": {
      "opening_and_intro": {
        "description": "Initial greeting to establish connection",
        "response_guidance_key": "OPENING_AND_INTRO",
        "follow_up_intents": ["hook"]
      },
      "hook": {
        "description": "Congratulations and introduction",
        "response_guidance_key": "HOOK",
        "follow_up_intents": ["pivot"]
      },
      ...
    },
    "conversation_flow_guidance": {
      "typical_flow": [
        "Greet briefly.",
        "Confirm name shortly.",
        ...
      ]
    }
  }
}
```

#### 4. Important Rules
Extract from:
- `error_handling`
- `timeout_handling`

```json
{
  "name": "Rules for conversation {conversationId}",
  "conversationId": 1,
  "brandId": "...",
  "rules": {
    "error_handling": [ ... ],
    "timeout_handling": { ... }
  }
}
```

#### 5. Conversation Scenarios
Extract from:
- `interruption_handlers`

```json
{
  "name": "Scenarios for conversation {conversationId}",
  "conversationId": 1,
  "brandId": "...",
  "scenarios": {
    "interruption_handlers": { ... }
  }
}
```

## Implementation Example

### Node.js/NestJS Controller

```typescript
@Post('conversation-templates/upload')
async uploadConversationTemplate(@Body() body: any) {
  const { conversationId, brandId, name, description, data } = body;

  try {
    // 1. Create Agent Instructions
    const agentInstructions = await this.agentInstructionsService.create({
      name: `Instructions for ${name}`,
      conversationId,
      brandId,
      instructions: {
        identity: data.identity,
        style: data.style,
        response_guidelines: data.response_guidelines,
        contextual_awareness: data.contextual_awareness,
        agent_info: data.agent_info,
      },
    });

    // 2. Create Response Scripts from task_and_goals
    const responseGuidance = this.convertTaskAndGoalsToResponseGuidance(
      data.task_and_goals
    );
    const responseScripts = await this.responseScriptsService.create({
      name: `Scripts for ${name}`,
      conversationId,
      brandId,
      scripts: {
        response_guidance: responseGuidance,
      },
    });

    // 3. Create Conversation Flow
    const intentResponses = this.convertTaskAndGoalsToIntentResponses(
      data.task_and_goals
    );
    const conversationFlow = await this.conversationFlowService.create({
      name: `Flow for ${name}`,
      conversationId,
      brandId,
      flowData: {
        intent_responses: intentResponses,
        conversation_flow_guidance: data.conversation_flow_guidance || {},
      },
    });

    // 4. Create Important Rules
    const importantRules = await this.importantRulesService.create({
      name: `Rules for ${name}`,
      conversationId,
      brandId,
      rules: {
        error_handling: data.error_handling,
        timeout_handling: data.timeout_handling,
      },
    });

    // 5. Create Conversation Scenarios
    let conversationScenarios = null;
    if (data.interruption_handlers) {
      conversationScenarios = await this.conversationScenariosService.create({
        name: `Scenarios for ${name}`,
        conversationId,
        brandId,
        scenarios: {
          interruption_handlers: data.interruption_handlers,
        },
      });
    }

    return {
      success: true,
      message: 'Conversation template uploaded successfully',
      conversationId,
      data: {
        agentInstructionsId: agentInstructions._id,
        responseScriptsId: responseScripts._id,
        conversationFlowId: conversationFlow._id,
        importantRulesId: importantRules._id,
        conversationScenariosId: conversationScenarios?._id,
      },
    };
  } catch (error) {
    throw new HttpException(
      `Failed to upload conversation template: ${error.message}`,
      HttpStatus.INTERNAL_SERVER_ERROR
    );
  }
}

private convertTaskAndGoalsToResponseGuidance(taskAndGoals: any): any {
  const responseGuidance = {};

  for (const [key, section] of Object.entries(taskAndGoals)) {
    const guidanceKey = key.toUpperCase();

    if (section.script) {
      responseGuidance[guidanceKey] = {
        example: section.script,
        style: section.note || '',
        notes: section.description || '',
      };
    }

    // Handle questions within sections
    if (section.questions) {
      section.questions.forEach((q, idx) => {
        const questionKey = `${guidanceKey}_Q${idx + 1}`;
        responseGuidance[questionKey] = {
          example: q.text,
          style: q.type || 'open_response',
          notes: q.note || '',
        };
      });
    }
  }

  return responseGuidance;
}

private convertTaskAndGoalsToIntentResponses(taskAndGoals: any): any {
  const intentResponses = {};
  const sections = Object.keys(taskAndGoals);

  sections.forEach((key, idx) => {
    const intentName = key;
    const section = taskAndGoals[key];
    const nextSection = sections[idx + 1];

    intentResponses[intentName] = {
      description: section.description || section.note || '',
      response_guidance_key: key.toUpperCase(),
      follow_up_intents: nextSection ? [nextSection] : [],
    };
  });

  return intentResponses;
}
```

## Usage Example

### Upload conversation_1.json

```bash
curl -X POST http://localhost:6011/api/conversation-templates/upload \
  -H "Content-Type: application/json" \
  -d @conversation_1.json
```

Or using fetch:

```javascript
const conversationData = require('./conversation_1.json');

const response = await fetch('http://localhost:6011/api/conversation-templates/upload', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    conversationId: 1,
    brandId: '68d13d162c65473076134bc3',
    name: 'Post Purchase Survey',
    description: 'Customer satisfaction survey for recent buyers',
    data: conversationData,
  }),
});

const result = await response.json();
console.log(result);
```

## Testing Script

Create a test script `upload_conversation.js`:

```javascript
const fs = require('fs');
const fetch = require('node-fetch');

async function uploadConversation(filePath, conversationId, brandId) {
  try {
    const conversationData = JSON.parse(fs.readFileSync(filePath, 'utf-8'));

    const response = await fetch('http://localhost:6011/api/conversation-templates/upload', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({
        conversationId,
        brandId,
        name: `Conversation ${conversationId}`,
        description: `Uploaded from ${filePath}`,
        data: conversationData,
      }),
    });

    const result = await response.json();
    console.log('Upload successful:', result);
  } catch (error) {
    console.error('Upload failed:', error);
  }
}

// Upload conversation_1.json
uploadConversation(
  './conversation_1.json',
  1,
  '68d13d162c65473076134bc3'
);
```

Run:
```bash
node upload_conversation.js
```
