# Transcript Storage API Documentation

## Overview

The agent automatically saves, uploads, and sends transcript data after each call. Transcripts are stored in three locations:

1. **Local files**: `transcript_{room_name}_{timestamp}.json`
2. **S3 bucket**: `s3://91w/aicaller/transcripts/transcript_{room_name}_{timestamp}.json`
3. **Backend API**: POST to `/api/call-tracking/transcript`

---

## S3 Storage

### Location
- **Bucket**: `91w`
- **Path**: `aicaller/transcripts/`
- **URL Format**: `https://91w.s3.ap-south-1.amazonaws.com/aicaller/transcripts/transcript_{room_name}_{timestamp}.json`

### Configuration
Set these environment variables:
```bash
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=ap-south-1
AWS_S3_BUCKET=91w  # optional, defaults to "91w"
```

### S3 IAM Permissions Required
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:PutObject",
        "s3:GetObject"
      ],
      "Resource": "arn:aws:s3:::91w/aicaller/transcripts/*"
    }
  ]
}
```

---

## Backend API Endpoint

### Endpoint
**POST** `/api/call-tracking/transcript`

### Headers
```
Content-Type: application/json
```

### Request Payload

```json
{
  "roomName": "room-abc123",
  "phoneNumber": "+919876543210",
  "timestamp": "1733042891000",
  "s3Url": "https://91w.s3.ap-south-1.amazonaws.com/aicaller/transcripts/transcript_room-abc123_1733042891.json",
  "transcriptData": {
    "room_name": "room-abc123",
    "total_duration": 127.45,
    "total_turns": 8,
    "transcript": [
      {
        "timestamp": 0.00,
        "delta": 0.00,
        "event": "user_speech_start",
        "turn": 0
      },
      {
        "timestamp": 2.35,
        "delta": 2.35,
        "event": "user_speech_end",
        "turn": 0
      },
      {
        "timestamp": 2.50,
        "delta": 0.15,
        "event": "user_transcript",
        "speaker": "user",
        "text": "Hello, kya aap mujhe gaadi ke baare mein bata sakte hain?",
        "turn": 0
      },
      {
        "timestamp": 2.51,
        "delta": 0.01,
        "event": "llm_response_started",
        "turn": 0
      },
      {
        "timestamp": 3.20,
        "delta": 0.69,
        "event": "llm_output",
        "speaker": "assistant",
        "text": "Namaste sir, bilkul! Main aapko Honda Activa ke baare mein bata sakti hoon.",
        "turn": 0
      },
      {
        "timestamp": 3.21,
        "delta": 0.01,
        "event": "agent_speech_start",
        "speaker": "agent",
        "text": "Namaste sir, bilkul! Main aapko Honda Activa ke baare mein bata sakti hoon.",
        "turn": 0
      },
      {
        "timestamp": 6.45,
        "delta": 3.24,
        "event": "agent_speech_end",
        "turn": 0
      }
    ]
  }
}
```

### Field Descriptions

| Field | Type | Description |
|-------|------|-------------|
| `roomName` | string | LiveKit room name |
| `phoneNumber` | string | Phone number of the call |
| `timestamp` | string | Unix timestamp in milliseconds |
| `s3Url` | string (optional) | S3 URL where transcript is stored |
| `transcriptData` | object | Full transcript data |
| `transcriptData.room_name` | string | Room name |
| `transcriptData.total_duration` | number | Call duration in seconds |
| `transcriptData.total_turns` | number | Number of conversation turns |
| `transcriptData.transcript` | array | Array of transcript events |

### Transcript Event Types

| Event | Description | Fields |
|-------|-------------|--------|
| `user_speech_start` | User starts speaking | `timestamp`, `delta`, `turn` |
| `user_speech_end` | User stops speaking | `timestamp`, `delta`, `turn` |
| `user_transcript` | STT output (what user said) | `timestamp`, `delta`, `turn`, `speaker`, `text` |
| `llm_response_started` | LLM starts generating | `timestamp`, `delta`, `turn` |
| `llm_output` | LLM response text | `timestamp`, `delta`, `turn`, `speaker`, `text` |
| `agent_speech_start` | Agent starts speaking (TTS input) | `timestamp`, `delta`, `turn`, `speaker`, `text` |
| `agent_speech_end` | Agent stops speaking | `timestamp`, `delta`, `turn` |
| `conversation_item_added` | Context added to LLM | `timestamp`, `delta`, `turn`, `data` |
| `user_state_changed` | User state transition | `timestamp`, `delta`, `turn`, `data` |

### Response

**Success (200/201)**
```json
{
  "success": true,
  "message": "Transcript saved successfully",
  "transcriptId": "transcript_123"
}
```

**Error (400/500)**
```json
{
  "success": false,
  "error": "Error message"
}
```

---

## Sample Backend Implementation (Node.js/Express)

```javascript
// POST /api/call-tracking/transcript
app.post('/api/call-tracking/transcript', async (req, res) => {
  try {
    const { roomName, phoneNumber, timestamp, s3Url, transcriptData } = req.body;

    // Validate required fields
    if (!roomName || !phoneNumber || !transcriptData) {
      return res.status(400).json({
        success: false,
        error: 'Missing required fields'
      });
    }

    // Save to database
    const transcript = await db.transcripts.create({
      roomName,
      phoneNumber,
      timestamp: parseInt(timestamp),
      s3Url,
      totalDuration: transcriptData.total_duration,
      totalTurns: transcriptData.total_turns,
      events: transcriptData.transcript,
      createdAt: new Date()
    });

    console.log(`✅ Transcript saved for room ${roomName}`);

    res.status(201).json({
      success: true,
      message: 'Transcript saved successfully',
      transcriptId: transcript.id
    });

  } catch (error) {
    console.error('Error saving transcript:', error);
    res.status(500).json({
      success: false,
      error: error.message
    });
  }
});
```

---

## MongoDB Schema Example

```javascript
const transcriptSchema = new mongoose.Schema({
  roomName: { type: String, required: true, index: true },
  phoneNumber: { type: String, required: true, index: true },
  timestamp: { type: Number, required: true },
  s3Url: { type: String },
  totalDuration: { type: Number },
  totalTurns: { type: Number },
  events: [{
    timestamp: Number,
    delta: Number,
    event: String,
    turn: Number,
    speaker: String,
    text: String,
    data: mongoose.Schema.Types.Mixed
  }],
  createdAt: { type: Date, default: Date.now }
});

// Indexes for efficient querying
transcriptSchema.index({ roomName: 1, createdAt: -1 });
transcriptSchema.index({ phoneNumber: 1, createdAt: -1 });
```

---

## Fetching Transcripts

### From S3
```bash
# Using AWS CLI
aws s3 cp s3://91w/aicaller/transcripts/transcript_room-abc123_1733042891.json ./

# Using wget
wget https://91w.s3.ap-south-1.amazonaws.com/aicaller/transcripts/transcript_room-abc123_1733042891.json
```

### From Backend API (You need to implement)
```javascript
// GET /api/call-tracking/transcript/:roomName
app.get('/api/call-tracking/transcript/:roomName', async (req, res) => {
  const { roomName } = req.params;

  const transcript = await db.transcripts.findOne({ roomName })
    .sort({ createdAt: -1 }); // Get latest

  if (!transcript) {
    return res.status(404).json({ error: 'Transcript not found' });
  }

  res.json(transcript);
});

// GET /api/call-tracking/transcripts?phoneNumber=+919876543210
app.get('/api/call-tracking/transcripts', async (req, res) => {
  const { phoneNumber, limit = 10 } = req.query;

  const transcripts = await db.transcripts.find({ phoneNumber })
    .sort({ createdAt: -1 })
    .limit(parseInt(limit));

  res.json(transcripts);
});
```

---

## Latency Analysis

Use the `delta` field in transcript events to analyze latency:

### Example Analysis
```javascript
function analyzeLatency(transcriptData) {
  const events = transcriptData.transcript;

  // STT Latency: user_speech_end → user_transcript
  const sttLatency = events
    .filter(e => e.event === 'user_transcript')
    .map(e => e.delta);

  // LLM Latency: llm_response_started → llm_output
  const llmLatency = events
    .filter(e => e.event === 'llm_output')
    .map(e => e.delta);

  // TTS Latency: llm_output → agent_speech_start
  const ttsLatency = events
    .filter(e => e.event === 'agent_speech_start')
    .map(e => e.delta);

  return {
    avgSTT: average(sttLatency),
    avgLLM: average(llmLatency),
    avgTTS: average(ttsLatency)
  };
}
```

---

## Environment Variables Summary

```bash
# AWS S3 Configuration
AWS_ACCESS_KEY_ID=your_access_key
AWS_SECRET_ACCESS_KEY=your_secret_key
AWS_DEFAULT_REGION=ap-south-1
AWS_S3_BUCKET=91w

# Backend API
API_BASE_URL=http://localhost:6011/api
```

---

## Testing

### Test S3 Upload
```bash
# Set AWS credentials
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key

# Make a test call
python3 agent.py dev
```

### Test API Integration
```bash
# Start your backend server
# Make a test call
# Check logs for "✅ Transcript sent to API"
```

### Verify Files
```bash
# Check local files
ls -la transcript_*.json

# Check S3
aws s3 ls s3://91w/aicaller/transcripts/
```
