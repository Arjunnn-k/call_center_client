# Interruption Handling System

## Overview

This document describes the comprehensive interruption handling system added to the conversation_1.json (Post-Purchase Survey) flow. The system enables the AI agent to intelligently handle various types of customer interruptions during survey calls using the **Acknowledge-Repivot-Proceed** strategy.

## Architecture

### Components

1. **conversation_1.json** - Contains interruption handler definitions with triggers, responses, and escalation rules
2. **agent.py** - Implements interruption detection, response selection, and tracking logic
3. **CallTrackingAPI** - Logs interruptions and complaints for analytics and escalation

### Strategy: Acknowledge-Repivot-Proceed

For every interruption, the agent follows this three-step approach:

1. **ACKNOWLEDGE** - Briefly validate the customer's concern with empathy
2. **RE-PIVOT** - Gently bring conversation back to survey purpose (mention "five to seven minutes")
3. **PROCEED** - Continue with current or next survey question

**Example:**
```
Customer: "Number kahan se mila?"
Agent: "Sir, hum Honda two-wheelers se bol rahe hain. Aapne recently Activa purchase kiya hai, isliye hum aapse feedback lena chahte hain. Yeh sirf ek chhota sa survey hai, five to seven minutes ka. Kya main continue kar sakti hoon?"
```

## Interruption Categories

### 1. Skepticism & Verification (Priority: HIGH)
**Triggers:** Questions about authenticity, trust, source
- "number kahan se mila" → Explain Honda source, mention recent purchase
- "fraud call" → Reassure authenticity, confirm Honda official call
- "company ka naam" → State "Honda Motorcycle and Scooter India - HMSI"
- "recorded hai" → Explain recording for quality/training, assure privacy

**Key Responses:**
- Establish credibility by mentioning Honda brand and recent purchase
- Always offer to continue with survey after addressing concern
- Use confident, professional tone

### 2. Impatience & Time-Saving (Priority: MEDIUM)
**Triggers:** Customer is busy or wants to hurry
- "kitna time" → State "five to seven minutes"
- "busy hoon" → Acknowledge, offer callback or proceed
- "jaldi bolo" / "point pe aao" → Get straight to current question

**Key Responses:**
- Emphasize short duration ("five to seven minutes")
- Offer callback option if customer is truly busy
- Speed up delivery without rushing through questions

### 3. Deflection & Delay (Priority: MEDIUM)
**Triggers:** Customer wants to postpone or end call
- "baad mein call karna" → Offer specific callback times
- "drive kar raha" → Safety first, offer callback in 1-2 hours
- "meeting mein" → Respect, ask when convenient
- "call cut kar raha" → Make final attempt to retain

**Special Handling:**
- Always offer specific callback time options: "aaj shaam", "kal subah", "kal dopahar"
- Set `offer_callback: true` flag for follow-up scheduling
- Log preferred callback time for later use

### 4. Technical & Meta (Priority: LOW)
**Triggers:** Questions about AI/bot nature or technical issues
- "bot ho kya" → Acknowledge AI assistant, emphasize capability
- "human se baat" → Promise manager connection AFTER survey
- "samajh nahi aaya" → Repeat clearly with `[Repeat last question/statement]`
- "awaaz clear nahi" → Apologize, repeat louder

**Key Responses:**
- Be honest about AI nature if asked directly
- Emphasize capability to complete survey effectively
- Offer human escalation AFTER survey completion

### 5. Irrelevant & Random (Priority: LOW)
**Triggers:** Trolling, personal questions, off-topic
- "tumhara naam" → "Priya, Honda se. Survey pe aate hain?"
- "khaana khaya" / "kya haal" → Polite deflection, back to survey
- "bakwaas" → Show empathy, emphasize importance of feedback

**Key Responses:**
- Keep responses brief and friendly
- Don't engage deeply with off-topic questions
- Quickly redirect to survey with light humor if appropriate

### 6. Hijacking & Complaints (Priority: HIGHEST)
**Triggers:** Customer raises existing complaints or issues
- "product kharaab" → Log complaint, promise escalation AFTER survey
- "order nahi aaya" → Acknowledge seriously, commit to resolution
- "refund chahiye" → Explain survey scope, promise connection to refund team
- "service ghatiya" → Empathize, encourage honest survey feedback

**CRITICAL Handling:**
- ALWAYS acknowledge complaint empathetically
- Promise escalation/resolution AFTER survey completion
- Log complaint with `log_complaint: true` for tracking
- Set `escalation_required: true` for follow-up action
- Never dismiss or minimize the complaint
- Use phrases like "main bahut sorry hoon" and "survey ke baad turant"

**Example Response:**
```
Customer: "Bike mein problem hai!"
Agent: "Main bahut sorry hoon sir ki aapko problem aa rahi hai. Yeh toh serious matter hai. Survey ke baad main turant aapko customer care se connect kara dungi aur aapka issue priority pe resolve hoga. Pehle bas do teen minute mein survey complete kar lein, phir main immediately escalate kar dungi. Theek hai sir?"
```

## Implementation Details

### In conversation_1.json

```json
{
  "interruption_handlers": {
    "description": "Handlers for common customer interruptions during the survey",
    "strategy": "1. ACKNOWLEDGE 2. RE-PIVOT 3. PROCEED",
    "categories": {
      "1_skepticism_verification": { ... },
      "2_impatience_time_saving": { ... },
      "3_deflection_delay": { ... },
      "4_technical_meta": { ... },
      "5_irrelevant_random": { ... },
      "6_hijacking_complaints": { ... }
    },
    "general_interruption_rules": [ ... ],
    "response_selection_strategy": { ... }
  }
}
```

### In agent.py

**New Class Variables:**
```python
self.interruption_counts = {}  # Track count per category
self.last_interruption_category = None
self.last_interruption_response_type = None
self.escalation_flags = []  # Track escalation requirements
self.complaint_logs = []  # Track complaints for later escalation
```

**Key Methods:**
1. `_detect_interruption(user_input)` - Detects interruption category from trigger keywords
2. `_select_interruption_response(interruption_info)` - Selects appropriate response variant
3. `_handle_interruption(ctx, user_input)` - Executes full Acknowledge-Repivot-Proceed flow

### Detection Algorithm

Priority-based matching (highest to lowest):
1. Check Category 6 (Complaints) triggers first
2. Check Category 1 (Skepticism) triggers
3. Check Category 2 (Impatience) triggers
4. Check Category 3 (Deflection) triggers
5. Check Category 4 (Technical) triggers
6. Check Category 5 (Random) triggers last

**Example:**
```python
# Customer says: "Bike mein problem hai"
# System detects trigger "bike mein problem" in Category 6
# Returns: category_id="6_hijacking_complaints", trigger="bike mein problem"
```

### Response Variation

To avoid sounding robotic, the system alternates between two response variants:
- **text**: Primary response variant
- **alternative**: Alternate phrasing

The system tracks which variant was used last and alternates automatically.

### Interruption Tracking

The system tracks:
- **Count per category**: How many times customer interrupted with same type
- **Threshold**: After 3+ interruptions of same type, offer callback
- **Escalation flags**: Complaints requiring follow-up action
- **Complaint logs**: Detailed complaint entries for analytics

**Example:**
```
Interruption 1: Category 2 (Impatience) - Count: 1
Interruption 2: Category 2 (Impatience) - Count: 2
Interruption 3: Category 2 (Impatience) - Count: 3 ⚠️ THRESHOLD REACHED
→ Agent offers callback: "Sir, main samajh sakti hoon aap busy hain. Kya main aapko baad mein call karun?"
```

## Logging and Analytics

### Complaint Logging

When `log_complaint: true` is set:
```json
{
  "timestamp": 1704123456.789,
  "category": "6_hijacking_complaints",
  "user_input": "Bike mein problem hai",
  "response_type": "product_issue"
}
```

### API Integration

Interruptions are logged to backend API:
```python
await api_client.send_conversation(
    room_name=room_name,
    phone_number=phone_number,
    speaker="customer",
    message=user_input,
    intent="complaint",
    metadata=complaint_entry
)
```

### Escalation Flags

When `escalation_required: true` is set:
```json
{
  "category": "6_hijacking_complaints",
  "complaint": "Product kharaab hai",
  "timestamp": 1704123456.789
}
```

These flags ensure follow-up actions are taken after the survey.

## Usage Examples

### Example 1: Skepticism
```
Customer: "Yeh fraud call toh nahi hai?"
System: Detects Category 1 trigger "fraud call"
Agent: "Bilkul nahi sir, yeh fraud call nahi hai. Main officially Honda two-wheelers se bol rahi hoon. Aapne recently Activa purchase kiya hai, aur hum bas aapka feedback collect kar rahe hain. Kya aap comfortable hain continue karne ke liye?"
```

### Example 2: Impatience
```
Customer: "Kitna time lagega?"
System: Detects Category 2 trigger "kitna time"
Agent: "Bilkul sir, sirf five to seven minutes ka survey hai. Main quick questions poochh rahi hoon. Chalein? Pehla question hai..."
```

### Example 3: Deflection
```
Customer: "Main drive kar raha hoon"
System: Detects Category 3 trigger "drive kar raha"
Agent: "Oh sorry sir, aap drive kar rahe hain toh bilkul safe rahiye. Main aapko ek ghante baad call karti hoon. Theek hai?"
System: Sets offer_callback flag
```

### Example 4: Complaint (Critical)
```
Customer: "Mera bike toh kharaab hai! Service ghatiya hai!"
System: Detects Category 6 trigger "bike mein problem" (HIGHEST PRIORITY)
Agent: "Main bahut sorry hoon sir ki aapko problem aa rahi hai. Yeh toh serious matter hai. Survey ke baad main turant aapko customer care se connect kara dungi aur aapka issue priority pe resolve hoga. Pehle bas do teen minute mein survey complete kar lein, phir main immediately escalate kar dungi. Theek hai sir?"
System: Logs complaint + Sets escalation_required flag
API: Sends complaint to backend with intent="complaint"
```

## Best Practices

### For Adding New Triggers

1. **Identify the category** - Determine which of 6 categories fits best
2. **Add to triggers array** - Use lowercase, common phrases
3. **Map to response type** - Update `trigger_to_response_map` in agent.py
4. **Test thoroughly** - Ensure trigger detection works correctly

### For Creating Responses

1. **Follow the pattern** - Always use Acknowledge-Repivot-Proceed
2. **Mention duration** - Reference "five to seven minutes" in re-pivot
3. **Create alternatives** - Provide both `text` and `alternative` variants
4. **Use natural language** - Include fillers like "Theek hai", "Bilkul", "Samajh sakti hoon"
5. **Match tone** - Use empathetic, professional Hinglish

### For Handling Complaints

1. **Always acknowledge** - Show genuine empathy first
2. **Never minimize** - Take complaints seriously
3. **Promise action** - Commit to escalation AFTER survey
4. **Log properly** - Ensure `log_complaint: true` and `escalation_required: true` are set
5. **Track for follow-up** - Complaints should trigger actual follow-up actions

## Testing Recommendations

### Test Scenarios

1. **Single interruption** - Verify Acknowledge-Repivot-Proceed works
2. **Multiple same-type interruptions** - Verify callback offer after 3rd
3. **Mixed interruption types** - Verify priority ordering (Category 6 first)
4. **Complaint escalation** - Verify logging and escalation flags
5. **Response variation** - Verify alternation between text/alternative

### Testing Checklist

- [ ] Trigger detection works for all 6 categories
- [ ] Response selection chooses correct response type
- [ ] Variable substitution works (Model Name, sir_madam, etc.)
- [ ] Interruption counts tracked correctly
- [ ] Callback offered after 3+ same-type interruptions
- [ ] Complaints logged with correct metadata
- [ ] Escalation flags set for Category 6
- [ ] API sends interruption data correctly
- [ ] Agent returns to survey flow after handling interruption
- [ ] Natural language delivery (not robotic)

## Monitoring and Analytics

### Key Metrics to Track

1. **Interruption Rate** - % of calls with interruptions
2. **Category Distribution** - Which categories occur most
3. **Complaint Rate** - % of calls with Category 6 complaints
4. **Escalation Rate** - % of complaints requiring escalation
5. **Callback Requests** - % of customers requesting callback
6. **Survey Completion Rate** - Impact of interruption handling on completion

### Dashboard Queries

```sql
-- Interruption rate by category
SELECT
  metadata->>'interruption_category' as category,
  COUNT(*) as count,
  COUNT(*) * 100.0 / SUM(COUNT(*)) OVER() as percentage
FROM conversations
WHERE intent LIKE 'interruption_response_%'
GROUP BY category
ORDER BY count DESC;

-- Complaint escalation tracking
SELECT
  room_name,
  phone_number,
  message,
  timestamp
FROM conversations
WHERE intent = 'complaint'
ORDER BY timestamp DESC;
```

## Future Enhancements

### Planned Improvements

1. **ML-based detection** - Use NLP models instead of keyword matching
2. **Sentiment analysis** - Detect frustration level automatically
3. **Dynamic responses** - Generate responses based on conversation context
4. **Multilingual support** - Add pure Hindi and pure English variants
5. **A/B testing** - Test different response strategies
6. **Auto-callback scheduling** - Integrate with calendar/scheduling system

### Advanced Features

1. **Intent prediction** - Predict likely interruptions based on survey stage
2. **Personalization** - Customize responses based on customer profile
3. **Voice tone adaptation** - Adjust TTS tone based on customer emotion
4. **Real-time coaching** - Provide live suggestions for handling difficult customers

## Summary

This interruption handling system provides:

✅ **6 comprehensive categories** covering all common interruption types
✅ **Acknowledge-Repivot-Proceed strategy** for natural conversation flow
✅ **Priority-based detection** with complaints handled first
✅ **Response variation** to avoid robotic repetition
✅ **Interruption tracking** with callback offers after threshold
✅ **Complaint logging** for escalation and follow-up
✅ **API integration** for analytics and monitoring
✅ **Hinglish responses** matching Tier 1 Indian customer expectations

The system makes the AI agent significantly more robust and human-like when handling real-world customer interactions during survey calls.
