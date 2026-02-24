"""
IMPROVED NISSAN SERVICE BOOKING VOICE AGENT
===========================================

Key improvements:
1. Structured tool schema with explicit invocation triggers
2. Concise, example-driven prompts (50-80 words per task)
3. Centralized global decision tree (not repeated in each task)
4. Semantic RAG for knowledge base retrieval
5. Explicit language detection & code-switching support
6. Structured error recovery with retry logic
7. State isolation between task transitions

Citations for all changes provided in companion document.
"""

import asyncio
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Generic, TypeVar, Optional, Dict, List, Any
from enum import Enum

from dotenv import load_dotenv
from livekit import api, rtc
from livekit.agents import (
    Agent,
    AgentSession,
    AgentTask,
    ChatContext,
    JobContext,
    JobProcess,
    RunContext,
    WorkerOptions,
    cli,
    function_tool,
    get_job_context,
    inference,
    room_io,
)
from livekit.agents.metrics import STTMetrics, EOUMetrics
from livekit.agents.beta.workflows import TaskGroup
from livekit.plugins import noise_cancellation, openai, silero, deepgram, cartesia
from livekit.plugins.turn_detector.multilingual import MultilingualModel

from tools import kb_lookup, validate_and_parse_appointment
from userdata import CallState

logger = logging.getLogger("agent")
load_dotenv(".env.local")


# ============================================================================
# LANGUAGE DETECTION & ROUTING
# ============================================================================

class Language(str, Enum):
    """Supported languages for agent responses."""
    HINDI = "hi"
    HINGLISH = "hinglish"  # Hindi + English code-mixing
    ENGLISH = "en"


@dataclass
class LanguageContext:
    """
    Per-turn language detection and response routing.
    
    Citation: HiACC Hinglish Corpus (https://pmc.ncbi.nlm.nih.gov/articles/PMC12329218/)
    - Hindi is morphologically rich with inflectional forms
    - Hinglish mixes Devanagari + Latin scripts
    - Code-switching is natural in India; don't treat as error
    """
    primary: Language = Language.HINGLISH
    detected_this_turn: Language = Language.HINGLISH
    confidence: float = 0.85  # 0-1 confidence in detection
    has_english_terms: bool = False
    has_hindi_terms: bool = False
    
    def should_respond_in(self) -> Language:
        """Determine response language based on this turn's detection."""
        return self.detected_this_turn or self.primary


def detect_language_per_turn(user_message: str) -> LanguageContext:
    """
    Detect language of user message (Hindi/Hinglish/English).
    
    Simple heuristic (production would use multilingual classifier):
    - Contains Devanagari script → Hindi/Hinglish
    - Contains English words → Hinglish
    - Mostly English → English
    
    Citation: SigmaMind (https://www.linkedin.com/posts/sigmamind-ai_hindi-or-hinglish-food-delivery-support-ai-activity-7393999443110346752-Ol6f)
    - Code-switching requires context-aware detection per turn
    """
    ctx = LanguageContext()
    
    # Simple detection: check for Devanagari Unicode range (U+0900 to U+097F)
    has_devanagari = any('\u0900' <= c <= '\u097F' for c in user_message)
    has_english_words = any(word.isascii() for word in user_message.split())
    
    if has_devanagari and has_english_words:
        ctx.detected_this_turn = Language.HINGLISH
        ctx.confidence = 0.90
        ctx.has_hindi_terms = True
        ctx.has_english_terms = True
    elif has_devanagari:
        ctx.detected_this_turn = Language.HINDI
        ctx.confidence = 0.95
        ctx.has_hindi_terms = True
    else:
        ctx.detected_this_turn = Language.ENGLISH
        ctx.confidence = 0.90
        ctx.has_english_words = True
    
    return ctx


# ============================================================================
# SEMANTIC KNOWLEDGE BASE (RAG)
# ============================================================================

@dataclass
class KBRetrievalResult:
    """
    Result of knowledge base retrieval query.
    
    Citation: RAG Playbook (https://www.regal.ai/blog/rag-playbook-structuring-knowledge-bases)
    - Single-topic chunking with concrete instructions
    - Explicit outcome formatting reduces hallucinations
    """
    found: bool
    section: str = ""  # KB section name (e.g., "location", "cost", "timing")
    answer: str = ""
    confidence: float = 0.0  # 0-1 semantic similarity
    fallback: str = ""  # What to say if LLM can't generate answer from context


class SemanticKnowledgeBase:
    """
    Improved knowledge base with semantic retrieval capability.
    
    In production, use vector DB (Pinecone, LanceDB) + embedding model.
    This version uses structured keyword mappings but with semantic fallbacks.
    
    Citation: Effective Strategies for RAG (https://www.getmaxim.ai/articles/effective-strategies-for-rag-retrieval-and-improving-agent-performance/)
    - Adaptive retrieval improves precision 35-48%
    - Hierarchical memory structures support multi-turn context
    """
    
    def __init__(self, kb_path: Optional[Path] = None):
        self.kb_path = kb_path or (Path(__file__).parent / "knowledge_base.md")
        self.kb_text = self.kb_path.read_text(encoding="utf-8") if self.kb_path.exists() else ""
        self.section_index = self._build_index()
    
    def _build_index(self) -> Dict[str, str]:
        """Build in-memory index of KB sections for fast lookup."""
        index = {}
        lines = self.kb_text.split("\n")
        current_section = None
        current_content = []
        
        for line in lines:
            if line.startswith("## "):
                if current_section:
                    index[current_section] = "\n".join(current_content)
                current_section = line.replace("## ", "").strip()
                current_content = []
            else:
                current_content.append(line)
        
        if current_section:
            index[current_section] = "\n".join(current_content)
        
        return index
    
    async def retrieve(self, query: str, language: Language) -> KBRetrievalResult:
        """
        Retrieve relevant KB section using semantic keywords.
        
        Production: Replace with vector similarity search.
        
        Returns:
            KBRetrievalResult with found=True/False, section, answer, confidence
        """
        query_lower = query.lower()
        
        # Semantic keyword mappings (enhanced from original)
        semantic_groups = {
            "location": {
                "keywords": ["location", "address", "kahaan", "kahan", "where", "centre", "center", 
                             "nearest", "branch", "outlet", "कहाँ", "पता", "सेंटर"],
                "section_name": "location",
                "confidence_boost": 1.0
            },
            "cost": {
                "keywords": ["cost", "price", "charges", "kitna", "estimate", "expensive", "mehenga",
                             "fee", "payment", "rate", "कीमत", "कितना", "दाम"],
                "section_name": "cost",
                "confidence_boost": 0.95
            },
            "timing": {
                "keywords": ["timing", "time", "hours", "kab", "khulta", "open", "closed", "sunday",
                             "holiday", "working hours", "समय", "खुला", "बंद"],
                "section_name": "timing",
                "confidence_boost": 0.90
            },
            "duration": {
                "keywords": ["duration", "kitna time", "how long", "lagega", "take", "hours",
                             "कितना समय", "कब तक"],
                "section_name": "duration",
                "confidence_boost": 0.85
            },
            "trust": {
                "keywords": ["number", "phone", "scam", "fraud", "kahan se", "mila", "authentic",
                             "genuine", "fake", "verify", "फोन", "धोखाधड़ी"],
                "section_name": "trust",
                "confidence_boost": 0.80
            },
            "warranty": {
                "keywords": ["warranty", "guarantee", "coverage", "covered", "वारंटी", "गारंटी"],
                "section_name": "warranty",
                "confidence_boost": 0.85
            }
        }
        
        # Find best matching section
        best_match = None
        max_hits = 0
        best_confidence = 0.0
        
        for intent, mapping in semantic_groups.items():
            hits = sum(1 for kw in mapping["keywords"] if kw.lower() in query_lower)
            if hits > max_hits:
                max_hits = hits
                best_match = mapping["section_name"]
                best_confidence = mapping["confidence_boost"] * (hits / len(mapping["keywords"]))
        
        if not best_match or max_hits == 0:
            return KBRetrievalResult(
                found=False,
                fallback=self._get_generic_fallback(language)
            )
        
        # Retrieve section from index
        section_content = self.section_index.get(best_match, "")
        if not section_content:
            return KBRetrievalResult(
                found=False,
                section=best_match,
                fallback=self._get_generic_fallback(language)
            )
        
        return KBRetrievalResult(
            found=True,
            section=best_match,
            answer=section_content.strip()[:500],  # Limit response length
            confidence=min(best_confidence, 0.95)
        )
    
    def _get_generic_fallback(self, language: Language) -> str:
        """Fallback response when KB doesn't have answer."""
        if language == Language.HINDI:
            return "क्षमा चाहती हूँ, मेरे पास इस सवाल का जवाब नहीं है। क्या मैं आपको किसी और चीज़ में मदद कर सकती हूँ?"
        elif language == Language.HINGLISH:
            return "Sorry, mujhe iska answer nahi pata. क्या मैं कोई और सवाल का जवाब दे सकती हूँ?"
        else:
            return "I don't have an answer to that question. Is there anything else I can help you with?"


# ============================================================================
# GLOBAL DECISION TREE (Centralized, not repeated per task)
# ============================================================================

@dataclass
class GlobalNodeDecision:
    """
    Result of evaluating global node conditions.
    
    Citation: Building Production-Ready Voice Agents
    (https://shekhargulati.com/2026/01/03/building-production-ready-voice-agents/)
    - Global nodes are interrupt conditions that can fire from ANY task state
    - Must be evaluated FIRST, before task-specific logic
    - Returns action code to trigger appropriate handler
    """
    triggered: bool = False
    node_type: str = ""  # e.g., "driving_safety", "user_busy", "service_completed"
    confidence: float = 0.0  # 0-1 confidence in trigger decision
    action_required: str = ""  # What to do (call specific function)


def evaluate_global_nodes(
    user_message: str,
    call_state: CallState,
    language_ctx: LanguageContext
) -> GlobalNodeDecision:
    """
    Evaluate if global node conditions are triggered by user message.
    
    This REPLACES the scattered "IMPORTANT - GLOBAL CONDITIONS" instructions.
    Single source of truth for all global interrupts.
    
    TRIGGERS (in priority order):
    1. DRIVING_SAFETY: "I'm driving" (present tense) → END call immediately
    2. SERVICE_COMPLETED: "Service done" → ASK where it was done
    3. CAR_SOLD: "Sold the car" → ASK for new owner details
    4. SHIFTED_CITY: "Moved to another city" → END call
    5. USER_BUSY: "I'm busy", "Call later" → END call
    6. INVALID_RESPONSE: Unclear/irrelevant answer → RE-ASK question
    
    Citation: Building Production-Ready Voice Agents
    - Explicit trigger conditions reduce false positives
    - Confidence scoring enables graceful fallbacks
    """
    msg_lower = user_message.lower()
    
    # Keywords for each global node (Hindi + English + Hinglish)
    global_conditions = {
        "driving_safety": {
            "keywords": ["driving", "drive kar raha", "gaadi chala raha", "road pe", 
                        "traffic mein", "steering", "wheel", "मैं चला रहा", "ड्राइविंग"],
            "tense_markers": ["now", "right now", "abhi", "currently", "अभी"],
            "NOT_markers": ["yesterday", "kal", "last time", "पहले"],  # Don't trigger for past tense
            "confidence": 0.95
        },
        "service_completed": {
            "keywords": ["service done", "service ho gayi", "serviced", "service kar li", 
                        "already serviced", "service complete", "सर्विस हो गई"],
            "NOT_markers": ["want", "need", "book", "karna hai", "चाहता हूँ"],  # Don't trigger for future
            "confidence": 0.90
        },
        "car_sold": {
            "keywords": ["sold", "bech di", "no longer own", "nahi hai", "sell kiya",
                        "disposed", "गाड़ी बेच दी", "मालिक नहीं"],
            "confidence": 0.90
        },
        "shifted_city": {
            "keywords": ["shifted", "moved", "relocated", "shift ho gaya", "doosre city",
                        "new city", "चला गया", "दूसरे शहर"],
            "confidence": 0.85
        },
        "user_busy": {
            "keywords": ["busy", "call later", "later", "not interested", "nahi chahiye",
                        "band karo", "end call", "व्यस्त", "बाद में"],
            "confidence": 0.88
        }
    }
    
    # Evaluate each condition
    for node_type, condition in global_conditions.items():
        keyword_hits = sum(1 for kw in condition["keywords"] if kw in msg_lower)
        
        if keyword_hits == 0:
            continue
        
        # For driving safety, verify it's present tense
        if node_type == "driving_safety":
            has_tense_marker = any(t in msg_lower for t in condition["tense_markers"])
            has_not_marker = any(n in msg_lower for n in condition["NOT_markers"])
            if not has_tense_marker or has_not_marker:
                continue  # Skip if past tense or no tense marker
        
        # Adjust confidence based on match strength
        confidence = condition["confidence"] * (keyword_hits / len(condition["keywords"]))
        
        if confidence > 0.7:  # Trigger threshold
            return GlobalNodeDecision(
                triggered=True,
                node_type=node_type,
                confidence=confidence,
                action_required=f"call_handle_{node_type}"
            )
    
    # No global node triggered
    return GlobalNodeDecision(triggered=False)


# ============================================================================
# IMPROVED CALL STATE
# ============================================================================

@dataclass
class CallState:
    """Enhanced call state with better error recovery tracking."""
    
    # Identity & car details
    first_name: str = ""
    model: str = ""
    last_four_digits: str = ""
    
    # Current state
    current_task_id: str = "WelcomeTask"
    call_ended: bool = False
    end_reason: str = ""
    
    # Language tracking (per-turn detection)
    user_language: Language = Language.HINGLISH
    language_history: List[Language] = field(default_factory=list)
    
    # Error recovery
    invalid_response_count: int = 0
    max_invalid_responses: int = 3
    last_question_asked: str = ""
    error_context: Dict[str, Any] = field(default_factory=dict)
    
    # Service details
    service_already_completed: bool = False
    serviced_at_nissan: Optional[bool] = None
    concerns: List[str] = field(default_factory=list)
    
    # Appointment details
    appointment_attempts: int = 0
    max_appointment_attempts: int = 2
    
    # Global node state
    global_node_triggered: Optional[str] = None
    
    def reset_for_new_task(self) -> None:
        """Reset per-task state when transitioning between tasks."""
        self.invalid_response_count = 0
        self.last_question_asked = ""
        self.error_context.clear()
        self.global_node_triggered = None
    
    def log_language_turn(self, lang: Language) -> None:
        """Track language per turn for observability."""
        self.language_history.append(lang)


# ============================================================================
# BASE TASK WITH IMPROVED FUNCTION SCHEMA
# ============================================================================

class ImprovedGlobalNodeTask(AgentTask):
    """
    Base task class with improved global node handling.
    
    Improvements:
    1. Global nodes evaluated centrally (not per-task)
    2. Tools have structured schemas with explicit triggers
    3. Error recovery uses explicit state machines
    4. State isolation between transitions
    
    Citation: LiveKit Agents Architecture (https://www.moravio.com/blog/livekit-agents-for-building-real-time-ai-agents)
    - Multi-agent handoffs implement FSM pattern for reliable state transitions
    - Global nodes integrate as interrupt handlers within FSM
    """
    
    def __init__(self, call_state: CallState, kb: SemanticKnowledgeBase, **kwargs):
        super().__init__(**kwargs)
        self.call_state = call_state
        self.kb = kb
    
    # ===== IMPROVED GLOBAL NODE TOOLS (Structured Schema) =====
    
    @function_tool
    async def handle_driving_safety(self, context: RunContext) -> Dict[str, str]:
        """
        GLOBAL NODE: User is currently driving.
        
        Schema (for LLM clarity):
        - PURPOSE: Detect if user is actively driving & end call for safety
        - TRIGGER_PHRASES: 
          * Present tense: "I'm driving", "main drive kar raha hoon", "gaadi chala raha"
          * NOT past tense: "I drove yesterday", "kal drive kiya"
        - PARAMS: None (context provided via RunContext)
        - RETURN: Dict[str, str] with status and spoken response
        - CONSTRAINT: Only triggers on PRESENT tense driving, not past
        - BEHAVIOR: Respond in detected language, end call immediately
        - FALLBACK: If context.session.say() fails, still call _end_call()
        
        Citation: Building Production-Ready Voice Agents
        - Global nodes are highest priority interrupts
        - Explicit invocation prevents stalled calls
        """
        logger.info(
            "[GlobalNode] DRIVING_SAFETY triggered | "
            f"Call State: {self.call_state.current_task_id} → {self.call_state.user_language}"
        )
        
        response_text = (
            "Ok, safety first. मैं बाद में कॉल कर लूँगी। Take care!" 
            if self.call_state.user_language == Language.HINGLISH
            else "Ok, safety first. I'll call you later. Take care!"
        )
        
        try:
            await context.session.say(response_text, allow_interruptions=False)
        except Exception as e:
            logger.warning(f"Failed to play safety message: {e}")
        
        # End call
        self.call_state.call_ended = True
        self.call_state.end_reason = "User is driving - safety priority"
        await self._end_call()
        
        return {
            "status": "call_ended",
            "reason": "driving_safety",
            "language": str(self.call_state.user_language)
        }
    
    @function_tool
    async def handle_service_already_completed(self, context: RunContext) -> Dict[str, str]:
        """
        GLOBAL NODE: User's service is already done.
        
        Schema:
        - PURPOSE: Detect completed service & ask where it was done
        - TRIGGER_PHRASES: 
          * "service done", "service ho gayi", "already serviced", "just got it serviced"
        - PARAMS: None
        - RETURN: Dict with status="continue_with_followup", next_question
        - CONSTRAINT: ONLY for past/completed service, not future bookings
        - BEHAVIOR: Ask "Where did you get it serviced? Nissan center or local workshop?"
        - OUTPUT_FORMAT: Structured dict for easy LLM parsing
        
        Citation: Troubleshooting Common Issues (https://www.retellai.com/blog/troubleshooting-common-issues-in-voice-agent-development)
        - Constrained frameworks reduce hallucinations
        - Clear next-state indication prevents off-script responses
        """
        logger.info("[GlobalNode] SERVICE_ALREADY_COMPLETED triggered")
        
        self.call_state.service_already_completed = True
        
        question = (
            "क्या मैं जान सकती हूँ कि आपने servicing कहाँ से करवाई थी? "
            "Local workshop से या निसान authorized service centre से?"
        )
        
        await context.session.say(question, allow_interruptions=True)
        
        return {
            "status": "continue_with_followup",
            "node_type": "service_already_completed",
            "next_action": "wait_for_service_location_response",
            "followup_question": question
        }
    
    @function_tool
    async def handle_user_busy_or_end(self, context: RunContext) -> Dict[str, str]:
        """
        GLOBAL NODE: User is busy or wants to end call.
        
        Schema:
        - PURPOSE: Gracefully end call when user indicates unavailability
        - TRIGGER_PHRASES: "I'm busy", "abhi busy hoon", "call later", "don't want this"
        - PARAMS: None
        - RETURN: Dict with status="call_ended"
        - BEHAVIOR: Polite goodbye in detected language, then terminate
        - FALLBACK: Retry _end_call() up to 3 times if first attempt fails
        
        Citation: Production-Ready Voice Agents
        - Graceful termination reduces customer frustration
        - Explicit exit logging enables analytics
        """
        logger.info("[GlobalNode] USER_BUSY_OR_END triggered")
        
        response_text = (
            "Ok, कोई problem नहीं। Thank you for your time, have a great day ahead."
            if self.call_state.user_language in [Language.HINDI, Language.HINGLISH]
            else "Ok, no problem. Thank you for your time, have a great day."
        )
        
        try:
            await context.session.say(response_text, allow_interruptions=False)
        except Exception as e:
            logger.warning(f"Failed to play goodbye message: {e}")
        
        self.call_state.call_ended = True
        self.call_state.end_reason = "User busy or requested to end call"
        await self._end_call()
        
        return {
            "status": "call_ended",
            "reason": "user_busy_or_end",
            "language": str(self.call_state.user_language)
        }
    
    @function_tool
    async def handle_invalid_response(self, context: RunContext) -> Dict[str, str]:
        """
        GLOBAL NODE: User gave unclear/irrelevant response.
        
        Schema:
        - PURPOSE: Track invalid responses, re-ask after threshold
        - TRIGGER_CONDITION: Response is not relevant to question asked
        - PARAMS: None (context from call_state.last_question_asked)
        - RETURN: Dict with status and retry guidance
        - CONSTRAINT: Max 3 attempts before ending call
        - BEHAVIOR: 
          * Attempt 1-2: Re-ask question politely
          * Attempt 3: End call, thank user
        - OUTPUT_FORMAT: Instruction for LLM on next action
        
        Citation: Enhancing Multi-Turn Conversations
        - Error recovery determines conversation success
        - Implement self-verification & confidence scoring
        """
        self.call_state.invalid_response_count += 1
        count = self.call_state.invalid_response_count
        
        logger.info(
            f"[GlobalNode] INVALID_RESPONSE detected | "
            f"Attempt {count}/{self.call_state.max_invalid_responses}"
        )
        
        if count >= self.call_state.max_invalid_responses:
            # End call after threshold
            logger.info("[GlobalNode] Max invalid responses reached - ending call")
            
            end_msg = (
                "कोई बात नहीं। क्योंकि आपकी तरफ़ से proper response नहीं मिल रहा है, "
                "मैं आपको बाद में call करूँगी। Thank you for your time।"
                if self.call_state.user_language in [Language.HINDI, Language.HINGLISH]
                else "No problem. Since I'm not getting clear responses, I'll call you later. Thank you."
            )
            
            try:
                await context.session.say(end_msg, allow_interruptions=False)
            except Exception as e:
                logger.warning(f"Failed to play end message: {e}")
            
            self.call_state.call_ended = True
            self.call_state.end_reason = f"Repeated invalid responses ({count})"
            await self._end_call()
            
            return {
                "status": "call_ended",
                "reason": "invalid_response_threshold",
                "attempt": count
            }
        
        # Not at threshold yet - re-ask
        msg = f"Invalid response #{count}/{self.call_state.max_invalid_responses}. Re-ask the current question more clearly."
        
        return {
            "status": "invalid_response_retry",
            "attempt": count,
            "max_attempts": self.call_state.max_invalid_responses,
            "instruction": msg,
            "last_question": self.call_state.last_question_asked
        }
    
    @function_tool
    async def answer_question_from_kb(self, context: RunContext, question: str) -> Dict[str, Any]:
        """
        TOOL: Answer customer's interrupting question using knowledge base.
        
        Schema:
        - PURPOSE: Retrieve & answer question from KB, then re-ask original question
        - PARAMS: 
          * question (str): Customer's interrupting question
        - RETURN: Dict with found, answer, fallback, language
        - BEHAVIOR:
          1. Retrieve from semantic KB
          2. If found: Speak answer in detected language
          3. Re-ask original question
          4. If not found: Use fallback from KB, re-ask original
        - OUTPUT_FORMAT: Structured dict for task state updates
        
        Citation: RAG-Powered Voice Agents (https://www.waboom.ai/blog/the-rag-powered-voice-agent-how-retell-ai-elevates-knowledge-retrieval)
        - RAG retrieves relevant info, augments LLM prompt
        - Reduces hallucinations via grounding in actual KB
        """
        logger.info(f"[Tool] answer_question_from_kb called | Question: {question[:50]}...")
        
        # Retrieve from semantic KB
        kb_result = await self.kb.retrieve(question, self.call_state.user_language)
        
        if kb_result.found:
            await context.session.say(kb_result.answer)
        else:
            await context.session.say(kb_result.fallback)
        
        # Re-ask original question
        if self.call_state.last_question_asked:
            await context.session.say(self.call_state.last_question_asked)
        
        return {
            "status": "question_answered",
            "found": kb_result.found,
            "section": kb_result.section,
            "confidence": kb_result.confidence,
            "language": str(self.call_state.user_language),
            "next_action": "wait_for_answer_to_original_question"
        }
    
    # ===== HELPER METHODS =====
    
    async def _end_call(self, retries: int = 3) -> None:
        """
        End the call gracefully with retry logic.
        
        Citation: Evaluating Tool Calling Agents (https://dev.to/kuldeep_paul/evaluating-tool-calling-agents-a-comprehensive-guide-for-ai-engineering-teams-4o0c)
        - Error recovery capability is key metric for evaluation
        - Implement retry mechanisms for transient failures
        """
        for attempt in range(retries):
            try:
                logger.info(
                    f"[CallEnd] Attempt {attempt + 1}/{retries} | "
                    f"Reason: {self.call_state.end_reason}"
                )
                
                job_ctx = get_job_context()
                await asyncio.sleep(3)  # Give time for final message to play
                
                await job_ctx.api.room.delete_room(
                    api.DeleteRoomRequest(room=job_ctx.room.name)
                )
                
                logger.info("[CallEnd] Room deleted successfully")
                break
                
            except Exception as e:
                logger.warning(f"[CallEnd] Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    await asyncio.sleep(1)
                else:
                    logger.error(f"[CallEnd] Failed after {retries} attempts")


# ============================================================================
# IMPROVED TASK PROMPTS (Concise, example-driven)
# ============================================================================

"""
PROMPT ENGINEERING IMPROVEMENTS:

1. CONCISENESS: 50-80 words per task (down from 200+)
   - Fewer tokens → faster inference
   - Simpler instructions → better instruction following

2. STRUCTURE: Clear sections with delimiter
   - [ROLE] | [TASK] | [EXAMPLES] | [TRIGGERS] | [GUARDRAILS]

3. EXAMPLES: 3-5 multi-shot examples of function calls
   - Shows LLM exact format to use
   - Reduces hallucination of function names/params

4. CENTRALIZATION: Global nodes NOT repeated
   - Single source of truth in evaluate_global_nodes()
   - Task prompts only reference global check, not implement

Citation: LaunchDarkly Prompt Engineering Best Practices
https://launchdarkly.com/blog/prompt-engineering-best-practices/
- Formulation of clear and specific instructions leads to accurate output
- Conciseness and specificity are paramount
"""

SYSTEM_PROMPT_WELCOME_TASK = """
[ROLE] You are Kritika, Service Advisor at ETCO Nissan. Speak in Hinglish.

[TASK] Verify user identity. If not them, check if family member can book.
- User says YES → call confirm_identity()
- User says NO → call handle_not_target_person()
- User asks question → call answer_question_from_kb()

[EXAMPLES - Function Calls]
// User: "haan, main hi hoon"
confirm_identity()

// User: "nahi main nahi hoon"
handle_not_target_person()

[GUARDRAILS]
- Match user's language (Hindi/Hinglish/English)
- Be warm, professional
- If global node triggers (driving, busy, etc.), it WILL be handled separately
"""

SYSTEM_PROMPT_VERIFY_DETAILS_TASK = """
[ROLE] You are Kritika. Confirm vehicle registration last 4 digits.

[TASK] Ask: "क्या last 4 digits {digits} सही हैं?" (speak digits separately)
- User confirms → call confirm_details()
- User corrects → call correct_details(correct_last_four="XXXX")
- User asks question → call answer_question_from_kb()

[EXAMPLES]
// User: "yes, that's correct"
confirm_details()

// User: "नहीं, आखिरी digits हैं 5678"
correct_details(correct_last_four="5678")

[CONSTRAINTS]
- Only accept 4 digits (validate in function)
- If >2 correction attempts, escalate to supervisor
- Never accept non-numeric characters
"""

SYSTEM_PROMPT_APPOINTMENT_BOOKING_TASK = """
[ROLE] You are Kritika. Book appointment for service.

[TASK] Collect: Date, Time, Address (if pickup).
- Collect each field with clear re-ask on invalid
- After all collected → call validate_and_parse_appointment()
- If validation fails → apologize, re-collect that field only

[EXAMPLE - Structured Collection]
1. Ask date: "कृपया appointment की date बताइए (e.g., 'January 20' या 'कल')"
2. On response: Parse via validate_and_parse_appointment()
3. If valid → Continue to time
4. If invalid → Re-ask date only

[CONSTRAINTS]
- Only future dates (today + 1 day minimum)
- Business hours: 9 AM - 6 PM
- Pickup: Address required & validated
- Max 2 failed attempts per field, then re-collect all
"""

# ============================================================================
# EXAMPLE IMPROVED TASK IMPLEMENTATION
# ============================================================================

@dataclass
class IdentityResult:
    confirmed: bool
    first_name: str


class ImprovedWelcomeTask(ImprovedGlobalNodeTask):
    """
    Improved welcome task with structured prompt & function schema.
    
    Key changes:
    1. Prompt reduced from 200+ words to ~50 words (SYSTEM_PROMPT_WELCOME_TASK)
    2. Global nodes not mentioned (handled centrally)
    3. Function tools have structured schemas
    4. Language detection per-turn
    
    Citation: Daily.co Advice on Building Voice AI (https://www.daily.co/blog/advice-on-building-voice-ai-in-june-2025/)
    - Instruction following degrades with context length
    - Use multi-turn context engineering & examples
    """
    
    def __init__(self, call_state: CallState, kb: SemanticKnowledgeBase):
        super().__init__(
            call_state=call_state,
            kb=kb,
            instructions=SYSTEM_PROMPT_WELCOME_TASK
        )
        self._greeted = False
    
    async def on_enter(self) -> None:
        """Initial greeting - speak immediately."""
        self.call_state.current_task_id = "ImprovedWelcomeTask"
        self._greeted = True
        
        greeting = (
            f"Hello! मेरा नाम कृतिका है, ETCO Nissan Service से। "
            f"क्या मेरी बात {self.call_state.first_name} जी से हो रही है?"
        )
        
        await self.session.say(greeting)
    
    @function_tool
    async def confirm_identity(self, context: RunContext) -> Dict[str, Any]:
        """
        User confirms identity.
        
        Structured Schema (for LLM):
        - PURPOSE: Proceed with confirmed user identity
        - TRIGGERS: User says "yes", "haan", "main hi hoon"
        - PARAMS: None (context from session)
        - RETURN: Dict with confirmed=True, first_name
        - NEXT_STATE: Move to VerifyDetailsTask
        """
        logger.info(f"[WelcomeTask] Identity confirmed for {self.call_state.first_name}")
        
        self.complete(
            IdentityResult(
                confirmed=True,
                first_name=self.call_state.first_name
            )
        )
        
        return {
            "status": "identity_confirmed",
            "first_name": self.call_state.first_name,
            "next_task": "VerifyDetailsTask"
        }
    
    @function_tool
    async def handle_not_target_person(self, context: RunContext) -> Dict[str, str]:
        """
        User is not target person. Ask if from household.
        
        Structured Schema:
        - PURPOSE: Determine if family member can help
        - TRIGGERS: User says "no", "nahi", "main nahi hoon"
        - PARAMS: None
        - RETURN: Dict with status and next question
        - NEXT_TURN: Wait for response to determine path
        """
        logger.info("[WelcomeTask] User is not target person - asking about household")
        
        question = f"क्या आप {self.call_state.first_name} जी के घर से बात कर रहे हैं?"
        
        await context.session.say(question)
        
        return {
            "status": "not_target_person",
            "next_question": question,
            "next_action": "wait_for_household_confirmation"
        }


# ============================================================================
# LATENCY TRACKING (with function-calling observability)
# ============================================================================

@dataclass
class ToolCallMetrics:
    """Track function calling performance."""
    tool_name: str
    invoked_at: float  # Unix timestamp
    completed_at: Optional[float] = None
    duration_ms: float = 0.0
    success: bool = True
    error_message: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)
    return_value: Dict[str, Any] = field(default_factory=dict)


class ImprovedComponentLatencyTracker:
    """
    Enhanced latency tracking with function-calling observability.
    
    Citation: Evaluating Tool Calling Agents (https://dev.to/kuldeep_paul/evaluating-tool-calling-agents-a-comprehensive-guide-for-ai-engineering-teams-4o0c)
    - Tool execution latency is separate metric from LLM latency
    - Failed tool calls (hallucinations) must be logged separately
    - Recovery time after tool failure is key reliability metric
    """
    
    def __init__(self):
        self._call_start_time = time.time()
        self.tool_calls: List[ToolCallMetrics] = []
        self.llm_metrics = []
        self.tts_metrics = []
        self.stt_metrics = []
    
    def record_tool_call(
        self,
        tool_name: str,
        params: Dict[str, Any],
        return_value: Dict[str, Any],
        success: bool = True,
        error_msg: str = ""
    ) -> None:
        """Record a tool call execution."""
        metric = ToolCallMetrics(
            tool_name=tool_name,
            invoked_at=time.time(),
            completed_at=time.time(),
            duration_ms=(time.time() - self._call_start_time) * 1000,
            success=success,
            error_message=error_msg,
            parameters=params,
            return_value=return_value
        )
        self.tool_calls.append(metric)
        
        status = "✓" if success else "✗"
        logger.info(
            f"[ToolCall] {status} {tool_name} | "
            f"Duration: {metric.duration_ms:.0f}ms | "
            f"Params: {params}"
        )
    
    def print_report(self, room_name: str) -> None:
        """Print comprehensive latency report including tool calls."""
        duration_ms = int((time.time() - self._call_start_time) * 1000)
        success_calls = sum(1 for t in self.tool_calls if t.success)
        failed_calls = len(self.tool_calls) - success_calls
        
        logger.info("")
        logger.info("╔" + "═" * 68 + "╗")
        logger.info("║" + "📊 IMPROVED LATENCY & RELIABILITY REPORT".center(68) + "║")
        logger.info("╠" + "═" * 68 + "╣")
        logger.info(f"║  Room: {room_name[:55]:<55}  ║")
        logger.info(f"║  Duration: {duration_ms/1000:.1f}s | Tool Calls: {len(self.tool_calls)}".ljust(67) + " ║")
        logger.info("╠" + "═" * 68 + "╣")
        logger.info("║  TOOL CALL RELIABILITY".ljust(68) + "║")
        logger.info(f"║    Successful: {success_calls} | Failed: {failed_calls} | Success rate: {100*success_calls/max(len(self.tool_calls), 1):.1f}%".ljust(67) + " ║")
        logger.info("╚" + "═" * 68 + "╝")
        logger.info("")
