"""
Upload conversation JSON files to the 91w_aicallcenter API server
This script parses conversation_1.json format and splits it into API collections
"""
import json
import requests
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env.local")

API_BASE_URL = os.getenv("AICALL_CENTER_API_URL", "http://localhost:6011/api")

def convert_task_and_goals_to_response_guidance(task_and_goals):
    """Convert task_and_goals structure to response_guidance format"""
    response_guidance = {}

    for key, section in task_and_goals.items():
        guidance_key = key.upper()

        # Handle script sections
        if "script" in section:
            response_guidance[guidance_key] = {
                "example": section["script"],
                "style": section.get("note", ""),
                "notes": section.get("description", "")
            }

        # Handle intro_script (for rapid fire sections)
        if "intro_script" in section:
            response_guidance[f"{guidance_key}_INTRO"] = {
                "example": section["intro_script"],
                "style": "Brief introduction to section",
                "notes": ""
            }

        # Handle questions within sections
        if "questions" in section:
            for idx, question in enumerate(section["questions"], 1):
                question_key = f"{guidance_key}_Q{idx}"
                response_guidance[question_key] = {
                    "example": question["text"],
                    "style": question.get("type", "open_response"),
                    "notes": question.get("note", "")
                }

                # Handle follow-up questions
                if "follow_up_if_yes" in question:
                    response_guidance[f"{question_key}_FOLLOWUP_YES"] = {
                        "example": question["follow_up_if_yes"],
                        "style": "Follow up if yes",
                        "notes": ""
                    }
                if "follow_up_if_no" in question:
                    response_guidance[f"{question_key}_FOLLOWUP_NO"] = {
                        "example": question["follow_up_if_no"],
                        "style": "Follow up if no",
                        "notes": ""
                    }

    return response_guidance

def convert_task_and_goals_to_intent_responses(task_and_goals):
    """Convert task_and_goals structure to intent_responses format"""
    intent_responses = {}
    sections = list(task_and_goals.keys())

    for idx, key in enumerate(sections):
        intent_name = key
        section = task_and_goals[key]
        next_section = sections[idx + 1] if idx + 1 < len(sections) else None

        intent_responses[intent_name] = {
            "description": section.get("description", section.get("note", "")),
            "response_guidance_key": key.upper(),
            "follow_up_intents": [next_section] if next_section else []
        }

    return intent_responses

def upload_conversation(conversation_file, conversation_id, brand_id="68d13d162c65473076134bc3"):
    """Upload a conversation JSON file to the API"""

    print(f"=" * 80)
    print(f"UPLOADING CONVERSATION FROM {conversation_file}")
    print(f"=" * 80)

    # Read conversation file
    with open(conversation_file, 'r', encoding='utf-8') as f:
        conv_data = json.load(f)

    print(f"✅ Loaded conversation file: {conversation_file}")
    print(f"📋 Conversation keys: {list(conv_data.keys())}")

    # 1. Upload Agent Instructions
    print("\n" + "=" * 80)
    print("📤 UPLOADING AGENT INSTRUCTIONS...")
    print("=" * 80)

    agent_instructions = {
        "name": f"Conversation {conversation_id} - Instructions",
        "description": f"Agent instructions for conversation {conversation_id}",
        "conversationId": conversation_id,
        "brand": {
            "id": brand_id,
            "name": "Default Brand"
        },
        "instructions": {
            "identity": conv_data.get("identity", ""),
            "style": conv_data.get("style", {}),
            "response_guidelines": conv_data.get("response_guidelines", []),
            "contextual_awareness": conv_data.get("contextual_awareness", {}),
            "agent_info": conv_data.get("agent_info", {}),
            "critical_rules": conv_data.get("critical_rules", "")
        },
        "isActive": True,
        "isDefault": conversation_id == 0
    }

    response = requests.post(
        f"{API_BASE_URL}/agent-instructions",
        json=agent_instructions,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print(f"✅ Agent instructions uploaded successfully")
        print(f"   Response: {response.json()}")
    else:
        print(f"❌ Failed to upload agent instructions: {response.status_code}")
        print(f"   Error: {response.text}")
        return

    # 2. Upload Response Scripts
    print("\n" + "=" * 80)
    print("📤 UPLOADING RESPONSE SCRIPTS...")
    print("=" * 80)

    # Convert task_and_goals to response_guidance if available
    response_guidance = {}
    if "task_and_goals" in conv_data:
        response_guidance = convert_task_and_goals_to_response_guidance(conv_data["task_and_goals"])
        print(f"✅ Converted task_and_goals to {len(response_guidance)} response guidance entries")

    response_scripts = {
        "name": f"Conversation {conversation_id} - Scripts",
        "description": f"Response scripts for conversation {conversation_id}",
        "conversationId": conversation_id,
        "brand": {
            "id": brand_id,
            "name": "Default Brand"
        },
        "scripts": {
            "response_guidance": response_guidance
        },
        "isActive": True,
        "isDefault": conversation_id == 0
    }

    response = requests.post(
        f"{API_BASE_URL}/response-scripts",
        json=response_scripts,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print(f"✅ Response scripts uploaded successfully")
        print(f"   Response: {response.json()}")
    else:
        print(f"❌ Failed to upload response scripts: {response.status_code}")
        print(f"   Error: {response.text}")
        return

    # 3. Upload Conversation Flow
    print("\n" + "=" * 80)
    print("📤 UPLOADING CONVERSATION FLOW...")
    print("=" * 80)

    # Convert task_and_goals to intent_responses if available
    intent_responses = {}
    if "task_and_goals" in conv_data:
        intent_responses = convert_task_and_goals_to_intent_responses(conv_data["task_and_goals"])
        print(f"✅ Converted task_and_goals to {len(intent_responses)} intent responses")

    conversation_flow = {
        "name": f"Conversation {conversation_id} - Flow",
        "description": f"Conversation flow for conversation {conversation_id}",
        "conversationId": conversation_id,
        "brand": "",
        "flowData": {
            "intent_responses": intent_responses,
            "task_and_goals": conv_data.get("task_and_goals", {}),
            "conversation_flow_guidance": conv_data.get("conversation_flow_guidance", {})
        },
        "isActive": True,
        "isDefault": conversation_id == 0
    }

    response = requests.post(
        f"{API_BASE_URL}/conversation-flow",
        json=conversation_flow,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print(f"✅ Conversation flow uploaded successfully")
        print(f"   Response: {response.json()}")
    else:
        print(f"❌ Failed to upload conversation flow: {response.status_code}")
        print(f"   Error: {response.text}")
        return

    # 4. Upload Important Rules
    print("\n" + "=" * 80)
    print("📤 UPLOADING IMPORTANT RULES...")
    print("=" * 80)

    important_rules = {
        "name": f"Conversation {conversation_id} - Important Rules",
        "description": f"Important rules for conversation {conversation_id}",
        "conversationId": conversation_id,
        "brand": "",
        "rules": {
            "error_handling": conv_data.get("error_handling", []),
            "timeout_handling": conv_data.get("timeout_handling", {})
        },
        "isActive": True,
        "isDefault": conversation_id == 0
    }

    response = requests.post(
        f"{API_BASE_URL}/important-rules",
        json=important_rules,
        headers={"Content-Type": "application/json"}
    )

    if response.status_code in [200, 201]:
        print(f"✅ Important rules uploaded successfully")
        print(f"   Response: {response.json()}")
    else:
        print(f"❌ Failed to upload important rules: {response.status_code}")
        print(f"   Error: {response.text}")
        return

    # 5. Upload Conversation Scenarios (if available)
    if "interruption_handlers" in conv_data:
        print("\n" + "=" * 80)
        print("📤 UPLOADING CONVERSATION SCENARIOS...")
        print("=" * 80)

        conversation_scenarios = {
            "name": f"Conversation {conversation_id} - Scenarios",
            "description": f"Conversation scenarios for conversation {conversation_id}",
            "conversationId": conversation_id,
            "brand": "",
            "scenarios": {
                "interruption_handlers": conv_data["interruption_handlers"]
            },
            "isActive": True,
            "isDefault": conversation_id == 0
        }

        response = requests.post(
            f"{API_BASE_URL}/conversation-scenarios",
            json=conversation_scenarios,
            headers={"Content-Type": "application/json"}
        )

        if response.status_code in [200, 201]:
            print(f"✅ Conversation scenarios uploaded successfully")
            print(f"   Response: {response.json()}")
        else:
            print(f"❌ Failed to upload conversation scenarios: {response.status_code}")
            print(f"   Error: {response.text}")

    print("\n" + "=" * 80)
    print(f"✅ CONVERSATION {conversation_id} UPLOADED SUCCESSFULLY!")
    print("=" * 80)

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python3 upload_conversation_to_api.py <conversation_file> [conversation_id] [brand_id]")
        print("Example: python3 upload_conversation_to_api.py conversation_1.json 1")
        sys.exit(1)

    conversation_file = sys.argv[1]
    conversation_id = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    brand_id = sys.argv[3] if len(sys.argv) > 3 else "68d13d162c65473076134bc3"

    upload_conversation(conversation_file, conversation_id, brand_id)
