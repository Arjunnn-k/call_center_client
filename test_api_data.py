"""
Test script to fetch and display data from all conversation APIs
"""
import asyncio
import json
import os
import sys
from dotenv import load_dotenv

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# IMPORTANT: Load environment variables BEFORE importing api_client
# Otherwise api_client will initialize with default values
load_dotenv(dotenv_path=".env.local")

from utils.api_client import api_client

async def test_all_apis():
    """Test all API endpoints and display the data"""
    
    # Test parameters
    conversation_id = int(os.getenv("CONVERSATION_ID", "0"))  # Allow override via env
    brand_id = os.getenv("BRAND_ID")  # Optional, can be None
    
    print(f"\n💡 TIP: If you're getting empty responses, it means no data exists in the database.")
    print(f"   You may need to:")
    print(f"   1. Create the data via the dashboard at /conversation-config")
    print(f"   2. Or run the import script to import from JSON files")
    print(f"   3. Or check if the data exists for a different conversation_id")
    print()
    
    print("=" * 80)
    print("TESTING ALL CONVERSATION APIs")
    print("=" * 80)
    print(f"Conversation ID: {conversation_id}")
    print(f"Brand ID: {brand_id}")
    print(f"API Base URL: {api_client.base_url}")
    print(f"AICALL_CENTER_API_URL env: {os.getenv('AICALL_CENTER_API_URL', 'NOT SET')}")
    print(f"API_BASE_URL env: {os.getenv('API_BASE_URL', 'NOT SET')}")
    print("=" * 80)
    print()
    
    results = {}
    
    # 1. Agent Instructions
    print("\n" + "=" * 80)
    print("1. AGENT INSTRUCTIONS")
    print("=" * 80)
    try:
        instructions_data = await api_client.get_agent_instructions(
            brand_id=brand_id,
            conversation_id=conversation_id,
            use_default=True
        )
        results["agent_instructions"] = instructions_data
        print(f"Status: ✅ Success")
        print(f"Data Type: {type(instructions_data)}")
        if instructions_data:
            print(f"Keys: {list(instructions_data.keys()) if isinstance(instructions_data, dict) else 'N/A'}")
            print(f"\nFull Data (first 50 lines):")
            json_str = json.dumps(instructions_data, indent=2, default=str)
            lines = json_str.split('\n')
            for i, line in enumerate(lines[:50], 1):
                print(f"{i:3d}: {line}")
            if len(lines) > 50:
                print(f"... (truncated, {len(lines)} total lines)")
        else:
            print("Data: None")
    except Exception as e:
        print(f"Status: ❌ Error - {e}")
        results["agent_instructions"] = None
    
    # 2. Response Scripts
    print("\n" + "=" * 80)
    print("2. RESPONSE SCRIPTS")
    print("=" * 80)
    print(f"URL: {api_client.base_url}/response-scripts/default?conversationId={conversation_id}")
    try:
        scripts_data = await api_client.get_response_scripts(
            brand_id=brand_id,
            conversation_id=conversation_id,
            use_default=True
        )
        results["response_scripts"] = scripts_data
        print(f"Status: ✅ Success")
        print(f"Data Type: {type(scripts_data)}")
        if scripts_data:
            print(f"Keys: {list(scripts_data.keys()) if isinstance(scripts_data, dict) else 'N/A'}")
            print(f"\nFull Data (first 50 lines):")
            json_str = json.dumps(scripts_data, indent=2, default=str)
            lines = json_str.split('\n')
            for i, line in enumerate(lines[:50], 1):
                print(f"{i:3d}: {line}")
            if len(lines) > 50:
                print(f"... (truncated, {len(lines)} total lines)")
        else:
            print("Data: None")
    except Exception as e:
        print(f"Status: ❌ Error - {e}")
        results["response_scripts"] = None
    
    # 3. Conversation Flow
    print("\n" + "=" * 80)
    print("3. CONVERSATION FLOW")
    print("=" * 80)
    print(f"URL: {api_client.base_url}/conversation-flow/default")
    try:
        flow_data = await api_client.get_conversation_flow(
            conversation_id=conversation_id,
            brand_id=brand_id,
            use_default=True
        )
        results["conversation_flow"] = flow_data
        print(f"Status: ✅ Success")
        print(f"Data Type: {type(flow_data)}")
        if flow_data:
            print(f"Keys: {list(flow_data.keys()) if isinstance(flow_data, dict) else 'N/A'}")
            print(f"\nFull Data (first 50 lines):")
            json_str = json.dumps(flow_data, indent=2, default=str)
            lines = json_str.split('\n')
            for i, line in enumerate(lines[:50], 1):
                print(f"{i:3d}: {line}")
            if len(lines) > 50:
                print(f"... (truncated, {len(lines)} total lines)")
        else:
            print("Data: None")
    except Exception as e:
        print(f"Status: ❌ Error - {e}")
        results["conversation_flow"] = None
    
    # 4. Important Rules
    print("\n" + "=" * 80)
    print("4. IMPORTANT RULES")
    print("=" * 80)
    print(f"URL: {api_client.base_url}/important-rules/default")
    try:
        rules_data = await api_client.get_important_rules(
            conversation_id=conversation_id,
            brand_id=brand_id,
            use_default=True
        )
        results["important_rules"] = rules_data
        print(f"Status: ✅ Success")
        print(f"Data Type: {type(rules_data)}")
        if rules_data:
            print(f"Keys: {list(rules_data.keys()) if isinstance(rules_data, dict) else 'N/A'}")
            print(f"\nFull Data (first 50 lines):")
            json_str = json.dumps(rules_data, indent=2, default=str)
            lines = json_str.split('\n')
            for i, line in enumerate(lines[:50], 1):
                print(f"{i:3d}: {line}")
            if len(lines) > 50:
                print(f"... (truncated, {len(lines)} total lines)")
        else:
            print("Data: None")
    except Exception as e:
        print(f"Status: ❌ Error - {e}")
        results["important_rules"] = None
    
    # 5. Conversation Scenarios
    print("\n" + "=" * 80)
    print("5. CONVERSATION SCENARIOS")
    print("=" * 80)
    print(f"URL: {api_client.base_url}/conversation-scenarios/default?conversationId={conversation_id}")
    try:
        scenarios_data = await api_client.get_conversation_scenarios(
            brand_id=brand_id,
            conversation_id=conversation_id,
            use_default=True
        )
        results["conversation_scenarios"] = scenarios_data
        print(f"Status: ✅ Success")
        print(f"Data Type: {type(scenarios_data)}")
        if scenarios_data:
            print(f"Keys: {list(scenarios_data.keys()) if isinstance(scenarios_data, dict) else 'N/A'}")
            print(f"\nFull Data (first 50 lines):")
            json_str = json.dumps(scenarios_data, indent=2, default=str)
            lines = json_str.split('\n')
            for i, line in enumerate(lines[:50], 1):
                print(f"{i:3d}: {line}")
            if len(lines) > 50:
                print(f"... (truncated, {len(lines)} total lines)")
        else:
            print("Data: None")
    except Exception as e:
        print(f"Status: ❌ Error - {e}")
        results["conversation_scenarios"] = None
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    for key, value in results.items():
        status = "✅" if value is not None else "❌"
        data_type = type(value).__name__ if value is not None else "None"
        print(f"{status} {key}: {data_type}")
    
    # Save full results to file
    output_file = "api_test_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n📄 Full results saved to: {output_file}")
    
    await api_client.close()

if __name__ == "__main__":
    asyncio.run(test_all_apis())

