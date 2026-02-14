#!/usr/bin/env python3
"""
Example script demonstrating how to use the new conversation system
"""

import json
import os
import asyncio
import sys

# Add the current directory to path to import from agent.py
sys.path.append('.')
from agent import ConversationManager

async def example_metadata_method():
    """Example using job metadata method"""
    print("=== Example 1: Job Metadata Method ===")
    
    # Simulate job metadata
    metadata = {
        "dial_info": {
            "name": "Rahul Sharma",
            "gender": "male",
            "phone_number": "+919876543210"
        },
        "conversation_data": {
            "agent_info": {
                "name": "Priyanka",
                "gender": "female"
            },
            "dial_info": {
                "name": "Rahul Sharma",
                "gender": "male",
                "phone_number": "+919876543210"
            },
            "vehicle_info": {
                "model": "Honda City",
                "price": "₹12,50,000",
                "color": "White",
                "year": "2024"
            },
            "conversation_flow": [
                {
                    "step": "greeting",
                    "message": "Hello, good afternoon {sir_madam}! Main {agent_name} bol {raha_rahi} hoon Honda Online Sales team se.",
                    "conditions": [],
                    "next_step": "purchase_confirmation"
                },
                {
                    "step": "purchase_confirmation",
                    "message": "{sir_madam}, yeh ek follow-up call hai aapke naye {vehicle_model} ke purchase ke baare mein.",
                    "conditions": [],
                    "next_step": "closing"
                }
            ]
        }
    }
    
    conversation_manager = ConversationManager()
    conversation_data = await conversation_manager.get_conversation_data(metadata)
    
    print(f"Conversation source: {conversation_manager.conversation_source}")
    print(f"Agent name: {conversation_data['agent_info']['name']}")
    print(f"Customer name: {conversation_data['dial_info']['name']}")
    print(f"Vehicle model: {conversation_data['vehicle_info']['model']}")
    print()

def example_file_method():
    """Example using file method"""
    print("=== Example 2: File Method ===")
    
    # Note: CONVERSATION_FILE should be set in .env.local
    # Load from .env.local if available
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=".env.local")
    
    conversation_manager = ConversationManager()
    conversation_data = conversation_manager.load_conversation_from_file()
    
    if conversation_data:
        print(f"Conversation source: file")
        print(f"Agent name: {conversation_data['agent_info']['name']}")
        print(f"Customer name: {conversation_data['dial_info']['name']}")
        print(f"Vehicle model: {conversation_data['vehicle_info']['model']}")
    else:
        print("No conversation data found in file")
    print()

def example_env_method():
    """Example using environment variable method"""
    print("=== Example 3: Environment Variable Method ===")
    
    # Note: CONVERSATION_DATA should be set in .env.local as a JSON string
    # Load from .env.local if available
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=".env.local")
    
    conversation_manager = ConversationManager()
    conversation_data = conversation_manager.load_conversation_from_env()
    
    if conversation_data:
        print(f"Conversation source: env")
        print(f"Agent name: {conversation_data['agent_info']['name']}")
        print(f"Customer name: {conversation_data['dial_info']['name']}")
        print(f"Vehicle model: {conversation_data['vehicle_info']['model']}")
    else:
        print("No conversation data found in environment (CONVERSATION_DATA not set in .env.local)")
    print()

def example_default_method():
    """Example using default method"""
    print("=== Example 4: Default Method ===")
    
    # Load from .env.local if available
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=".env.local")
    
    conversation_manager = ConversationManager()
    conversation_data = conversation_manager.get_default_conversation()
    
    print(f"Conversation source: default")
    print(f"Agent name: {conversation_data['agent_info']['name']}")
    print(f"Customer name: {conversation_data['dial_info']['name']}")
    print(f"Vehicle model: {conversation_data['vehicle_info']['model']}")
    print()

def example_variable_substitution():
    """Example showing variable substitution"""
    print("=== Example 5: Variable Substitution ===")
    
    conversation_data = {
        "agent_info": {
            "name": "Priyanka",
            "gender": "female"
        },
        "dial_info": {
            "name": "Rahul Sharma",
            "gender": "male"
        },
        "vehicle_info": {
            "model": "Honda City"
        },
        "conversation_flow": [
            {
                "step": "greeting",
                "message": "Hello, good afternoon {sir_madam}! Main {agent_name} bol {raha_rahi} hoon Honda Online Sales team se. Kya meri baat {mr_mrs} {customer_name} se ho rahi hai?",
                "conditions": [],
                "next_step": "purchase_confirmation"
            }
        ]
    }
    
    # Simulate the variable substitution that happens in the agent
    agent_info = conversation_data["agent_info"]
    dial_info = conversation_data["dial_info"]
    vehicle_info = conversation_data["vehicle_info"]
    
    # Prepare variables
    sir_madam = "Sir" if dial_info["gender"] == "male" else "Madam"
    mr_mrs = "Mr." if dial_info["gender"] == "male" else "Mrs."
    raha_rahi = "raha" if agent_info["gender"] == "male" else "rahi"
    
    variables = {
        "sir_madam": sir_madam,
        "mr_mrs": mr_mrs,
        "agent_name": agent_info["name"],
        "customer_name": dial_info["name"],
        "vehicle_model": vehicle_info["model"],
        "raha_rahi": raha_rahi
    }
    
    # Substitute variables in message
    message = conversation_data["conversation_flow"][0]["message"]
    for var_name, var_value in variables.items():
        message = message.replace(f"{{{var_name}}}", var_value)
    
    print("Original message:")
    print(conversation_data["conversation_flow"][0]["message"])
    print("\nAfter variable substitution:")
    print(message)
    print()

async def main():
    """Run all examples"""
    print("Conversation System Examples")
    print("=" * 50)
    
    await example_metadata_method()
    example_file_method()
    example_env_method()
    example_default_method()
    example_variable_substitution()
    
    print("All examples completed!")

if __name__ == "__main__":
    asyncio.run(main())
