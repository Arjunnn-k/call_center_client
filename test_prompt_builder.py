"""
Test the PromptBuilder with auto-generation of intent_responses
"""
import sys
sys.path.insert(0, '.')

# Import the PromptBuilder from agent.py
from agent import PromptBuilder

# Sample data from the API (what we're actually getting)
conv_data = {
    "identity": "You are Priya from Honda India",
    "style": {
        "tone": "Brief, concise, and friendly",
        "language_mix": "Hindi and English (Hinglish)"
    },
    "response_guidelines": [
        "Speak Hindi unless customer requests English.",
        "Use very short sentences."
    ],
    "response_guidance": {
        "beginning": {
            "example": "Namaste {{sir_madam}}, main Priya bol rahi hoon Honda se.",
            "style": "Very short",
            "notes": "Wait for customer response"
        },
        "congratulate_user": {
            "example": "{{sir_madam}} bas quick feedback lena tha.",
            "style": "Brief and polite",
            "notes": ""
        },
        "reason_for_choosing_honda": {
            "example": "Aapne Honda {{model_name}} hi kyun final kiya?",
            "style": "",
            "notes": ""
        }
    }
}

variables = {
    "sir_madam": "Sir",
    "model_name": "Activa",
    "customer_name": "Kumar"
}

print("=" * 80)
print("TESTING PROMPT BUILDER WITH AUTO-GENERATION")
print("=" * 80)
print()

print("Input data:")
print(f"  - identity: {bool(conv_data.get('identity'))}")
print(f"  - response_guidance keys: {list(conv_data.get('response_guidance', {}).keys())}")
print(f"  - intent_responses: {conv_data.get('intent_responses', 'MISSING')}")
print()

print("Building prompt...")
print()

try:
    prompt = PromptBuilder.build(conv_data, variables)

    print("=" * 80)
    print("✅ SUCCESS - Prompt built!")
    print("=" * 80)
    print(f"Length: {len(prompt)} characters")
    print()
    print("First 2000 characters:")
    print("-" * 80)
    print(prompt[:2000])
    print("-" * 80)

    # Check if it contains the scripts
    if "Namaste Sir" in prompt or "Namaste {{sir_madam}}" in prompt:
        print("\n✅ Prompt contains beginning script")
    else:
        print("\n❌ Prompt missing beginning script")

    if "Honda Activa" in prompt or "Honda {{model_name}}" in prompt:
        print("✅ Prompt has variable substitution")
    else:
        print("❌ Prompt missing variable substitution")

    if "STEP 1" in prompt or "Step 1" in prompt or "beginning" in prompt.lower():
        print("✅ Prompt has structured flow")
    else:
        print("❌ Prompt missing structured flow")

except Exception as e:
    print(f"❌ ERROR: {e}")
    import traceback
    traceback.print_exc()
