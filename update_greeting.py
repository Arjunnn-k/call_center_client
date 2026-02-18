"""
Update the greeting in response scripts to say "Namaste {customer_name} ji"
"""
import requests
import json
import os
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env.local")

API_BASE_URL = os.getenv("AICALL_CENTER_API_URL", "http://localhost:6011/api")

def update_greeting():
    """Update the GREETING_PERMISSION to include customer name confirmation"""

    print("=" * 80)
    print("UPDATING GREETING IN API")
    print("=" * 80)

    # Fetch current response scripts for conversation_id = 1
    response = requests.get(
        f"{API_BASE_URL}/response-scripts/default?conversationId=1",
        headers={"Content-Type": "application/json"}
    )

    if response.status_code != 200:
        print(f"❌ Failed to fetch current response scripts: {response.status_code}")
        print(f"   Error: {response.text}")
        return

    data = response.json()
    print(f"✅ Fetched current response scripts")
    print(f"   ID: {data.get('_id')}")

    # Update the greeting
    if 'scripts' in data and 'response_guidance' in data['scripts']:
        # Update GREETING_PERMISSION to confirm customer name first
        data['scripts']['response_guidance']['GREETING_PERMISSION'] = {
            "example": "Namaste {customer_name} ji, main Priya bol rahi hoon Honda se. Aap kaise hain?",
            "style": "Very short. CRITICAL: Say customer name and wait for customer to respond before continuing.",
            "notes": "Always begin with Namaste and customer name to establish connection and confirm identity."
        }

        print("\n✅ Updated GREETING_PERMISSION:")
        print(f"   Example: {data['scripts']['response_guidance']['GREETING_PERMISSION']['example']}")

    # Update via PATCH request
    response_id = data.get('_id')
    update_payload = {
        "scripts": data['scripts']
    }

    update_response = requests.patch(
        f"{API_BASE_URL}/response-scripts/{response_id}",
        json=update_payload,
        headers={"Content-Type": "application/json"}
    )

    if update_response.status_code in [200, 201]:
        print(f"\n✅ Greeting updated successfully!")
        print(f"   Response: {update_response.json()}")
    else:
        print(f"\n❌ Failed to update greeting: {update_response.status_code}")
        print(f"   Error: {update_response.text}")

if __name__ == "__main__":
    update_greeting()
