#!/usr/bin/env python3
"""
Dispatch an agent with metadata - agent will create the SIP call.
This is equivalent to: lk dispatch create --metadata '{...}'
"""

# --- SSL/Certifi Patch ---
import ssl
import certifi
import os
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", certifi.where())

_ssl_ctx = ssl.create_default_context(cafile=certifi.where())
if os.getenv("PATCH_AIOHTTP") == "1":
    import aiohttp
    _orig_init = aiohttp.TCPConnector.__init__
    def _patched_init(self, *args, **kwargs):
        if "ssl" not in kwargs or kwargs["ssl"] is None:
            kwargs["ssl"] = _ssl_ctx
        return _orig_init(self, *args, **kwargs)
    aiohttp.TCPConnector.__init__ = _patched_init
# --- End of SSL Patch ---

import asyncio
import json
import argparse
from livekit import api
from dotenv import load_dotenv


async def dispatch_agent_call(
    phone_number: str,
    name: str = "Customer",
    gender: str = "male",
    model: str = "Honda Shine",
    price: str = "₹85000",
    city_name: str = "Gurgaon",
    agent_name: str = ""
):
    """
    Dispatch an agent with metadata. The agent will create the SIP participant.

    This is equivalent to:
    lk dispatch create --agent-name outbound-caller --metadata '{...}'
    """
    load_dotenv(dotenv_path=".env.local")
    livekit_api = api.LiveKitAPI()

    # Build metadata - this goes to ctx.job.metadata
    metadata = {
        "phone_number": f"+91{phone_number}" if not phone_number.startswith("+") else phone_number,
        "dial_info": {
            "name": name,
            "gender": gender
        },
        "vehicle_info": {
            "model": model,
            "price": price
        },
        "city_name": city_name
    }

    room_name = f"call-{phone_number}"

    print(f"\n{'='*60}")
    print(f"Dispatching Agent Call")
    print(f"{'='*60}")
    print(f"Phone: {phone_number}")
    print(f"Customer: {name} ({gender})")
    print(f"Vehicle: {model} - {price}")
    print(f"City: {city_name}")
    print(f"Room: {room_name}")
    print(f"Agent: {agent_name}")
    print(f"{'='*60}\n")

    try:
        # Dispatch the agent - metadata goes to ctx.job.metadata
        dispatch = await livekit_api.agent_dispatch.create_dispatch(
            api.CreateAgentDispatchRequest(
                agent_name=agent_name,
                room=room_name,
                metadata=json.dumps(metadata)
            )
        )

        print(f"✓ Agent dispatched successfully!")
        print(f"\nDispatch Details:")
        print(f"  - Dispatch ID: {dispatch.id}")
        print(f"  - Agent: {dispatch.agent_name}")
        print(f"  - Room: {dispatch.room}")
        print(f"\nMetadata sent to agent (ctx.job.metadata):")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        print(f"\nNote: The agent will create the SIP participant when it starts.")

        return dispatch

    except Exception as e:
        print(f"✗ Error dispatching agent: {e}")
        raise
    finally:
        await livekit_api.aclose()


async def main():
    parser = argparse.ArgumentParser(
        description="Dispatch agent with metadata for AI caller"
    )
    parser.add_argument("--phone", required=True, help="Phone number to call")
    parser.add_argument("--name", default="Customer", help="Customer name")
    parser.add_argument("--gender", choices=["male", "female"], default="male", help="Customer gender")
    parser.add_argument("--model", default="Honda Shine", help="Vehicle model")
    parser.add_argument("--price", default="₹85000", help="Vehicle price")
    parser.add_argument("--city", default="Gurgaon", help="City name")
    parser.add_argument("--agent-name", default="outbound-caller", help="Agent name")

    args = parser.parse_args()

    await dispatch_agent_call(
        phone_number=args.phone,
        name=args.name,
        gender=args.gender,
        model=args.model,
        price=args.price,
        city_name=args.city,
        agent_name=args.agent_name
    )


if __name__ == "__main__":
    asyncio.run(main())
