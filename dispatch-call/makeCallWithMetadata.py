#!/usr/bin/env python3
"""
Script to make outbound SIP calls with custom metadata.
Usage:
    python makeCallWithMetadata.py --phone 9625341429 --name "Hitesh" --gender male --model "Honda Shine" --price "₹85000"
"""

# --- SSL/Certifi Patch: Ensures the correct CA bundle is used for HTTPS requests ---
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
from livekit.protocol.sip import CreateSIPParticipantRequest
from dotenv import load_dotenv

async def make_call_with_metadata(
    phone_number: str,
    name: str = "Customer",
    gender: str = "male",
    model: str = "Honda Shine",
    price: str = "₹85000",
    trunk_id: str = None,
    city_name: str = "Gurgaon"
):
    """
    Make an outbound SIP call with metadata.

    Args:
        phone_number: Phone number to call (without country code if trunk handles it)
        name: Customer name
        gender: Customer gender ("male" or "female")
        model: Vehicle model name
        price: Vehicle price
        trunk_id: SIP trunk ID (uses env var SIP_OUTBOUND_TRUNK_ID if not provided)
        city_name: City name for dealership context
    """
    load_dotenv(dotenv_path=".env.local")

    # Get trunk ID from parameter or environment
    if not trunk_id:
        trunk_id = os.getenv("SIP_OUTBOUND_TRUNK_ID")
        if not trunk_id:
            raise ValueError("SIP_OUTBOUND_TRUNK_ID not set in environment or provided as parameter")

    livekit_api = api.LiveKitAPI()

    # Build metadata structure
    metadata = {
        "phone_number": f"+91{phone_number}" if not phone_number.startswith("+") else phone_number,
        "sip_trunk_id": trunk_id,  # Dynamic SIP trunk ID per call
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

    # Create room name from phone number
    room_name = f"call-{phone_number}"

    print(f"\n{'='*60}")
    print(f"Making call to: {phone_number}")
    print(f"Customer: {name} ({gender})")
    print(f"Vehicle: {model} - {price}")
    print(f"City: {city_name}")
    print(f"Room: {room_name}")
    print(f"{'='*60}\n")

    request = CreateSIPParticipantRequest(
        sip_trunk_id=trunk_id,
        sip_call_to=phone_number,
        room_name=room_name,
        participant_identity=f"call-{phone_number}",
        participant_name=phone_number,
        participant_metadata=json.dumps(metadata),
        krisp_enabled=False,
        wait_until_answered=False
    )

    try:
        participant = await livekit_api.sip.create_sip_participant(request)
        print(f"✓ Successfully created SIP participant")
        print(f"\nParticipant Details:")
        print(f"  - Identity: {participant.participant_identity}")
        print(f"  - Room: {participant.room_name}")
        print(f"\nMetadata sent:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        return participant
    except Exception as e:
        print(f"✗ Error creating SIP participant: {e}")
        raise
    finally:
        await livekit_api.aclose()


async def main():
    parser = argparse.ArgumentParser(
        description="Make outbound SIP calls with metadata for AI caller agent"
    )
    parser.add_argument("--phone", required=True, help="Phone number to call (without country code)")
    parser.add_argument("--name", default="Customer", help="Customer name")
    parser.add_argument("--gender", choices=["male", "female"], default="male", help="Customer gender")
    parser.add_argument("--model", default="Honda Shine", help="Vehicle model")
    parser.add_argument("--price", default="₹85000", help="Vehicle price")
    parser.add_argument("--city", default="Gurgaon", help="City name")
    parser.add_argument("--trunk-id", help="SIP trunk ID (defaults to SIP_OUTBOUND_TRUNK_ID env var)")

    args = parser.parse_args()

    await make_call_with_metadata(
        phone_number=args.phone,
        name=args.name,
        gender=args.gender,
        model=args.model,
        price=args.price,
        trunk_id=args.trunk_id,
        city_name=args.city
    )


if __name__ == "__main__":
    asyncio.run(main())
