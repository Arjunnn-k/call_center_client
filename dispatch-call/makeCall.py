# --- SSL/Certifi Patch: Ensures the correct CA bundle is used for HTTPS requests ---
# This is a workaround for environments with outdated or misconfigured SSL certificates.
# It should be placed at the very top of the script, BEFORE any network libraries are imported.
import ssl
import certifi
import os
os.environ.setdefault("SSL_CERT_FILE", certifi.where())
os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
os.environ.setdefault("GRPC_DEFAULT_SSL_ROOTS_FILE_PATH", certifi.where())

# Create a default SSL context using the certifi CA bundle
_ssl_ctx = ssl.create_default_context(cafile=certifi.where())

# (Optional) Monkey-patch aiohttp if it's used and SSL issues persist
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

from livekit import api
from livekit.protocol.sip import CreateSIPParticipantRequest, SIPParticipantInfo
from dotenv import load_dotenv

async def main():
    load_dotenv(dotenv_path=".env.local")
    livekit_api = api.LiveKitAPI()
    metadata = {
        "phone_number": "918770860902",
        "dial_info": {
            "name": "Hitesh",
            "gender": "male"
        },
        "vehicle_info": {
            "model": "Honda Shine",
            "price": "₹85000"
        }
    }

    request = CreateSIPParticipantRequest(
        sip_trunk_id="ST_begarPjbrgnR", ST_begarPjbrgnR # ST_dhX7ztXAyskV
        sip_call_to="918770860902",
        room_name="call-9358214529",
        participant_identity="call-9358214529",
        participant_name="9358214529",
        participant_metadata=json.dumps(metadata),
        krisp_enabled=False,
        wait_until_answered=False
    )

    try:
        participant = await livekit_api.sip.create_sip_participant(request)
        print(f"Successfully created SIP participant: {participant}")
        print(f"Metadata sent: {json.dumps(metadata, indent=2)}")
    except Exception as e:
        print(f"Error creating SIP participant: {e}")
    finally:
        await livekit_api.aclose()

asyncio.run(main())