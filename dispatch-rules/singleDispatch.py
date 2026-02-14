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
from dotenv import load_dotenv
load_dotenv(dotenv_path=".env.local")
async def main():
    # Initialize LiveKit API
    livekit_api = api.LiveKitAPI()

    # Your metadata from the CLI
    metadata = {
        "phone_number": "+919358214529",
        "dial_info": {
            "name": "Hitesh",
            "gender": "male"
        },
        "vehicle_info": {
            "model": "Honda Shine",
            "price": "₹85000"
        }
    }

    # Create a dispatch rule directing to a new room
    rule = api.SIPDispatchRule(
        dispatch_rule_direct=api.SIPDispatchRuleDirect(
            room_name="open-room",
        )
    )
    metadata = json.dumps(metadata)

    request = api.CreateSIPDispatchRuleRequest(
        dispatch_rule=api.SIPDispatchRuleInfo(
            rule=rule,
            name="My dispatch rule",
            metadata=metadata  # <-- pass the metadata here
        )
    )

    try:
        dispatchRule = await livekit_api.sip.create_sip_dispatch_rule(request)
        print(f"Successfully created: {dispatchRule}")
    except api.twirp_client.TwirpError as e:
        print(f"{e.code} error: {e.message}")

    await livekit_api.aclose()

asyncio.run(main())