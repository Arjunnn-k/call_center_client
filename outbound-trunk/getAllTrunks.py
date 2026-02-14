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

from livekit import api
from livekit.protocol.sip import ListSIPOutboundTrunkRequest
from dotenv import load_dotenv
async def main():
  load_dotenv(dotenv_path=".env.local")
  livekit_api = api.LiveKitAPI(
  )

  rules = await livekit_api.sip.list_sip_outbound_trunk(
    ListSIPOutboundTrunkRequest()
  )
  print(f"{rules}")

  await livekit_api.aclose()

asyncio.run(main())