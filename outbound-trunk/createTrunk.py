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
from dotenv import load_dotenv
from livekit import api
from livekit.protocol.sip import CreateSIPOutboundTrunkRequest, SIPOutboundTrunkInfo, SIPTransport
from dotenv import load_dotenv
async def main():
  load_dotenv(dotenv_path=".env.local")
  lkapi = api.LiveKitAPI(
  )

  trunk = SIPOutboundTrunkInfo(
    name="Plivo_91Wheels_Outbound",
    address="21185822089420395.zt.plivo.com",
    numbers=["+912268093535"],
    auth_username="livekittrunk",
    auth_password="Vansun@1234",
    transport=SIPTransport.SIP_TRANSPORT_UDP,
  )

  request = CreateSIPOutboundTrunkRequest(
    trunk = trunk
  )

  trunk = await lkapi.sip.create_sip_outbound_trunk(request)

  print(f"Successfully created {trunk}")

  await lkapi.aclose()
  

asyncio.run(main())