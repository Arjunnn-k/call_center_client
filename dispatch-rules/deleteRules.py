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
from dotenv import load_dotenv

load_dotenv(dotenv_path=".env.local")

async def main():
    # Initialize the LiveKit API client
    livekit_api = api.LiveKitAPI()

    try:
        # 1. List all dispatch rules
        list_req = api.ListSIPDispatchRuleRequest()
        resp = await livekit_api.sip.list_sip_dispatch_rule(list_req)
        rule_ids = [rule.sip_dispatch_rule_id for rule in resp.items]

        if not rule_ids:
            print("No dispatch rules to delete.")
            return

        # 2. Delete all dispatch rules by ID
        deleted = []
        failed = []
        for rule_id in rule_ids:
            del_req = api.DeleteSIPDispatchRuleRequest(sip_dispatch_rule_id=rule_id)
            try:
                await livekit_api.sip.delete_sip_dispatch_rule(del_req)
                deleted.append(rule_id)
                print(f"Deleted rule {rule_id}")
            except Exception as e:
                failed.append((rule_id, str(e)))
                print(f"Failed to delete rule {rule_id}: {e}")

        print(f"Deleted rules: {deleted}")
        if failed:
            print(f"Failed to delete rules (with errors): {failed}")
    finally:
        await livekit_api.aclose()

if __name__ == "__main__":
    asyncio.run(main())
