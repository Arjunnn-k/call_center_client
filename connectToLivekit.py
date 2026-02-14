import aiohttp
import asyncio
import ssl
import certifi

async def main():
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    connector = aiohttp.TCPConnector(ssl=ssl_context)
    async with aiohttp.ClientSession(connector=connector) as session:
        async with session.get('https://call-agent-0w038rtg.livekit.cloud') as response:
            print(await response.text())

asyncio.run(main())
