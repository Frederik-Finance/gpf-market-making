import websocket, json, threading, time, logging, requests
import aiohttp, hmac, hashlib, time, asyncio
from urllib.parse import urlencode
from datetime import datetime, timezone
import socket
from queue import Queue



class AsyncBinanceREST:
    def __init__(self, api_key: str, api_secret: str,
                 base_url: str = "https://testnet.binancefuture.com"):
        self.api_key     = api_key
        self.api_secret  = api_secret.encode()
        self.base_url    = base_url.rstrip("/")
        # The client session is created without a loop argument
        # as it will use the running loop from the context where it's awaited.
        self._sess: aiohttp.ClientSession | None = None
        self._lock = asyncio.Lock()

    async def _get_session(self) -> aiohttp.ClientSession:
        """Initializes the session on first use."""
        async with self._lock:
            if self._sess is None or self._sess.closed:
                self._sess = aiohttp.ClientSession(
                    headers={"X-MBX-APIKEY": self.api_key},
                    timeout=aiohttp.ClientTimeout(total=10) # Increased timeout slightly
                )
        return self._sess

    def _sign(self, params: dict) -> str:
        """Signs a dictionary of parameters."""
        query = urlencode(params, True)
        sig   = hmac.new(self.api_secret, query.encode(), hashlib.sha256).hexdigest()
        return f"{query}&signature={sig}"

    async def _call(self, method: str, path: str, params: dict | None = None) -> dict:
        """Makes a signed, asynchronous API call."""
        if params is None:
            params = {}
        # Ensure timestamp is included
        if "timestamp" not in params:
             params["timestamp"] = int(time.time() * 1000)

        url = f"{self.base_url}{path}?{self._sign(params)}"
        session = await self._get_session()

        async with session.request(method.upper(), url) as resp:
            # The response is checked for errors and the JSON body is returned.
            # Using raise_for_status() is a good practice to catch HTTP errors.
            resp.raise_for_status()
            return await resp.json()

    async def close(self):
        """Closes the aiohttp session."""
        if self._sess and not self._sess.closed:
            await self._sess.close()

    # --- Public API Wrappers (can be expanded as needed) ---
    async def account(self, params: dict | None = None):
        return await self._call("GET", "/fapi/v2/account", params)

    async def exchange_info(self):
        # exchangeInfo does not require signing
        session = await self._get_session()
        url = f"{self.base_url}/fapi/v1/exchangeInfo"
        async with session.get(url) as resp:
            resp.raise_for_status()
            return await resp.json()
        
