import time
import hmac
import hashlib
import requests
from urllib.parse import urlencode
from datetime import datetime
# >>> ASYNC PATCH >>>
import asyncio
from exchange.binance_rest_async import AsyncBinanceREST # Import our new async client
# <<< ASYNC PATCH <<<

class InventoryManager: # Renamed from PositionManager
    def __init__(self, api_key: str, api_secret: str, loop: asyncio.AbstractEventLoop):
        self.base    = "https://testnet.binancefuture.com"
        self.key     = api_key
        self.secret  = api_secret
        self._loop   = loop # Store the main event loop
        self.events: list[dict] = []
        self.position = 0 # Track current position
        self._rest_async = AsyncBinanceREST(api_key=self.key,
                                            api_secret=self.secret,
                                            base_url=self.base)

    # ——————————————————————————————————————————————————————————
    # event logging
    # ——————————————————————————————————————————————————————————

    def log(self, action: str, order: dict):
        self.events.append({
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "action": action,
            "order": order
        })

    def get_logs(self) -> list[dict]:
        return list(self.events)

    def clear_logs(self):
        self.events.clear()

    # ——————————————————————————————————————————————————————————
    # account snapshot
    # ——————————————————————————————————————————————————————————

    def _sign(self, params: dict) -> str:
        qs  = urlencode(params)
        sig = hmac.new(self.secret.encode(), qs.encode(), hashlib.sha256).hexdigest()
        return f"{qs}&signature={sig}"

    async def fetch_account_async(self) -> dict:
        ts = int(time.time() * 1000)
        params = {"timestamp": ts, "recvWindow": 5000}
        return await self._rest_async.account(params)

    async def get_open_positions_async(self) -> list[dict]:
        acct = await self.fetch_account_async()
        return [p for p in acct.get("positions", []) if float(p.get("positionAmt", 0)) != 0.0]

    async def update_position_async(self, symbol: str):
        open_positions = await self.get_open_positions_async()
        for pos in open_positions:
            if pos["symbol"].lower() == symbol.lower():
                self.position = float(pos["positionAmt"])
                return
        self.position = 0

    async def get_realised_pnl_async(self) -> float:
        return 0.0

    async def get_unrealised_pnl_async(self) -> float:
        summary = await self.fetch_account_async()
        return float(summary.get("totalUnrealizedProfit", 0))

    # --- SYNC WRAPPERS (for Dash UI threads) ---
    def fetch_account(self) -> dict:
        future = asyncio.run_coroutine_threadsafe(self.fetch_account_async(), self._loop)
        return future.result(timeout=10)
    def get_account_summary(self) -> dict:
        acct = self.fetch_account()
        return {"wallet_balance": float(acct.get("totalWalletBalance", 0)),"unrealized_profit": float(acct.get("totalUnrealizedProfit", 0)),"margin_balance": float(acct.get("totalMarginBalance", 0)),"available_balance": float(acct.get("availableBalance", 0)),"initial_margin": float(acct.get("totalInitialMargin", 0)),"maint_margin": float(acct.get("totalMaintMargin", 0)),}
    def get_realised_pnl(self) -> float: return 0.0
    def get_unrealised_pnl(self) -> float: return self.get_account_summary()["unrealized_profit"]
    def get_open_positions(self) -> list[dict]: return self.fetch_account().get("positions", [])
    def update_position(self, symbol: str): open_positions = self.get_open_positions(); self.position = next((float(p["positionAmt"]) for p in open_positions if p["symbol"].lower() == symbol.lower()), 0)
    def get_position(self): return self.position 

    # def fetch_account(self) -> dict:
    #     future = asyncio.run_coroutine_threadsafe(self.fetch_account_async(), self._loop)
    #     return future.result(timeout=10)

    # def get_account_summary(self) -> dict:
    #     acct = self.fetch_account()
    #     return {
    #         "wallet_balance":     float(acct.get("totalWalletBalance", 0)),
    #         "unrealized_profit":  float(acct.get("totalUnrealizedProfit", 0)),
    #         "margin_balance":     float(acct.get("totalMarginBalance", 0)),
    #         "available_balance":  float(acct.get("availableBalance", 0)),
    #         "initial_margin":     float(acct.get("totalInitialMargin", 0)),
    #         "maint_margin":       float(acct.get("totalMaintMargin", 0)),
    #     }

    # def get_realised_pnl(self) -> float:                                                #WIP...
    #     return 0.0
    
    # def get_account_equity(self) -> float:
    #     """Wallet balance + unrealised PnL (USDT)"""
    #     s = self.get_account_summary()
    #     # Original code had a syntax error here, which I've corrected.
    #     return s["wallet_balance"] + s["unrealized_profit"]
    
    # def get_account_balance(self) -> float:
    #     """Wallet balance onlyy"""
    #     return self.get_account_summary()["available_balance"]
    
    # def get_unrealised_pnl(self) -> float:
    #     """Total unrealised PnL across positions (USDT)"""
    #     return self.get_account_summary()["unrealized_profit"]
    
    # def get_open_positions(self) -> list[dict]:
    #     acct = self.fetch_account()
    #     return [p for p in acct.get("positions", []) if float(p.get("positionAmt", 0)) != 0.0]

    # def update_position(self, symbol: str):
    #     open_positions = self.get_open_positions()
    #     for pos in open_positions:
    #         if pos["symbol"].lower() == symbol.lower():
    #             self.position = float(pos["positionAmt"])
    #             break
    #     else:
    #         self.position = 0

    # def get_position(self):
    #     # Return the current position
    #     return self.position

    # def manage_inventory_risk(self):
        # Implement logic to manage inventory risk (e.g., hedging)
        # pass