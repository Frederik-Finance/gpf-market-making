from __future__ import annotations
import asyncio, inspect, os, time, csv, json, atexit, enum, pathlib
from typing import Callable, List, Dict, Any, Awaitable
from datetime import datetime as _dt, timezone
import config
import threading

# ──────────────────── enums & helpers ────────────────────────────────────── #
class RiskState(enum.Enum):
    GREEN  = "GREEN"
    ORANGE = "ORANGE"
    RED    = "RED"

def _utcnow_ts() -> float:
    return time.time()


# ──────────────────── enums & helpers ────────────────────────────────────── #
class RiskState(enum.Enum):
    GREEN  = "GREEN"
    ORANGE = "ORANGE"
    RED    = "RED"

def _utcnow_ts() -> float:
    return time.time()
class RiskManager:
    def __init__(self,
                  *, 
                  get_position: Callable[[], float], 
                  get_mid_price: Callable[[], float], 
                  get_realised_pnl: Callable[[], Awaitable[float]], 
                  get_unrealised_pnl: Callable[[], Awaitable[float]], 
                  cancel_all_quotes: Callable[[], Awaitable[None]], 
                  get_md_latency: Callable[[], float], 
                  get_dec_latency: Callable[[], float], 
                  get_rtt_latency: Callable[[], float], 
                  heartbeat_sec: float = 0.2
                  ) -> None:
        self._get_pos, self._get_mid = get_position, get_mid_price
        self._get_rpnl, self._get_upnl = get_realised_pnl, get_unrealised_pnl
        self._cancel = cancel_all_quotes
        self._max_notional = config.RISK_MAX_NET_NOTIONAL
        self._max_qty = config.RISK_MAX_POSITION_QTY
        self._max_daily_loss = config.RISK_MAX_DAILY_LOSS
        self._max_dd = config.RISK_MAX_INTRADAY_DD
        self._heartbeat_sec, self._running, self._state = heartbeat_sec, True, RiskState.GREEN
        self._execution_allowed, self._peak_pnl = True, 0.0
        self._trail: List[Dict[str, Any]] = []
        self._is_bid_quoting_blocked, self._is_ask_quoting_blocked = False, False
        self.session_start_ts = _utcnow_ts()
        self._get_md_lat, self._get_dec_lat, self._get_rtt_lat = get_md_latency, get_dec_latency, get_rtt_latency
        self._state_lock = threading.Lock()
        atexit.register(self.stop)
    
    async def monitor_async(self) -> None:
        while self._running:
            try:
                await self._heartbeat_async()
            except Exception as exc:
                with self._state_lock:
                    self._log_event("ERROR", f"{type(exc).__name__}: {exc}")
            await asyncio.sleep(self._heartbeat_sec)

    async def _heartbeat_async(self) -> None:
        pnl = await self._get_rpnl() + await self._get_upnl()
        
        with self._state_lock:
            pos, mid = self._get_pos(), self._get_mid()
            net_notl, qty_abs = abs(pos) * mid if mid and pos else 0.0, abs(pos)

            if pnl > self._peak_pnl: self._peak_pnl = pnl
            drawdown = pnl - self._peak_pnl
            breach_reasons: List[str] = []
            if net_notl > self._max_notional: breach_reasons.append(f"net_notional>{self._max_notional}")
            if qty_abs > self._max_qty: breach_reasons.append(f"qty>{self._max_qty}")
            if pnl < -self._max_daily_loss: breach_reasons.append(f"pnl<{-self._max_daily_loss}")
            if drawdown < -self._max_dd: breach_reasons.append(f"dd<{-self._max_dd}")
            
            should_hard_stop = bool(breach_reasons and self._state is not RiskState.RED)
            should_recover = bool(not breach_reasons and self._state is RiskState.RED)

        if should_hard_stop:
            await self._hard_stop_async(breach_reasons)
        elif should_recover:
            with self._state_lock:
                self._state, self._execution_allowed = RiskState.ORANGE, True
                self._log_event("RECOVER", "limits back within threshold")

        # FIX 2: The duplicated, unlocked logic block has been REMOVED from here.
        
    async def _hard_stop_async(self, reasons: List[str]) -> None:
        # FIX 3: Add the lock here to prevent race conditions.
        with self._state_lock:
            self._state, self._execution_allowed = RiskState.RED, False
            self._log_event("RED", ";".join(reasons))
        await self._cancel()

    def execution_permitted(self) -> bool: 
        with self._state_lock:
            return self._execution_allowed
        
    def mid_price(self) -> float: return self._get_mid()
    
    def current_state(self) -> RiskState:
        # FIX 4: Add the lock here for thread-safe reading.
        with self._state_lock:
            return self._state

    def latest_latencies(self) -> tuple[float,float,float]: return (self._get_md_lat(), self._get_dec_lat(), self._get_rtt_lat())
    
    def manual_block_all_quotes(self, block: bool): 
        with self._state_lock:
            self._execution_allowed = not block
            self._log_event("MANUAL_BLOCK" if block else "MANUAL_UNBLOCK", "All quoting manually toggled.")
    
    def manual_block_side(self, side: str, block: bool):
        with self._state_lock:
            side = side.upper()
            if side == "BUY": self._is_bid_quoting_blocked = block
            elif side == "SELL": self._is_ask_quoting_blocked = block
            else: return
            self._log_event(f"MANUAL_{side}_BLOCK" if block else f"MANUAL_{side}_UNBLOCK", f"{side} quoting manually toggled.")
   
    def is_bid_blocked(self) -> bool: 
        with self._state_lock:
            return self._is_bid_quoting_blocked
    
    def is_ask_blocked(self) -> bool: 
        with self._state_lock:
            return self._is_ask_quoting_blocked

    def _log_event(self, evt_type: str, msg: str) -> None: 
        # FIX 5: Correct the call to use the imported 'timezone' object directly.
        self._trail.append({"ts": _dt.now(timezone.utc).isoformat(timespec="seconds"), "state": self._state.value, "event": evt_type, "msg": msg})
    
    def stop(self) -> None:
        if not self._running: return
        self._running = False
        # FIX 6: Correct the call here as well.
        summary = {"session_start": _dt.utcfromtimestamp(self.session_start_ts).isoformat(timespec="seconds"), "session_end": _dt.now(timezone.utc).isoformat(timespec="seconds"), "final_state": self._state.value, "final_pnl": "N/A (not fetched on shutdown)", "peak_pnl": self._peak_pnl, "events": len(self._trail)}
        pathlib.Path(config.RISK_REPORT_DIR).mkdir(parents=True, exist_ok=True)
        fpath = os.path.join(config.RISK_REPORT_DIR, f"{_dt.utcnow().strftime('%Y-%m-%d_%H-%M-%S')}.{config.RISK_REPORT_FMT}")
        with open(fpath, "w", encoding="utf-8") as f:
            if config.RISK_REPORT_FMT.lower() == "json": json.dump({"summary": summary, "trail": self._trail}, f, indent=2)
            else:
                writer = csv.writer(f); writer.writerow(["# summary"]); [writer.writerow(i) for i in summary.items()]; writer.writerow([]); writer.writerow(["ts", "state", "event", "msg"]); [writer.writerow(row.values()) for row in self._trail]
        print(f"[RiskManager] Session report written to {fpath}")
# # ──────────────────── main class ─────────────────────────────────────────── #
# class RiskManager:
#     def __init__(self,
#                   *, 
#                   get_position: Callable[[], float], 
#                   get_mid_price: Callable[[], float], 
#                   get_realised_pnl: Callable[[], Awaitable[float]], 
#                   get_unrealised_pnl: Callable[[], Awaitable[float]], 
#                   cancel_all_quotes: Callable[[], Awaitable[None]], 
#                   get_md_latency: Callable[[], float], 
#                   get_dec_latency: Callable[[], float], 
#                   get_rtt_latency: Callable[[], float], 
#                   heartbeat_sec: float = 0.2
#                   ) -> None:
#         self._get_pos, self._get_mid = get_position, get_mid_price
#         self._get_rpnl, self._get_upnl = get_realised_pnl, get_unrealised_pnl
#         self._cancel = cancel_all_quotes
#         self._max_notional = config.RISK_MAX_NET_NOTIONAL
#         self._max_qty = config.RISK_MAX_POSITION_QTY
#         self._max_daily_loss = config.RISK_MAX_DAILY_LOSS
#         self._max_dd = config.RISK_MAX_INTRADAY_DD
#         self._heartbeat_sec, self._running, self._state = heartbeat_sec, True, RiskState.GREEN
#         self._execution_allowed, self._peak_pnl = True, 0.0
#         self._trail: List[Dict[str, Any]] = []
#         self._is_bid_quoting_blocked, self._is_ask_quoting_blocked = False, False
#         self.session_start_ts = _utcnow_ts()
#         self._get_md_lat, self._get_dec_lat, self._get_rtt_lat = get_md_latency, get_dec_latency, get_rtt_latency
#         self._state_lock = threading.Lock()
#         atexit.register(self.stop)
    
#     async def monitor_async(self) -> None:
#         while self._running:
#             try: await self._heartbeat_async()
#             except Exception as exc: self._log_event("ERROR", f"{type(exc).__name__}: {exc}")
#             await asyncio.sleep(self._heartbeat_sec)

#     async def _heartbeat_async(self) -> None:
#         with self._state_lock:
#             pos, mid = self._get_pos(), self._get_mid()
#             net_notl, qty_abs = abs(pos) * mid if mid and pos else 0.0, abs(pos)

#         pnl = await self._get_rpnl() + await self._get_upnl()

#         with self._state_lock:
#             if pnl > self._peak_pnl: self._peak_pnl = pnl
#             drawdown = pnl - self._peak_pnl
#             breach_reasons: List[str] = []
#             if net_notl > self._max_notional: breach_reasons.append(f"net_notional>{self._max_notional}")
#             if qty_abs > self._max_qty: breach_reasons.append(f"qty>{self._max_qty}")
#             if pnl < -self._max_daily_loss: breach_reasons.append(f"pnl<{-self._max_daily_loss}")
#             if drawdown < -self._max_dd: breach_reasons.append(f"dd<{-self._max_dd}")
#             should_hard_stop = bool(breach_reasons and self._state is not RiskState.RED)
#             should_recover = bool(not breach_reasons and self._state is RiskState.RED)

#         if should_hard_stop:
#             await self._hard_stop_async(breach_reasons)
#         elif should_recover:
#             with self._state_lock:
#                 self._state, self._execution_allowed = RiskState.ORANGE, True
#                 self._log_event("RECOVER", "limits back within threshold")

#         if breach_reasons and self._state is not RiskState.RED: await self._hard_stop_async(breach_reasons)
#         elif not breach_reasons and self._state is RiskState.RED:
#             self._state, self._execution_allowed = RiskState.ORANGE, True
#             self._log_event("RECOVER", "limits back within threshold")

#     async def _hard_stop_async(self, reasons: List[str]) -> None:
#         self._state, self._execution_allowed = RiskState.RED, False
#         self._log_event("RED", ";".join(reasons))
#         await self._cancel()

#     def execution_permitted(self) -> bool: 
#         with self._state_lock:
#             return self._execution_allowed
        
#     def mid_price(self) -> float: return self._get_mid()
#     def current_state(self) -> RiskState: return self._state
#     def latest_latencies(self) -> tuple[float,float,float]: return (self._get_md_lat(), self._get_dec_lat(), self._get_rtt_lat())
#     def manual_block_all_quotes(self, block: bool): 
#         with self._state_lock:
#             self._execution_allowed = not block
#             self._log_event("MANUAL_BLOCK" if block else "MANUAL_UNBLOCK", "All quoting manually toggled.")
    
#     def manual_block_side(self, side: str, block: bool):
#         with self._state_lock:
#             side = side.upper()
#             if side == "BUY": self._is_bid_quoting_blocked = block
#             elif side == "SELL": self._is_ask_quoting_blocked = block
#             else: return
#             self._log_event(f"MANUAL_{side}_BLOCK" if block else f"MANUAL_{side}_UNBLOCK", f"{side} quoting manually toggled.")
   
#     def is_bid_blocked(self) -> bool: 
#         with self._state_lock:
#             return self._is_bid_quoting_blocked
    
#     def is_ask_blocked(self) -> bool: 
#         with self._state_lock:
#             return self._is_ask_quoting_blocked

#     def _log_event(self, evt_type: str, msg: str) -> None: 
#         self._trail.append({"ts": _dt.now(_dt.timezone.utc).isoformat(timespec="seconds"), "state": self._state.value, "event": evt_type, "msg": msg})
#     def stop(self) -> None:
#         if not self._running: return
#         self._running = False
#         summary = {"session_start": _dt.utcfromtimestamp(self.session_start_ts).isoformat(timespec="seconds"), "session_end": _dt.now(_dt.timezone.utc).isoformat(timespec="seconds"), "final_state": self._state.value, "final_pnl": "N/A (not fetched on shutdown)", "peak_pnl": self._peak_pnl, "events": len(self._trail)}
#         pathlib.Path(config.RISK_REPORT_DIR).mkdir(parents=True, exist_ok=True)
#         fpath = os.path.join(config.RISK_REPORT_DIR, f"{_dt.utcnow().strftime('%Y-%m-%d_%H-%M-%S')}.{config.RISK_REPORT_FMT}")
#         with open(fpath, "w", encoding="utf-8") as f:
#             if config.RISK_REPORT_FMT.lower() == "json": json.dump({"summary": summary, "trail": self._trail}, f, indent=2)
#             else:
#                 writer = csv.writer(f); writer.writerow(["# summary"]); [writer.writerow(i) for i in summary.items()]; writer.writerow([]); writer.writerow(["ts", "state", "event", "msg"]); [writer.writerow(row.values()) for row in self._trail]
#         print(f"[RiskManager] Session report written to {fpath}")