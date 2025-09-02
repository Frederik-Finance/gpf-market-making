import websocket, json, threading, time, logging, requests
from datetime import datetime, timezone
import socket
from queue import Queue

# ─── Orderbook Collector (Testnet Spot / Futures) ──────────────────────────
class BinanceOrderbookCollector:
    def __init__(self, pf, symbol: str, market_type: str = "futures"):
        """
        market_type : "spot" | "futures"
            spot    = Testnet Spot  (stream.testnet.binance.vision)
            futures = Testnet USDT-M Futures (fstream.binancefuture.com)
        """
        # latency & feed-gap trackers
        self._last_md_latency   = 0.0   # seconds
        self._prev_local_ts     = None  # raw local time of previous msg
        self._clock_offset      = 0.0   # local − server (seconds)
        self.message_queue = Queue()
        self._last_ping_latency = 0.0
        self.pf          = pf
        self.symbol      = symbol.lower()
        self.market_type = market_type.lower()
        self.current_bids, self.current_asks = [], []
        self._stop       = threading.Event()

        # initial clock sync and background resync every 60 s
        self._sync_offset()
        threading.Thread(target=self._offset_daemon, daemon=True).start()
        threading.Thread(target=self._ping_daemon, daemon=True).start()
        base_url = ("wss://fstream.binancefuture.com/ws"
                    if self.market_type == "futures"
                    else "wss://stream.testnet.binance.vision/ws")
        url = f"{base_url}/{self.symbol}@depth5@100ms"

        self.ws = websocket.WebSocketApp(
            url,
            on_open    = self.on_open,
            on_message = self.on_message,
            on_error   = self.on_error,
            on_close   = self.on_close
        )

    # ─── PING LATENCY CHECK ─────────────────────────────────────────
    def _ping_daemon(self):
        """Periodically pings the server from a clean background thread."""
        host = "testnet.binancefuture.com"
        while not self._stop.is_set():
            try:
                t0 = time.perf_counter()
                sock = socket.create_connection((host, 443), timeout=1.0)
                sock.close()
                self._last_ping_latency = time.perf_counter() - t0
            except OSError:
                self._last_ping_latency = float("inf")
            time.sleep(5) # Ping every 5 seconds

    def get_last_ping_latency(self) -> float:
        """Public getter for the pre-calculated ping."""
        return self._last_ping_latency
    
    # ─── clock offset maintenance ─────────────────────────────────────────
    def _offset_daemon(self):
        while not self._stop.is_set():
            time.sleep(60)
            self._sync_offset()

    # ─── TIME OFFSET ─────────────────────────────────────────
    def _sync_offset(self):
        try:
            r = requests.get(
                "https://testnet.binancefuture.com/fapi/v1/time", timeout=2
            )
            server_ts = r.json()["serverTime"] / 1000.0  # ms → s
            self._clock_offset = time.time() - server_ts
        except Exception:
            self._clock_offset = 0.0   # silent fallback

    # ─── websocket callbacks ─────────────────────────────────────────────
    def on_open(self, ws):
        logging.info("Connected → %s@depth5@100ms  (%s)",
                     self.symbol, self.market_type)

    def on_message(self, ws, msg):
        self.message_queue.put(msg)

    def process_message_from_queue(self, msg: str):
        """Contains the original on_message logic. Called by the consumer thread."""
        local_now = time.time()
        adj_now   = local_now - self._clock_offset
        if self._prev_local_ts is not None:
            self._last_feed_gap = local_now - self._prev_local_ts
        else:
            self._last_feed_gap = 0.0
        self._prev_local_ts = local_now

        d = json.loads(msg)

        exch_ts = adj_now
        if (e := d.get('E', 0)) > 0:
            exch_ts = e / 1000.0

        self._last_md_latency = max(adj_now - exch_ts, 0.0)

        bids_raw = d.get("bids", d.get("b", []))[:5]
        asks_raw = d.get("asks", d.get("a", []))[:5]
        self.current_bids = [(float(p), float(q)) for p, q in bids_raw]
        self.current_asks = [(float(p), float(q)) for p, q in asks_raw]
        
    def on_error(self, ws, err):
        logging.error(err)

    def on_close(self, ws, *args):
        logging.info("WebSocket closed: %s", args)

    # ─── orchestration ───────────────────────────────────────────────────
    def run(self):
        while not self._stop.is_set():
            self.ws.run_forever(ping_interval=20, ping_timeout=10)
            time.sleep(5)

    def stop(self):
        self._stop.set()
        self.ws.close()

    # ─── public getters used by RiskManager & UI ─────────────────────────
    def get_last_md_latency(self) -> float:
        """Seconds between exchange eventTime and local arrival."""
        return self._last_md_latency

    def get_feed_staleness(self) -> float:
        """Seconds since the most recent depth update."""
        if self._prev_local_ts is None:
            return 0.0
        return time.time() - self._prev_local_ts

# ─── helper: run collector in its own thread ─────────────────────────────
def _collector_worker(col: "BinanceOrderbookCollector") -> None:
    try:
        col.run()
    finally:
        col.stop()
        logging.info("Collector thread for %s stopped.", col.symbol.upper())
