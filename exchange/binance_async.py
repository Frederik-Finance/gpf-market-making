import asyncio, logging, websockets, json, time, requests
from typing import Optional, List, Tuple


class AsyncOrderbookCollector:
    def __init__(self,
                 symbol: str,
                 depth: int = 5,
                 market_type: str = "futures") -> None:
        self.symbol      = symbol.lower()
        self.depth       = depth
        self.market_type = market_type.lower()
        base_ws = ("wss://fstream.binancefuture.com/ws"
                   if self.market_type == "futures"
                   else "wss://stream.testnet.binance.vision/ws")
        self._url = f"{base_ws}/{self.symbol}@depth{depth}@100ms"

        self.message_queue = asyncio.Queue(maxsize=256)
        self._stop_event = asyncio.Event()

        self.current_bids: List[Tuple[float, float]] = []
        self.current_asks: List[Tuple[float, float]] = []
        self._last_md_latency   = 0.0
        self._last_feed_gap     = 0.0
        self._prev_local_ts     = None
        self._clock_offset      = 0.0
        self._last_ping_latency = float("inf")
        self._tasks: List[asyncio.Task] = []
    def get_last_md_latency(self) -> float:
        return self._last_md_latency
    def get_feed_staleness(self) -> float:
        if self._prev_local_ts is None: return 0.0
        return time.time() - self._prev_local_ts
    def get_last_ping_latency(self) -> float:
        return self._last_ping_latency
    # --- ASYNC DAEMONS ---
    async def _ping_daemon(self) -> None:
        """Asynchronously pings the server periodically."""
        host = "testnet.binancefuture.com"
        while not self._stop_event.is_set():
            try:
                t0 = time.perf_counter()
                _, writer = await asyncio.wait_for(asyncio.open_connection(host, 443), timeout=2.0)
                writer.close()
                await writer.wait_closed()
                self._last_ping_latency = time.perf_counter() - t0
            except (OSError, asyncio.TimeoutError):
                self._last_ping_latency = float("inf")
            
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=5)
            except asyncio.TimeoutError:
                continue
    async def _offset_daemon(self) -> None:
        """Asynchronously syncs clock offset periodically."""
        loop = asyncio.get_running_loop()
        url = "https://testnet.binancefuture.com/fapi/v1/time"
        while not self._stop_event.is_set():
            try:
                resp = await loop.run_in_executor(None, lambda: requests.get(url, timeout=2))
                resp.raise_for_status()
                server_ts = resp.json()["serverTime"] / 1000.0
                self._clock_offset = time.time() - server_ts
            except requests.RequestException:
                self._clock_offset = 0.0
            
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=60)
            except asyncio.TimeoutError:
                continue
    async def _connect(self) -> None:
        """The main websocket connection and message handling loop."""
        logging.info("[Collector] Starting websocket connection to %s", self._url)
        while not self._stop_event.is_set():
            try:
                async with websockets.connect(self._url, ping_interval=20, ping_timeout=10) as ws:
                    logging.info("[Collector] WebSocket connected successfully.")
                    async for raw_msg in ws:
                        local_now = time.time()
                        adj_now = local_now - self._clock_offset
                        if self._prev_local_ts is not None:
                            self._last_feed_gap = local_now - self._prev_local_ts
                        self._prev_local_ts = local_now

                        d = json.loads(raw_msg)
                        exch_ts = d.get('E', 0) / 1000.0 if d.get('E') else adj_now
                        self._last_md_latency = max(adj_now - exch_ts, 0.0)

                        bids_raw = d.get("bids", d.get("b", []))[:self.depth]
                        asks_raw = d.get("asks", d.get("a", []))[:self.depth]
                        self.current_bids = [(float(p), float(q)) for p, q in bids_raw]
                        self.current_asks = [(float(p), float(q)) for p, q in asks_raw]
                        
                        try:
                            self.message_queue.put_nowait(raw_msg)
                        except asyncio.QueueFull:
                            logging.warning("[Collector] Queue is full. Message dropped.")
            except Exception as e:
                logging.error("[Collector] WebSocket error: %s. Reconnecting in 5s...", e)
                await asyncio.sleep(5)
    # --- PUBLIC ORCHESTRATORS ---
    def start(self, loop: asyncio.AbstractEventLoop):
        """Creates and starts all necessary asyncio tasks."""
        self._tasks.append(loop.create_task(self._connect()))
        self._tasks.append(loop.create_task(self._offset_daemon()))
        self._tasks.append(loop.create_task(self._ping_daemon()))
    async def stop(self):
        """Gracefully stops all running tasks."""
        if not self._stop_event.is_set():
            self._stop_event.set()
            await asyncio.gather(*self._tasks, return_exceptions=True)
            logging.info("AsyncOrderbookCollector tasks stopped.")