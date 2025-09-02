import time, hmac, hashlib, uuid, asyncio, aiohttp
from urllib.parse import urlencode
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, getcontext
from collections import deque
from datetime import datetime, timezone
import config
from exchange.binance_rest_async import AsyncBinanceREST


class TrackedOrder:
    __slots__ = ("cid", "order_id", "side", "symbol", "qty", "price", "placed_ts", "pair_id")
    def __init__(self, *, cid, order_id, side, symbol, qty, price, pair_id):
        self.cid, self.order_id, self.side, self.symbol = cid, order_id, side, symbol
        self.qty, self.price, self.pair_id = qty, price, pair_id
        self.placed_ts = datetime.now(timezone.utc).timestamp()

def get_formatting_precision(value_str: str) -> int:
    if '.' in value_str:
        if 'e-' in value_str:
            try:
                return int(value_str.split('e-')[-1])
            except ValueError: 
                return 8 
        return len(value_str.split('.')[1])
    return 0

def adjust_price(price: float, tick_size_str: str) -> str:
    getcontext().prec = 30 
    price_decimal = Decimal(str(price))
    tick_size_decimal = Decimal(tick_size_str)
    if tick_size_decimal == Decimal('0'):
        formatting_precision = get_formatting_precision(tick_size_str) if tick_size_str != '0' else (price_decimal.as_tuple().exponent * -1)
        return f"{price_decimal:.{max(0, formatting_precision)}f}"
    adjusted_price_decimal = (price_decimal / tick_size_decimal).quantize(Decimal('1'), rounding=ROUND_HALF_UP) * tick_size_decimal
    formatting_precision = get_formatting_precision(tick_size_str)
    return f"{adjusted_price_decimal:.{formatting_precision}f}"

def adjust_quantity(quantity: float, step_size_str: str, min_qty_str: str) -> str:
    getcontext().prec = 30 
    quantity_decimal = Decimal(str(quantity))
    step_size_decimal = Decimal(step_size_str)
    min_qty_decimal = Decimal(min_qty_str)

    if step_size_decimal == Decimal('0'): 
        formatting_precision = get_formatting_precision(min_qty_str)
        return f"{quantity_decimal:.{formatting_precision}f}"
    
    adjusted_quantity_decimal: Decimal
    if quantity_decimal < min_qty_decimal:
        num_steps = (quantity_decimal / step_size_decimal).quantize(Decimal('0'), rounding=ROUND_DOWN)
        adjusted_quantity_decimal = num_steps * step_size_decimal
    else:
        adjusted_quantity_decimal = ((quantity_decimal - min_qty_decimal) / step_size_decimal).quantize(Decimal('0'), rounding=ROUND_DOWN) * step_size_decimal + min_qty_decimal
        if adjusted_quantity_decimal > quantity_decimal or adjusted_quantity_decimal < min_qty_decimal : 
            num_total_steps = (quantity_decimal / step_size_decimal).quantize(Decimal('0'), rounding=ROUND_DOWN)
            adjusted_quantity_decimal = num_total_steps * step_size_decimal
    if adjusted_quantity_decimal < min_qty_decimal and quantity_decimal >= min_qty_decimal:
        pass
    formatting_precision = get_formatting_precision(step_size_str)
    return f"{adjusted_quantity_decimal:.{formatting_precision}f}"

class OrderExecution:
    BASE = "https://testnet.binancefuture.com" 

    def __init__(self, api_key: str, api_secret: str, loop: asyncio.AbstractEventLoop, strategy_id: str = "mm_strat_01", max_open_orders: int = 12):
        self.key = api_key
        self.secret = api_secret
        self._loop = loop
        self.exchange_info = None
        self.strategy_id = strategy_id
        self.max_open_orders = max_open_orders
        
        self._rest_async = AsyncBinanceREST(
            api_key=self.key, api_secret=self.secret, base_url=self.BASE
        )
        
        self.active_limit_orders_map: dict[str, dict[str, list["TrackedOrder"]]] = {}
        self.open_order_queue: deque[tuple[float, str, str, str]] = deque()
        
    async def initialize(self):
        """Asynchronously fetches essential initial data."""
        print("Initializing OrderExecution: fetching exchange info...")
        try:
            self.exchange_info = await self._rest_async.exchange_info()
            print("Exchange information fetched successfully.")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            print(f"FATAL: Could not fetch exchange info on startup. Error: {e}")
            raise
    
    def _get_current_open_order_count(self) -> int:
        cnt = 0
        for side_map in self.active_limit_orders_map.values():
            for lst in side_map.values():
                cnt += len(lst)
        return cnt

    async def _enforce_max_open_orders_limit(self):
        current_count = self._get_current_open_order_count()
        orders_to_cancel_to_make_space = current_count - self.max_open_orders + 1
        
        if orders_to_cancel_to_make_space > 0:
            print(f"Open order limit ({self.max_open_orders}) reached. Current: {current_count}. Need to cancel {orders_to_cancel_to_make_space} oldest order(s) to make space for a new one.")
            
            successfully_removed_locally_count = 0

            for attempt in range(orders_to_cancel_to_make_space):
                if not self.open_order_queue:
                    print("DEBUG: open_order_queue is empty, cannot select oldest order to cancel.")
                    break

                _timestamp, symbol_from_queue, side_from_queue, cid_from_queue = self.open_order_queue[0]
                print(f"Attempting to cancel oldest order from queue: {cid_from_queue} ({symbol_from_queue} {side_from_queue}) (Attempt {attempt+1}/{orders_to_cancel_to_make_space})")
                cancel_api_result = await self.cancel_tracked_order_async(
                    symbol_from_queue, 
                    side_from_queue, 
                    specific_cid_to_match=cid_from_queue
                )
                print(f"DEBUG: _enforce - cancel_tracked_order result for {cid_from_queue}: {cancel_api_result}")
                order_considered_gone = False
                if cancel_api_result:
                    if cancel_api_result.get("status") == "CANCELED":
                        order_considered_gone = True
                    elif cancel_api_result.get("code") == -2011:
                        order_considered_gone = True
                    elif cancel_api_result.get("info") and ("No active" in cancel_api_result.get("info") or "No matching order found" in cancel_api_result.get("info")):
                        order_considered_gone = True 
                if order_considered_gone:
                    successfully_removed_locally_count += 1
                    print(f"DEBUG: _enforce - Order {cid_from_queue} processed (cancelled/not found). Count of successfully processed: {successfully_removed_locally_count}.")
                else:
                    print(f"Failed to confirm cancellation/absence of oldest order {cid_from_queue} via API. Result: {cancel_api_result}. Limit enforcement might be impacted. The order might still be in local tracking.")
                if self._get_current_open_order_count() < self.max_open_orders:
                    print(f"DEBUG: _enforce - Enough space made. Current open orders: {self._get_current_open_order_count()}/{self.max_open_orders}.")
                    break
            
            final_current_count = self._get_current_open_order_count()
            if final_current_count >= self.max_open_orders:
                print(f"Warning: Still at or over max_open_orders ({final_current_count}/{self.max_open_orders}) after attempting {orders_to_cancel_to_make_space} cancellations. New order placement might be rejected by exchange.")
            else:
                print(f"DEBUG: _enforce - Space available. Current open orders: {final_current_count}/{self.max_open_orders}.")
        else:
            pass
    
    async def _fetch_exchange_info_async(self):
        """Asynchronously fetches exchange information."""
        print("Fetching exchange information (async)...")
        try:
            self.exchange_info = await self._rest_async.exchange_info()
            print("Exchange information fetched successfully (async).")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            print(f"Error fetching exchange information: {e}")
            self.exchange_info = None
            raise
    
    def _fetch_exchange_info(self):
        """Synchronous wrapper for fetching exchange info."""
        print("Fetching exchange information...")
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                future = asyncio.run_coroutine_threadsafe(self._fetch_exchange_info_async(), loop)
                future.result(timeout=10)
            else:
                asyncio.run(self._fetch_exchange_info_async())
        except Exception as e:
            print(f"Failed to run _fetch_exchange_info_async: {e}")
            raise

    def get_symbol_filters(self, symbol: str) -> dict | None:
        if self.exchange_info is None:
            print("Attempting to re-fetch exchange info as it was None.")
            try:
                self._fetch_exchange_info() 
            except Exception as e:
                print(f"Failed to re-fetch exchange info: {e}")
                return None
        
        if self.exchange_info:
            for s_info in self.exchange_info.get('symbols', []): 
                if s_info.get('symbol') == symbol.upper(): 
                    filters = {}
                    for f in s_info.get('filters', []): 
                        filter_type = f.get('filterType') 
                        if filter_type == 'PRICE_FILTER':
                            filters['price_filter'] = f
                        elif filter_type == 'LOT_SIZE':
                            filters['lot_size_filter'] = f
                        elif filter_type == 'MIN_NOTIONAL': 
                            filters['min_notional_filter'] = f
                    filters['pricePrecision'] = s_info.get('pricePrecision')
                    filters['quantityPrecision'] = s_info.get('quantityPrecision')
                    if 'price_filter' in filters and 'lot_size_filter' in filters and 'min_notional_filter' in filters:
                        return filters
                    else:
                        missing = [ftype for ftype in ['PRICE_FILTER', 'LOT_SIZE', 'MIN_NOTIONAL'] if ftype.lower().replace("_filter",'')+"_filter" not in filters]
                        print(f"Warning: Essential filters {missing} not found for {symbol}")
                        return None
        print(f"Warning: Symbol {symbol} not found in exchange info or info is malformed.")
        return None

    def _generate_client_order_id(self, symbol: str, side: str) -> str:
        strat_prefix = self.strategy_id.replace('_', '-').replace('.', '')[:7] 
        symbol_prefix = symbol.upper()[:3] 
        side_char = side.upper()[0] 
        ts_suffix = str(int(time.time_ns() // 1_000_000) % 1_000_000_000).zfill(9) 
        uuid_suffix = uuid.uuid4().hex[:3] 
        return f"{strat_prefix}-{symbol_prefix}{side_char}-{ts_suffix}-{uuid_suffix}"

    async def place_order_async(
        self,
        symbol: str, side: str, order_type: str, quantity: float, 
        price: float | None = None, time_in_force: str | None = None,
        reduce_only: bool = False, post_only: bool = True, *, pair_id: str
    ) -> dict:
        """Asynchronously places an order. The internal logic is identical to the original."""
        await self.cleanup_expired_and_excess_async()
        if self._get_current_open_order_count() >= self.max_open_orders:
            await self._enforce_max_open_orders_limit()
            if self._get_current_open_order_count() >= self.max_open_orders:
                print(f"Max open order limit ({self.max_open_orders}) still met. Skipping placement.")
                return {"error": "Max open order limit reached"}

        filters = self.get_symbol_filters(symbol)
        if not filters:
            raise ValueError(f"Could not get filters for symbol {symbol}. Order placement aborted.")

        lot_size_filter = filters['lot_size_filter']
        quantity_str = adjust_quantity(quantity, lot_size_filter['stepSize'], lot_size_filter['minQty'])
        
        if Decimal(quantity_str) <= Decimal(0) or Decimal(quantity_str) < Decimal(lot_size_filter['minQty']):
            return {"error": "Invalid quantity after adjustment"}

        client_order_id = self._generate_client_order_id(symbol, side)
        params: dict[str, str | int | bool | None] = { 
            "symbol": symbol.upper(), "side": side.upper(), "type": order_type.upper(),
            "quantity": quantity_str, "newClientOrderId": client_order_id,
        }
        
        if not (order_type.upper() == "MARKET" and side.upper() == "BUY"):
             params["reduceOnly"] = str(reduce_only).lower()
        elif reduce_only: 
            params["reduceOnly"] = "false"

        if order_type.upper() == "LIMIT":
            if price is None or time_in_force is None:
                raise ValueError("LIMIT orders require price and timeInForce.")
            price_str = adjust_price(price, filters['price_filter']['tickSize'])
            params["price"] = price_str
            params["timeInForce"] = time_in_force.upper()

        print(f"Placing order with params: {params}")
        
        order_response = {}
        try:
            t0 = time.perf_counter()
            order_response = await self._rest_async._call("POST", "/fapi/v1/order", params)
            self.last_rtt_latency = time.perf_counter() - t0

            if order_response and "orderId" in order_response:
                self._register_order(order_response, side=side.upper(), pair_id=pair_id)
                print(f"Successfully placed/tracked order: {client_order_id}")
            else:
                print(f"Order placement failed for CID {client_order_id}: {order_response}")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            self.last_rtt_latency = time.perf_counter() - t0
            print(f"Network/Request error placing order {client_order_id}: {e}")
            raise 
        return order_response 

    def place_order(
        self,
        symbol: str, side: str, order_type: str, quantity: float, 
        price: float | None = None, time_in_force: str | None = None,
        reduce_only: bool = False, post_only: bool = True, *, pair_id: str
    ) -> dict:
        """Synchronous wrapper for placing an order."""
        future = asyncio.run_coroutine_threadsafe(
            self.place_order_async(symbol, side, 
                                   order_type, quantity, 
                                   price, time_in_force, 
                                   reduce_only, post_only, 
                                   pair_id=pair_id),
                                   self._loop
        )
        return future.result(timeout=10)

    def _register_order(self, new_order: dict, side: str, pair_id: str):
        sym = new_order["symbol"].upper()
    
        to = TrackedOrder(
            cid      = new_order["clientOrderId"],
            order_id = new_order["orderId"],
            side     = side,
            symbol   = sym,
            qty   = Decimal(str(new_order.get("origQty") or new_order.get("quantity"))),
            price = Decimal(str(new_order.get("price")   or "0")),
            pair_id  = pair_id
        )
        self.active_limit_orders_map \
            .setdefault(sym, {}) \
            .setdefault(side, []) \
            .append(to)
    
        self.open_order_queue.append((to.placed_ts, sym, side, to.cid))
    
    async def cancel_tracked_order_async(self, symbol: str, side: str, specific_cid_to_match: str | None = None) -> dict:
        """
        This is the primary async cancellation method. It now contains all the
        correct logic from your original synchronous function.
        """
        symbol_upper = symbol.upper()
        side_upper = side.upper()

        orders_on_side: list[TrackedOrder] = self.active_limit_orders_map.get(symbol_upper, {}).get(side_upper, [])
        
        if not orders_on_side:
            if specific_cid_to_match:
                self.open_order_queue = deque(item for item in self.open_order_queue if item[3] != specific_cid_to_match)
            return {"info": f"No active {side_upper} orders for {symbol_upper} in map."}

        victim: TrackedOrder | None = None
        victim_index = -1
        
        if specific_cid_to_match:
            for i, order_obj in enumerate(orders_on_side):
                if order_obj.cid == specific_cid_to_match:
                    victim, victim_index = order_obj, i
                    break
            if victim is None:
                self.open_order_queue = deque(item for item in self.open_order_queue if item[3] != specific_cid_to_match)
                return {"info": f"Specific order CID {specific_cid_to_match} not found to cancel."}
        elif orders_on_side:
            victim = orders_on_side[0]
            victim_index = 0
        
        if victim is None:
            return {"info": "No order found to target for cancellation."}

        print(f"DEBUG: Targeting CID {victim.cid} (Order ID: {victim.order_id}) for async cancellation.")
        api_response_data: dict = {}
        try:
            api_response_data = await self.cancel_order_api_async(symbol_upper, client_order_id=victim.cid)
        except Exception as e:
            api_response_data = {"error": f"API call exception: {str(e)}", "clientOrderId": victim.cid}

        successfully_removed_locally = False
        if api_response_data:
            if api_response_data.get("status") == "CANCELED" or api_response_data.get("code") == -2011:
                successfully_removed_locally = True
            
            elif "error" in api_response_data:
                error_string = api_response_data.get("error", "")
                if "400" in error_string and "Bad Request" in error_string:
                    print(f"DEBUG: Interpreting 400 Bad Request for CID {victim.cid} as a non-open order. Untracking.")
                    successfully_removed_locally = True

        if successfully_removed_locally:
            if victim_index != -1 and victim_index < len(orders_on_side) and orders_on_side[victim_index].cid == victim.cid:
                orders_on_side.pop(victim_index)
                if not orders_on_side:
                    if symbol_upper in self.active_limit_orders_map and side_upper in self.active_limit_orders_map[symbol_upper]:
                        del self.active_limit_orders_map[symbol_upper][side_upper]
                    if symbol_upper in self.active_limit_orders_map and not self.active_limit_orders_map[symbol_upper]:
                        del self.active_limit_orders_map[symbol_upper]
            
            original_queue_len = len(self.open_order_queue)
            self.open_order_queue = deque(item for item in self.open_order_queue if item[3] != victim.cid)

        return api_response_data
    
    def cancel_tracked_order(
        self,
        symbol: str,
        side: str,
        specific_cid_to_match: str | None = None
    ) -> dict:
        """
        This is now the synchronous wrapper for the Dash UI. 
        It simply calls the robust async version.
        """
        future = asyncio.run_coroutine_threadsafe(
            self.cancel_tracked_order_async(symbol, side, specific_cid_to_match),
            self._loop
        )
        return future.result(timeout=10)

    async def cancel_order_api_async(self, symbol: str, order_id: int | None = None, client_order_id: str | None = None) -> dict:
        """Asynchronously cancels an order via the API."""
        if not (order_id or client_order_id):
            raise ValueError("Must specify order_id or client_order_id")
        
        params: dict[str, str | int | None] = {"symbol": symbol.upper()}
        if client_order_id:
            params["origClientOrderId"] = client_order_id
        elif order_id:
            params["orderId"] = order_id
        
        try:
            return await self._rest_async._call("DELETE", "/fapi/v1/order", params)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            print(f"Network/Request error in cancel_order_api_async: {e}")
            raise

    def cancel_order_api(self, symbol: str, order_id: int | None = None, client_order_id: str | None = None) -> dict:
        """Synchronous wrapper for canceling an order."""
        future = asyncio.run_coroutine_threadsafe(
            self.cancel_order_api_async(symbol, order_id=order_id, client_order_id=client_order_id),
            self._loop
        )
        return future.result(timeout=10)
    
    async def get_open_orders_async(self, symbol: str | None = None) -> list[dict]:
        """Asynchronously gets open orders."""
        params: dict[str, str | int | None] = {}
        if symbol:
            params["symbol"] = symbol.upper()
        
        try:
            return await self._rest_async._call("GET", "/fapi/v1/openOrders", params)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            print(f"Network/Request error getting open orders: {e}")
            raise

    def get_open_orders(self, symbol: str | None = None) -> list[dict]:
        """Synchronous wrapper for getting open orders."""
        future = asyncio.run_coroutine_threadsafe(self.get_open_orders_async(symbol), self._loop)
        return future.result(timeout=10)
   
    async def cancel_all_strategy_orders_async(self, symbol: str):
        cids_to_cancel = [(side, order.cid) for side, order_list in self.active_limit_orders_map.get(symbol.upper(), {}).items() for order in order_list]
        return await asyncio.gather(*(self.cancel_tracked_order_async(symbol, side, cid) for side, cid in cids_to_cancel))

    def cancel_all_strategy_orders(self, symbol: str):
        symbol_upper = symbol.upper()
        results: list[dict] = []

        for side in ("BUY", "SELL"):
            while True:
                orders_on_side = self.active_limit_orders_map \
                                    .get(symbol_upper, {}) \
                                    .get(side, [])
                if not orders_on_side:
                    break

                victim_cid = orders_on_side[0].cid
                api_result = self.cancel_tracked_order(symbol_upper, side,
                                                    specific_cid_to_match=victim_cid)
                results.append(api_result)

        if not results:
            print(f"No active strategy-tracked orders to cancel for {symbol_upper}.")
        return results
    
    def reconcile_active_orders(self, symbol: str | None = None):
        """
        Compares tracked orders with actual open orders from exchange and updates internal tracking.
        If symbol is None, reconciles all symbols in active_limit_orders_map.
        """
        symbols_to_reconcile = [symbol.upper()] if symbol else list(self.active_limit_orders_map.keys())
        if not symbols_to_reconcile:
            print("Reconciliation: No symbols being tracked to reconcile.")
            return

        all_exchange_open_orders = []
        try:
            print(f"Reconciliation: Fetching open orders from exchange for { 'all tracked symbols' if symbol is None else symbol }...")
            all_exchange_open_orders = self.get_open_orders(symbol.upper() if symbol else None)
        except Exception as e:
            print(f"Reconciliation: Failed to get open orders from exchange: {e}")
            return

        exchange_open_orders_set = {(o['symbol'], o['clientOrderId']) for o in all_exchange_open_orders if 'clientOrderId' in o and 'symbol' in o}
        
        print(f"Reconciliation: Found {len(all_exchange_open_orders)} open orders on exchange. Comparing with {self._get_current_open_order_count()} tracked orders.")

        for sym_upper_tracked in list(self.active_limit_orders_map.keys()):
            if symbol and sym_upper_tracked != symbol.upper():
                continue

            tracked_symbol_orders = self.active_limit_orders_map.get(sym_upper_tracked)
            if not tracked_symbol_orders:
                continue

            for side in ["BUY", "SELL"]:
                orders_list_for_side = tracked_symbol_orders.get(side, [])
                updated_orders_list = []

                for tracked_order_obj in list(orders_list_for_side):
                    if tracked_order_obj and tracked_order_obj.cid:
                        if (sym_upper_tracked, tracked_order_obj.cid) not in exchange_open_orders_set:
                            print(f"Reconciliation: Tracked order CID {tracked_order_obj.cid} (Symbol: {sym_upper_tracked}, Side: {side}) not found open on exchange. Untracking.")
                        else:
                            updated_orders_list.append(tracked_order_obj)

                if updated_orders_list:
                    self.active_limit_orders_map[sym_upper_tracked][side] = updated_orders_list
                elif side in self.active_limit_orders_map.get(sym_upper_tracked, {}):
                    del self.active_limit_orders_map[sym_upper_tracked][side]

            if not self.active_limit_orders_map.get(sym_upper_tracked):
                del self.active_limit_orders_map[sym_upper_tracked]
        
        self.open_order_queue.clear()
        temp_list_for_sorting = []
        for sym, sides_map in self.active_limit_orders_map.items():
            for side, orders_list_in_map in sides_map.items():
                for order_object in orders_list_in_map:
                    if order_object and order_object.cid and hasattr(order_object, 'placed_ts'):
                        temp_list_for_sorting.append((
                            order_object.placed_ts,
                            sym,
                            side,
                            order_object.cid
                        ))
        temp_list_for_sorting.sort(key=lambda x: x[0])
        self.open_order_queue.extend(temp_list_for_sorting)

        print(f"Reconciliation complete. Tracked open orders: {self._get_current_open_order_count()}. Queue length: {len(self.open_order_queue)}")

    def get_last_rtt_latency(self) -> float:
        """Return last REST round-trip latency in seconds."""
        return getattr(self, "last_rtt_latency", 0.0)
    
    async def cleanup_expired_and_excess_async(self):
            now = datetime.now(timezone.utc).timestamp()
            for sym, side_map in list(self.active_limit_orders_map.items()):
                for side, order_list in list(side_map.items()):
                    updated_order_list_for_side = []
                    for tracked_order in list(order_list):
                        if (now - tracked_order.placed_ts) > config.ORDER_TTL_SEC and not self._mate_exists(tracked_order):
                            await self._cancel_async(sym, tracked_order.order_id)
                        else:
                            updated_order_list_for_side.append(tracked_order)
                    self.active_limit_orders_map[sym][side] = updated_order_list_for_side

    async def _cancel_async(self, symbol: str, order_id: int):
        try:
            await self.cancel_order_api_async(symbol=symbol, order_id=order_id)
        except Exception as e:
            print(f"⚠️  Cancel failed {symbol}:{order_id} → {e}")

    def _mate_exists(self, tracked_order: "TrackedOrder") -> bool:
        opp = "SELL" if tracked_order.side == "BUY" else "BUY"
        mates = self.active_limit_orders_map.get(tracked_order.symbol, {}).get(opp, [])
        return any(m.pair_id == tracked_order.pair_id for m in mates)

    def _is_still_open(self, symbol: str, order_id: int) -> bool:
        """Cheap local check; reconcile() will make it exact."""
        for s in self.active_limit_orders_map.get(symbol, {}).values():
            if any(o.order_id == order_id for o in s):
                return True
        return False

    def _cancel(self, symbol: str, order_id: int):
        try:
            self.cancel_order_api(symbol=symbol, order_id=order_id)
        except Exception as e:
            print(f"⚠️  Cancel failed {symbol}:{order_id} → {e}")