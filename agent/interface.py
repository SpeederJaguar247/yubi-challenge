## FillEvent fields
tick, price, qty, aggressor_side, aggressor_order_id, resting_order_id, buyer_id, seller_id

## TradePrint (market data feed for CP4 signals.py)
tick, price, qty, aggressor_side, buyer_id, seller_id
Drained by the simulator each tick via book.drain_trade_prints(); each partial
fill is its own print. Filter out prints where buyer_id==0 or seller_id==0
(agent_id 0 = our MM) BEFORE the LRU/microprice/markout pipeline.

## LimitOrderBook API (CP1, FROZEN)
- LimitOrderBook(tick_size: float)          # tick_size injected, never hardcoded
- submit(order) -> list[FillEvent]          # price-time priority, partial fills, cancel-newest STP
- cancel(order_id) -> bool
- reduce(order_id, new_qty) -> bool         # strictly smaller positive qty, keeps FIFO priority
- top_of_book() -> (best_bid, best_ask, bid_depth, ask_depth)  # 0.0 if empty
- depth(n_levels) -> (bid_px, bid_qty, ask_px, ask_qty)        # tuples, best first
- drain_trade_prints() -> list[TradePrint]
