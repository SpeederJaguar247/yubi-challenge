import numpy as np

from src.adversaries.bots import (LatencyArb, MarketView, NaiveMM, NoiseTrader, PennyJumper,
                                  SleeperWhale, build_default_adversaries)
from src.engine.lob import LimitOrderBook, Order, OrderType, Side

def _view(tick=10, fv=100.0, bid=99.0, ask=101.0):
    return MarketView(tick, 200, 0.5, 1.0, 50.0, fv, bid, ask, 5.0, 5.0)

def test_naive_mm_quotes_symmetrically():
    bot = NaiveMM(agent_id=1, rng=np.random.default_rng(1), half_spread_ticks=2, quote_lots=2)
    a = bot.act(_view(fv=100.0))
    assert len(a) == 2
    assert a[0].side is Side.BUY and a[0].price == 99.0 and a[0].qty == 2.0
    assert a[1].side is Side.SELL and a[1].price == 101.0 and a[1].qty == 2.0

def test_penny_jumper_undercuts_by_one_tick():
    bot = PennyJumper(agent_id=3, rng=np.random.default_rng(2), min_edge_ticks=1)
    a = bot.act(_view(fv=100.0, bid=98.0, ask=102.0))
    assert [(x.side, x.price) for x in a] == [(Side.BUY, 98.5), (Side.SELL, 101.5)]

def test_sleeper_whale_fires_once_at_trigger_tick():
    bot = SleeperWhale(agent_id=4, rng=np.random.default_rng(3), trigger_tick=50, dump_lots=15)
    assert bot.act(_view(tick=49)) == []
    burst = bot.act(_view(tick=50, bid=99.0))
    assert len(burst) == 1 and burst[0].order_type is OrderType.IOC and burst[0].qty == 15.0
    assert bot.act(_view(tick=51)) == []

def test_latency_arb_snipes_stale_ask_and_bid():
    bot = LatencyArb(agent_id=5, rng=np.random.default_rng(4), snipe_lots=3, min_mispricing_ticks=1)
    b = bot.act(_view(fv=102.0, bid=99.0, ask=101.0))
    assert len(b) == 1 and b[0].side is Side.BUY and b[0].price == 101.0
    s = bot.act(_view(fv=98.0, bid=99.0, ask=101.0))
    assert len(s) == 1 and s[0].side is Side.SELL and s[0].price == 99.0

def test_bots_integrate_cleanly_with_lob_and_are_deterministic():
    def run_once():
        rng = np.random.default_rng(123)
        lob = LimitOrderBook(0.5)
        bots = build_default_adversaries(rng, total_ticks=80)
        oid, trace = 1, []
        for t in range(80):
            bid, ask, b_dep, a_dep = lob.top_of_book()
            fv = 100.0 + 0.5 * np.sin(t / 5.0)
            v = MarketView(t, 80, 0.5, 1.0, 50.0, fv, bid, ask, b_dep, a_dep)
            for b in bots:
                for act in b.act(v):
                    if act.kind == "cancel":
                        lob.cancel(act.target_order_id)
                    else:
                        fills = lob.submit(Order(oid, b.agent_id, act.side, act.order_type,
                                                 act.price, act.qty, t))
                        for f in fills:
                            for p in bots:
                                p.on_fill(f)
                        if act.order_type is OrderType.GTC:
                            b.register_resting(oid, act.side, act.price, act.qty)
                        oid += 1
            trace.append(lob.top_of_book())
        return trace
    assert run_once() == run_once()
