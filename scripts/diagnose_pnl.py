"""Read-only 10-seed PnL decomposition diagnostic (spread_pnl vs drift_pnl vs fees vs 3-tick adverse selection)."""
from __future__ import annotations

import statistics
from typing import Callable, Dict, List, Sequence
import numpy as np

from src.adversaries.bots import BaseBot, MarketView, NaiveMM, build_default_adversaries
from src.agent.config import Config
from src.agent.execution import build_shielded_agent
from src.engine.lob import FillEvent, OrderType as LobOT, Side as LobSide
from src.engine.simulator import SimParams, Simulator
from src.engine.types import Action, Cancel, ExchangeParams, Fill, Order, Place, Print, Side, Snapshot, TIF

SEEDS = tuple(range(10))

class DiagnosticSpyAgent:
    """Transparent wrapper recording mid_at_fill, quoted half-spreads, and 3-tick post-fill mid moves."""

    def __init__(self, inner, owner_id: int = 0) -> None:
        self.inner = inner
        self.owner_id = owner_id
        self.mid_history: Dict[int, float] = {}
        self.fill_records: List[tuple[int, int, int, int]] = []  # (tick, side_int, fill_px, qty)
        self.half_spreads: List[float] = []

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
        if snap.bid_px and snap.ask_px:
            self.mid_history[snap.tick] = 0.5 * (snap.bid_px[0] + snap.ask_px[0])
        elif self.mid_history:
            self.mid_history[snap.tick] = self.mid_history[max(self.mid_history.keys())]
        else:
            self.mid_history[snap.tick] = 10_000.0

        for f in own_fills:
            if f.buyer_id == self.owner_id:
                self.fill_records.append((f.tick, 1, f.price, f.qty))
            if f.seller_id == self.owner_id:
                self.fill_records.append((f.tick, -1, f.price, f.qty))

        actions = list(self.inner.on_tick(snap, own_fills, public_prints))
        bids = [a.order.price for a in actions if isinstance(a, Place) and a.order.side is Side.BID and a.order.tif is TIF.GTC]
        asks = [a.order.price for a in actions if isinstance(a, Place) and a.order.side is Side.ASK and a.order.tif is TIF.GTC]
        if bids and asks:
            self.half_spreads.append(0.5 * (min(asks) - max(bids)))
        return actions

    def summarize(self, mtm_pnl: float, fees_paid: float) -> dict:
        spread_pnl = 0.0
        adverse_3t = 0
        max_tick = max(self.mid_history.keys()) if self.mid_history else 0
        for tick, side_int, fill_px, qty in self.fill_records:
            mid_now = self.mid_history.get(tick, float(fill_px))
            # side_int = +1 for buy, -1 for sell
            spread_pnl += float(side_int) * (float(fill_px) - mid_now) * float(qty) * -1.0
            mid_fut = self.mid_history.get(min(max_tick, tick + 3), mid_now)
            # Adverse if mid moved against our new inventory (down after buy, up after sell)
            if side_int * (mid_fut - mid_now) < 0.0:
                adverse_3t += 1
        drift_pnl = mtm_pnl - spread_pnl + fees_paid
        avg_hs = statistics.mean(self.half_spreads) if self.half_spreads else 0.0
        return {
            "spread_pnl": spread_pnl,
            "drift_pnl": drift_pnl,
            "avg_hs": avg_hs,
            "adv_3t": adverse_3t,
        }

class NaiveBaselineAgent:
    def __init__(self, owner_id: int, exchange: ExchangeParams, id_source: Callable[[], int], rng: np.random.Generator) -> None:
        self.owner_id = owner_id
        self.exchange = exchange
        self.id_source = id_source
        self.bot = NaiveMM(agent_id=owner_id, rng=rng, half_spread_ticks=2, quote_lots=2)

    def on_tick(self, snap: Snapshot, own_fills: Sequence[Fill], public_prints: Sequence[Print]) -> Sequence[Action]:
        del public_prints
        for f in own_fills:
            lob_side = LobSide.BUY if f.aggressor_side is Side.BID else LobSide.SELL
            self.bot.on_fill(
                FillEvent(
                    tick=f.tick,
                    price=round(f.price * self.exchange.tick_size, 10),
                    qty=float(f.qty),
                    aggressor_side=lob_side,
                    aggressor_order_id=f.aggressor_order_id,
                    resting_order_id=f.resting_order_id,
                    buyer_id=f.buyer_id,
                    seller_id=f.seller_id,
                )
            )
        best_bid = round(snap.bid_px[0] * self.exchange.tick_size, 10) if snap.bid_px else 0.0
        best_ask = round(snap.ask_px[0] * self.exchange.tick_size, 10) if snap.ask_px else 0.0
        fv = 0.5 * (best_bid + best_ask) if (best_bid > 0 and best_ask > 0) else (best_bid or best_ask or 100.0)
        view = MarketView(
            tick=snap.tick,
            total_ticks=self.exchange.horizon_ticks,
            tick_size=self.exchange.tick_size,
            lot_size=float(self.exchange.lot_size),
            q_max=float(self.exchange.q_max),
            fair_value=fv,
            best_bid=best_bid,
            best_ask=best_ask,
            bid_depth=float(snap.bid_qty[0]) if snap.bid_qty else 0.0,
            ask_depth=float(snap.ask_qty[0]) if snap.ask_qty else 0.0,
        )
        actions: List[Action] = []
        for act in self.bot.act(view):
            if act.kind == "cancel":
                actions.append(Cancel(act.target_order_id))
            else:
                oid = self.id_source()
                side = Side.BID if act.side is LobSide.BUY else Side.ASK
                tif = TIF.GTC if act.order_type is LobOT.GTC else TIF.IOC
                px_ticks = int(round(act.price / self.exchange.tick_size))
                qty_lots = int(round(act.qty))
                if act.order_type is LobOT.GTC:
                    self.bot.register_resting(oid, act.side, act.price, act.qty)
                actions.append(Place(Order(oid, side, px_ticks, qty_lots, tif, snap.tick)))
        return actions

def main() -> None:
    ex = ExchangeParams(0.01, 0.1, 40, 1, 400, 5)
    sp = SimParams(initial_fv_ticks=10_000, vol_ticks=0.8, jump_prob=0.04, jump_std_ticks=5.0)
    cfg = Config()

    print("=== SHIELDED AGENT (CP5b) 10-SEED DECOMPOSITION ===")
    print(f"{'Seed':>4} | {'MtM':>8} | {'Spread':>8} | {'Drift':>8} | {'Fees':>6} | {'Fills':>5} | {'Msgs':>5} | {'Rej':>4} | {'OTR':>5} | {'AvgHS':>5} | {'Adv3T':>5}")
    for seed in SEEDS:
        spy_holder = {}
        def make_agent(e, ids, rng):
            ag = build_shielded_agent(e, ids, rng, owner_id=0, config=cfg)
            spy = DiagnosticSpyAgent(ag, owner_id=0)
            spy_holder["spy"] = spy
            return spy
        m = Simulator(ex, sp, seed=seed, agent_factory=make_agent).run()
        d = spy_holder["spy"].summarize(m.agent_mtm_pnl_ticks, m.agent_fees_ticks)
        print(
            f"{seed:>4} | {m.agent_mtm_pnl_ticks:>8.1f} | {d['spread_pnl']:>8.1f} | {d['drift_pnl']:>8.1f} | "
            f"{m.agent_fees_ticks:>6.1f} | {m.agent_fills:>5d} | {m.agent_messages:>5d} | "
            f"{m.rejected_actions:>4d} | {m.agent_otr:>5.2f} | {d['avg_hs']:>5.1f} | {d['adv_3t']:>5d}"
        )

    print("\n=== NAIVEMM BASELINE 10-SEED DECOMPOSITION ===")
    print(f"{'Seed':>4} | {'MtM':>8} | {'Spread':>8} | {'Drift':>8} | {'Fees':>6} | {'Fills':>5} | {'Msgs':>5} | {'Rej':>4} | {'OTR':>5} | {'AvgHS':>5} | {'Adv3T':>5}")
    for seed in SEEDS:
        spy_holder = {}
        naive_rng = np.random.default_rng(seed)
        c_seeds = naive_rng.integers(0, 2**31 - 1, size=4)
        bots = [b for b in build_default_adversaries(np.random.default_rng(int(c_seeds[2])), ex.horizon_ticks) if b.agent_id != 1]
        def make_naive(e, ids, rng):
            ag = NaiveBaselineAgent(0, e, ids, rng)
            spy = DiagnosticSpyAgent(ag, owner_id=0)
            spy_holder["spy"] = spy
            return spy
        m = Simulator(ex, sp, seed=seed, agent_factory=make_naive, bots=bots).run()
        d = spy_holder["spy"].summarize(m.agent_mtm_pnl_ticks, m.agent_fees_ticks)
        print(
            f"{seed:>4} | {m.agent_mtm_pnl_ticks:>8.1f} | {d['spread_pnl']:>8.1f} | {d['drift_pnl']:>8.1f} | "
            f"{m.agent_fees_ticks:>6.1f} | {m.agent_fills:>5d} | {m.agent_messages:>5d} | "
            f"{m.rejected_actions:>4d} | {m.agent_otr:>5.2f} | {d['avg_hs']:>5.1f} | {d['adv_3t']:>5d}"
        )

if __name__ == "__main__":
    main()
