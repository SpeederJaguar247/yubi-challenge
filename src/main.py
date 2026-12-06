"""
src/main.py -- End-to-end benchmark & 10-seed plateau sweep runner (CP6).

Executes:
  1. Paired 10-seed head-to-head benchmark comparing ShieldedAgent (our strategy)
     against NaiveMM on identical random seeds and adversarial lineups.
  2. Multi-seed plateau sensitivity sweep across (gamma_base, beta_ladder, z_whale).
  3. Hot-path latency percentile benchmark (p50 / p95 / p99 in microseconds).
"""
from __future__ import annotations

from dataclasses import replace
import statistics
import time
from typing import Callable, List, Sequence
import numpy as np

from src.adversaries.bots import BaseBot, MarketView, NaiveMM, build_default_adversaries
from src.agent.config import Config
from src.agent.execution import build_shielded_agent
from src.engine.lob import FillEvent, OrderType as LobOT, Side as LobSide
from src.engine.simulator import RunMetrics, SimParams, Simulator
from src.engine.types import Action, Cancel, ExchangeParams, Fill, Order, Place, Print, Side, Snapshot, TIF
from src.telemetry import TelemetryRing

SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)

class NaiveBaselineWrapper:
    """Adapts NaiveMM (agent_id=0) to the Agent protocol for paired baseline runs."""

    def __init__(
        self,
        owner_id: int,
        exchange: ExchangeParams,
        id_source: Callable[[], int],
        rng: np.random.Generator,
    ) -> None:
        self.owner_id = owner_id
        self.exchange = exchange
        self.id_source = id_source
        self.bot = NaiveMM(agent_id=owner_id, rng=rng, half_spread_ticks=2, quote_lots=2)

    def on_tick(
        self,
        snap: Snapshot,
        own_fills: Sequence[Fill],
        public_prints: Sequence[Print],
    ) -> Sequence[Action]:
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
        bid_dep = float(snap.bid_qty[0]) if snap.bid_qty else 0.0
        ask_dep = float(snap.ask_qty[0]) if snap.ask_qty else 0.0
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
            bid_depth=bid_dep,
            ask_depth=ask_dep,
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

def _run_paired_seed(
    exchange: ExchangeParams,
    sim_params: SimParams,
    seed: int,
    config: Config,
) -> tuple[RunMetrics, RunMetrics, List[float]]:
    tick_latencies_us: List[float] = []
    ring = TelemetryRing(capacity=config.ring_capacity)

    def make_our_agent(e: ExchangeParams, ids: Callable[[], int], rng: np.random.Generator):
        shielded = build_shielded_agent(e, ids, rng, owner_id=0, config=config, telemetry=ring)

        class TimedWrapper:
            owner_id = 0

            def on_tick(self, snap: Snapshot, own_fills: Sequence[Fill], public_prints: Sequence[Print]):
                t0 = time.perf_counter_ns()
                out = shielded.on_tick(snap, own_fills, public_prints)
                t1 = time.perf_counter_ns()
                tick_latencies_us.append((t1 - t0) / 1_000.0)
                return out

        return TimedWrapper()

    our_metrics = Simulator(exchange, sim_params, seed=seed, agent_factory=make_our_agent).run()
    ring.close()

    naive_rng = np.random.default_rng(seed)
    c_seeds = naive_rng.integers(0, 2**31 - 1, size=4)
    all_bots = list(build_default_adversaries(np.random.default_rng(int(c_seeds[2])), exchange.horizon_ticks))
    non_naive_bots: List[BaseBot] = [b for b in all_bots if b.agent_id != 1]

    naive_metrics = Simulator(
        exchange,
        sim_params,
        seed=seed,
        agent_factory=lambda e, ids, rng: NaiveBaselineWrapper(0, e, ids, rng),
        bots=non_naive_bots,
    ).run()

    return our_metrics, naive_metrics, tick_latencies_us

def run_benchmark() -> None:
    exchange = ExchangeParams(
        tick_size=0.01,
        fee_ticks=0.10,
        q_max=40,
        lot_size=1,
        horizon_ticks=400,
        book_depth=5,
    )
    sim_params = SimParams(
        initial_fv_ticks=10_000,
        vol_ticks=0.8,
        jump_prob=0.04,
        jump_std_ticks=5.0,
    )
    config = Config()

    our_pnls: List[float] = []
    naive_pnls: List[float] = []
    total_breaches = 0
    all_latencies: List[float] = []
    otrs: List[float] = []

    print("=" * 74)
    print("YUBI CHALLENGE PS3 -- PAIRED 10-SEED ADVERSARIAL BENCHMARK")
    print("=" * 74)
    print(f"{'Seed':>6} | {'Our MtM (ticks)':>16} | {'Naive MtM (ticks)':>18} | {'Our Inv':>7} | {'OTR':>6} | {'Breaches':>8}")
    print("-" * 74)

    for seed in SEEDS:
        our_m, naive_m, lats = _run_paired_seed(exchange, sim_params, seed, config)
        our_pnls.append(our_m.agent_mtm_pnl_ticks)
        naive_pnls.append(naive_m.agent_mtm_pnl_ticks)
        total_breaches += our_m.agent_breaches
        all_latencies.extend(lats)
        otrs.append(our_m.agent_otr)
        print(
            f"{seed:>6} | {our_m.agent_mtm_pnl_ticks:>16.2f} | {naive_m.agent_mtm_pnl_ticks:>18.2f} | "
            f"{our_m.agent_inventory:>7d} | {our_m.agent_otr:>6.2f} | {our_m.agent_breaches:>8d}"
        )

    our_med = statistics.median(our_pnls)
    naive_med = statistics.median(naive_pnls)
    our_mean = statistics.mean(our_pnls)
    our_std = statistics.stdev(our_pnls) if len(our_pnls) > 1 else 1.0
    sharpe_proxy = our_mean / max(1e-6, our_std)

    sorted_lats = sorted(all_latencies)
    p50 = sorted_lats[int(0.50 * len(sorted_lats))]
    p95 = sorted_lats[int(0.95 * len(sorted_lats))]
    p99 = sorted_lats[int(0.99 * len(sorted_lats))]

    print("-" * 74)
    print(f"Median MtM PnL (Ours vs Naive): {our_med:+.2f} ticks  vs  {naive_med:+.2f} ticks")
    print(f"Cross-Seed Sharpe Proxy:        {sharpe_proxy:.2f}")
    print(f"Median OTR (Msgs/Fill):         {statistics.median(otrs):.2f}")
    print(f"Total Invariant Breaches:       {total_breaches} (MUST BE 0)")
    print(f"Hot-Path Latency (p50/p95/p99): {p50:.1f} us / {p95:.1f} us / {p99:.1f} us")
    print("=" * 74)

    print("\nPLATEAU SENSITIVITY SWEEP (gamma_base, beta_ladder, z_whale)")
    sweep_seeds = SEEDS[:5]
    candidates = [
        (0.04, 1.2, 2.2),
        (0.08, 1.5, 2.5),
        (0.12, 1.8, 2.8),
    ]
    for g_val, b_val, z_val in candidates:
        cfg_s = replace(config, gamma_base=g_val, beta_ladder=b_val, z_whale=z_val, z_spike=z_val)
        pnls_s = []
        breaches_s = 0
        for s in sweep_seeds:
            om, _, _ = _run_paired_seed(exchange, sim_params, s, cfg_s)
            pnls_s.append(om.agent_mtm_pnl_ticks)
            breaches_s += om.agent_breaches
        print(
            f"  (gamma={g_val:.2f}, beta={b_val:.1f}, Z={z_val:.1f}) -> "
            f"Median PnL: {statistics.median(pnls_s):+.2f} ticks | Breaches: {breaches_s}"
        )

if __name__ == "__main__":
    run_benchmark()
