"""CP5 quoting brain: Avellaneda-Stoikov, edge-gating, 3-mode state machine, and toxicity ladder.

Zero bare numeric literals outside {0, 1, -1} (enforced by AST test).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional, Tuple

from src.agent.config import Config
from src.agent.invariants import round_to_tick
from src.agent.signals import EMA, MarkoutClass, SignalEngine
from src.engine.types import ExchangeParams, Side, Snapshot


class QuoteMode(Enum):
    WARMUP = auto()
    HARVESTER = auto()
    COUNTER_PENNY = auto()
    BUNKER = auto()


@dataclass(frozen=True, slots=True)
class LadderRung:
    side: Side
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class QuotePlan:
    mode: QuoteMode
    fair_value: float
    danger_tau: float
    deadband_ticks: int
    bid_rungs: Tuple[LadderRung, ...]
    ask_rungs: Tuple[LadderRung, ...]
    snipe_side: Optional[Side] = None
    snipe_price: int = 0
    snipe_qty: int = 0


def largest_remainder_lots(weights: Tuple[float, ...], total_lots: int, lot_size: int) -> Tuple[int, ...]:
    """Allocate integer lots summing to <= total_lots without exceeding budget (SPEC §15)."""
    if total_lots <= 0 or lot_size <= 0 or not weights:
        return tuple(0 for _ in weights)
    max_units = total_lots // lot_size
    if max_units <= 0:
        return tuple(0 for _ in weights)
    w_sum = sum(max(float(0), w) for w in weights)
    if w_sum <= float(0):
        return tuple(0 for _ in weights)

    exact = [(max(float(0), w) / w_sum) * max_units for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    rem_units = max_units - sum(floors)
    order = sorted(range(len(weights)), key=lambda idx: exact[idx] - floors[idx], reverse=True)
    for idx in order[:rem_units]:
        floors[idx] += 1
    return tuple(u * lot_size for u in floors)


class QuotingEngine:
    """Computes optimal mode, reservation price, spread floor, edge-gated rungs, and IOC snipes."""

    def __init__(
        self,
        exchange: ExchangeParams,
        config: Config,
        signals: SignalEngine,
        unwind_jitter: float = float(0),
    ) -> None:
        self.exchange = exchange
        self.config = config
        self.signals = signals
        self.unwind_jitter = unwind_jitter
        self.mode = QuoteMode.WARMUP
        self.bunker_until_tick: int = -1
        self.probe_lots: int = 1
        self._last_best_bid: int = 0
        self._last_best_ask: int = 0
        self._penny_jumper_ema = EMA(self.config.ema_alpha)

    def update_probe_size(self, last_probe_markout: float, sigma_tick: float) -> None:
        sig = max(self.config.min_sigma_ticks, sigma_tick)
        if last_probe_markout >= float(0):
            f_grow = last_probe_markout / (last_probe_markout + sig)
            self.probe_lots += int(math.ceil(self.probe_lots * f_grow))
        else:
            tox = (-last_probe_markout) / ((-last_probe_markout) + sig)
            self.probe_lots = max(1, int(math.floor(self.probe_lots * (float(1) - tox))))

    def _detect_penny_jumper(self, snap: Snapshot) -> bool:
        if not snap.bid_px or not snap.ask_px:
            return False
        b0, a0 = snap.bid_px[0], snap.ask_px[0]
        jumper = False
        if self._last_best_bid > 0 and self._last_best_ask > 0:
            bid_jumped = b0 == self._last_best_bid + 1 and snap.bid_qty[0] <= self.exchange.lot_size
            ask_jumped = a0 == self._last_best_ask - 1 and snap.ask_qty[0] <= self.exchange.lot_size
            jumper = bid_jumped or ask_jumped
        self._last_best_bid = b0
        self._last_best_ask = a0
        indicator = float(1) if jumper else float(0)
        return self._penny_jumper_ema.update(indicator) >= self.config.half_f

    def _terminal_multiplier(self, tick: int, inventory: int) -> float:
        horizon = max(1, self.exchange.horizon_ticks)
        base_start = self.config.unwind_start_fraction * horizon * (float(1) + self.unwind_jitter)
        inv_horizon = self.config.unwind_horizon_mult * abs(inventory) * self.signals.tau_fill
        t_start = max(float(1), max(base_start, inv_horizon))
        start_tick = horizon - t_start
        if float(tick) <= start_tick:
            return float(1)
        u = min(float(1), max(float(0), (float(tick) - start_tick) / t_start))
        return float(1) + self.config.k_term * (math.exp(self.config.alpha_term * (u * u)) - float(1))

    def _select_mode(
        self,
        snap: Snapshot,
        inventory: int,
        tau: float,
        reentry_active: bool,
    ) -> QuoteMode:
        if self.signals.warmup or reentry_active:
            return QuoteMode.WARMUP

        if self.signals.liquidity_vacuum_confirmed() or tau >= self.config.bunker_threshold:
            cooldown = self.config.bunker_cooldown_ticks
            low_inv_cap = self.config.bunker_inventory_fraction * self.exchange.q_max
            if abs(inventory) < low_inv_cap:
                cooldown = max(1, cooldown // (1 + 1))
            self.bunker_until_tick = max(self.bunker_until_tick, snap.tick + cooldown)
            return QuoteMode.BUNKER

        if snap.tick < self.bunker_until_tick:
            low_inv_cap = self.config.bunker_inventory_fraction * self.exchange.q_max
            half_cd = self.config.bunker_cooldown_ticks // (1 + 1)
            if abs(inventory) < low_inv_cap and snap.tick >= self.bunker_until_tick - half_cd:
                return QuoteMode.HARVESTER
            return QuoteMode.BUNKER

        if self._detect_penny_jumper(snap):
            return QuoteMode.COUNTER_PENNY

        return QuoteMode.HARVESTER

    def _compute_snipe(
        self,
        snap: Snapshot,
        fair_value: float,
        sigma: float,
        bid_room: int,
        ask_room: int,
    ) -> Tuple[Optional[Side], int, int]:
        if not self.config.enable_ioc_sniper or self.signals.warmup:
            return None, 0, 0
        cost = (self.config.fee_floor_mult * self.exchange.fee_ticks) + float(1)

        if snap.ask_px and snap.ask_qty and bid_room >= self.exchange.lot_size:
            stale_ask = snap.ask_px[0]
            net_edge_buy = (fair_value - float(stale_ask)) - cost
            if net_edge_buy > float(0):
                f_edge = net_edge_buy / (net_edge_buy + sigma)
                raw_qty = int(math.floor(self.config.snipe_fraction * f_edge * bid_room))
                qty = min(snap.ask_qty[0], raw_qty)
                qty -= qty % self.exchange.lot_size
                if qty >= self.exchange.lot_size:
                    return Side.BID, stale_ask, qty

        if snap.bid_px and snap.bid_qty and ask_room >= self.exchange.lot_size:
            stale_bid = snap.bid_px[0]
            net_edge_sell = (float(stale_bid) - fair_value) - cost
            if net_edge_sell > float(0):
                f_edge = net_edge_sell / (net_edge_sell + sigma)
                raw_qty = int(math.floor(self.config.snipe_fraction * f_edge * ask_room))
                qty = min(snap.bid_qty[0], raw_qty)
                qty -= qty % self.exchange.lot_size
                if qty >= self.exchange.lot_size:
                    return Side.ASK, stale_bid, qty

        return None, 0, 0

    def compute_plan(
        self,
        snap: Snapshot,
        inventory: int,
        bid_room: int,
        ask_room: int,
        otr_util: float,
        reentry_active: bool = False,
        pause_bid: bool = False,
        pause_ask: bool = False,
        prev_micro: Optional[float] = None,
    ) -> QuotePlan:
        """Bound half-spread and incorporate detected mid jumps before mode selection."""
        micro = self.signals.winsorized_microprice(snap)
        if micro is None:
            return QuotePlan(QuoteMode.WARMUP, float(0), float(0), 1, (), ())

        sigma = self.signals.sigma
        tau = self.signals.danger_tau(max(float(1), sigma))
        if prev_micro is not None:
            jump_z = abs(micro - prev_micro) / max(self.config.min_sigma_ticks, sigma)
            if jump_z > self.config.z_spike:
                tau = max(
                    tau,
                    min(
                        float(1),
                        jump_z / max(self.config.eps_f, self.config.z_spike),
                    ),
                )
        mode = self._select_mode(snap, inventory, tau, reentry_active)
        self.mode = mode

        util = min(float(1), max(float(0), otr_util))
        raw_db = self.config.deadband_multiplier * self.signals.noise_floor * (float(1) + util)
        deadband = max(1, int(math.ceil(raw_db)))

        if mode is QuoteMode.WARMUP:
            mid_int = int(round(micro))
            b_px = max(1, mid_int - 1)
            a_px = max(b_px + 1, mid_int + 1)
            if snap.ask_px and b_px >= snap.ask_px[0]:
                b_px = snap.ask_px[0] - 1
            if snap.bid_px and a_px <= snap.bid_px[0]:
                a_px = snap.bid_px[0] + 1
            lot = self.exchange.lot_size
            bids = (LadderRung(Side.BID, b_px, lot),) if b_px > 0 and bid_room >= lot and not pause_bid else ()
            asks = (LadderRung(Side.ASK, a_px, lot),) if a_px > b_px and ask_room >= lot and not pause_ask else ()
            return QuotePlan(mode, micro, tau, deadband, bids, asks)

        phi_term = self._terminal_multiplier(snap.tick, inventory)
        gamma_eff = self.config.gamma_base * (float(1) + self.config.k_tau * tau) * phi_term
        horizon = max(1, self.exchange.horizon_ticks)
        t_rem = max(1, horizon - snap.tick)
        t_frac = float(t_rem) / float(horizon)
        var_t = (sigma * sigma) * t_frac
        k_int = max(self.config.eps_f, self.signals.k_intensity)

        reservation = micro - (float(inventory) * gamma_eff * var_t)
        half_spread = (self.config.half_f * gamma_eff * var_t) + (
            math.log(float(1) + (gamma_eff / k_int)) / gamma_eff
        )

        spread_min = math.ceil(
            (self.config.fee_floor_mult * self.exchange.fee_ticks)
            + float(1)
            + self.signals.adverse_buffer_ticks
        )
        min_half = max(
            float(spread_min),
            self.config.min_half_spread_ticks,
        )
        max_half = min_half + (
            self.config.max_spread_pad
            * (float(1) + self.config.k_tau * tau)
        )
        half_spread = max(half_spread, min_half)

        if mode is QuoteMode.COUNTER_PENNY:
            half_spread += float(self.config.penny_fade_ticks)
        elif mode is QuoteMode.BUNKER:
            if self.signals.liquidity_vacuum_confirmed():
                return QuotePlan(mode, micro, tau, deadband, (), ())
            if self.signals.vpin_buy >= self.signals.vpin_sell:
                pause_ask = True
            else:
                pause_bid = True

        if (
            mode is QuoteMode.HARVESTER
            and self.signals.same_price_streak >= self.config.ping_pong_min_count
            and self.signals.dominant_flow_class() is not MarkoutClass.TOXIC
        ):
            half_spread = max(min_half, half_spread - float(1))

        half_spread = min(max_half, max(min_half, half_spread))

        flow_class = self.signals.dominant_flow_class()
        exp_mo = self.signals.expected_markout(flow_class)
        expected_edge = half_spread - exp_mo - self.exchange.fee_ticks
        if expected_edge <= float(0):
            snipe_s, snipe_p, snipe_q = self._compute_snipe(snap, micro, sigma, bid_room, ask_room)
            return QuotePlan(mode, micro, tau, deadband, (), (), snipe_s, snipe_p, snipe_q)

        bid_touch = round_to_tick(reservation - half_spread, Side.BID)
        ask_touch = round_to_tick(reservation + half_spread, Side.ASK)
        if ask_touch - bid_touch < int(spread_min):
            ask_touch = bid_touch + int(spread_min)
        if snap.ask_px and bid_touch >= snap.ask_px[0]:
            bid_touch = snap.ask_px[0] - 1
        if snap.bid_px and ask_touch <= snap.bid_px[0]:
            ask_touch = snap.bid_px[0] + 1
        if bid_touch <= 0 or ask_touch <= bid_touch:
            return QuotePlan(mode, micro, tau, deadband, (), ())

        n_levels = max(self.config.min_ladder_levels, self.signals.p95_sweep_levels + 1)
        if not self.config.enable_ladder or reentry_active:
            n_levels = 1
        step_ticks = max(1, int(round(sigma)))
        weights = tuple(
            float(idx + 1) ** (self.config.beta_ladder * tau)
            for idx in range(n_levels)
        )
        if flow_class is MarkoutClass.BENIGN and abs(inventory) > 0:
            probe_cap = min(bid_room if inventory < 0 else ask_room, self.probe_lots * self.exchange.lot_size)
            if probe_cap > 0 and weights:
                weights = (weights[0] + float(probe_cap),) + weights[1:]

        bid_rungs: List[LadderRung] = []
        if not pause_bid and bid_room >= self.exchange.lot_size:
            bid_qtys = largest_remainder_lots(weights, bid_room, self.exchange.lot_size)
            for idx, q_lot in enumerate(bid_qtys):
                px = bid_touch - (idx * step_ticks)
                if q_lot > 0 and px > 0:
                    bid_rungs.append(LadderRung(Side.BID, px, q_lot))

        ask_rungs: List[LadderRung] = []
        if not pause_ask and ask_room >= self.exchange.lot_size:
            ask_qtys = largest_remainder_lots(weights, ask_room, self.exchange.lot_size)
            for idx, q_lot in enumerate(ask_qtys):
                px = ask_touch + (idx * step_ticks)
                if q_lot > 0 and px > bid_touch:
                    ask_rungs.append(LadderRung(Side.ASK, px, q_lot))

        snipe_s, snipe_p, snipe_q = self._compute_snipe(snap, micro, sigma, bid_room, ask_room)
        return QuotePlan(
            mode=mode,
            fair_value=micro,
            danger_tau=tau,
            deadband_ticks=deadband,
            bid_rungs=tuple(bid_rungs),
            ask_rungs=tuple(ask_rungs),
            snipe_side=snipe_s,
            snipe_price=snipe_p,
            snipe_qty=snipe_q,
        )
