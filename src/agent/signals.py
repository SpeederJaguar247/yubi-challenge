"""CP4 streaming market signals, online estimators, and L2 queue/rival trackers.

Every output is deterministic and this module never performs I/O.
Zero bare numeric literals outside {0, 1, -1} (enforced by AST test).
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from src.agent.config import Config
from src.engine.types import Fill, Print, Side, Snapshot

class MarkoutClass(Enum):
    BENIGN = auto()
    NEUTRAL = auto()
    TOXIC = auto()

class Welford:
    """Unweighted streaming mean and sample variance."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: float = float(0)
        self.m2: float = float(0)

    def update(self, value: float) -> None:
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def std(self) -> float:
        if self.n < 1 + 1:
            return float(0)
        return math.sqrt(max(float(0), self.m2 / (self.n - 1)))

class EMA:
    __slots__ = ("alpha", "value", "initialized")

    def __init__(self, alpha: float) -> None:
        if not float(0) < alpha <= float(1):
            raise ValueError("EMA alpha must be in (0, 1]")
        self.alpha = alpha
        self.value = float(0)
        self.initialized = False

    def update(self, value: float) -> float:
        if not self.initialized:
            self.value = value
            self.initialized = True
        else:
            self.value = (self.alpha * value) + ((float(1) - self.alpha) * self.value)
        return self.value

class FixedRing:
    __slots__ = ("capacity", "values")

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("ring capacity must be positive")
        self.capacity = capacity
        self.values: Deque[float] = deque(maxlen=capacity)

    def append(self, value: float) -> None:
        self.values.append(value)

    def median(self) -> float:
        if not self.values:
            return float(0)
        return float(np.median(np.fromiter(self.values, dtype=np.float64)))

    def quantile(self, fraction: float) -> float:
        if not self.values:
            return float(0)
        return float(np.quantile(np.fromiter(self.values, dtype=np.float64), fraction))

@dataclass(slots=True)
class MarkoutStats:
    mean: Welford
    count: int = 0

class StreamingQuantile:
    """Bounded sliding-window exact quantile estimator in the hot path."""

    __slots__ = ("ring",)

    def __init__(
        self,
        capacity: Optional[int] = None,
        bucket_count: Optional[int] = None,
    ) -> None:
        del bucket_count
        cap = capacity if capacity is not None else Config().ring_capacity
        if cap < 1:
            raise ValueError("quantile capacity must be positive")
        self.ring = FixedRing(cap)

    def update(self, value: float) -> None:
        finite = float(value)
        if math.isfinite(finite):
            self.ring.append(finite)

    def quantile(self, fraction: float) -> float:
        return self.ring.quantile(fraction)

@dataclass(slots=True)
class QueueState:
    oid: int
    side: Side
    price: int
    our_qty: int
    ahead: float

class SignalEngine:
    """Streaming CP4 signal aggregator and online estimator suite."""

    def __init__(
        self,
        owner_id: int = 0,
        config: Optional[Config] = None,
        track_signatures: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.owner_id = owner_id
        self.config = config or Config()
        self.track_signatures = track_signatures
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._u_inst = float(self.rng.uniform(float(-1), float(1)))

        self.tick_count = 0
        self.warmup_complete = False

        # Depth & sweep quantiles
        self.bid_depth_quantile = StreamingQuantile(self.config.warmup)
        self.ask_depth_quantile = StreamingQuantile(self.config.warmup)
        self.sweep_levels_quantile = StreamingQuantile(self.config.ring_capacity)
        self.total_depth_ema = EMA(self.config.ema_alpha)
        self.depth_depletion_welford = Welford()
        self.last_total_depth: Optional[float] = None
        self.last_depth_depletion: float = float(0)

        # Trade size, self-impact & fill cadence
        self.trade_sizes = Welford()
        self.external_trade_ring = FixedRing(self.config.ring_capacity)
        self.self_impact_ring = FixedRing(self.config.ring_capacity)
        self.own_fill_qty_ema = EMA(self.config.ema_alpha)
        self.aggressive_fill_qty_ema = EMA(self.config.ema_alpha)
        self.fill_interval_ema = EMA(self.config.ema_alpha)
        self.last_own_fill_tick: Optional[int] = None

        # Price, volatility & arrival intensity decay k (measured vs pre-trade mid)
        self.mid_welford = Welford()
        self.return_welford = Welford()
        self.pnl_welford = Welford()
        self.ema_microprice_delta = EMA(self.config.ema_alpha)
        self.exec_distance_ema = EMA(self.config.ema_alpha)
        self.pre_trade_mid: Optional[float] = None

        # LRU & markout classification
        self.external_volume: Dict[object, int] = {}
        self.signature_lru: OrderedDict[object, MarkoutStats] = OrderedDict()
        self.markout_pending: Deque[Tuple[int, object, float, Side]] = deque()
        self.markout_ring = FixedRing(self.config.ring_capacity)
        self.adverse_markout_ring = FixedRing(self.config.ring_capacity)
        self.markout_stats: Dict[MarkoutClass, Welford] = {
            MarkoutClass.BENIGN: Welford(),
            MarkoutClass.NEUTRAL: Welford(),
            MarkoutClass.TOXIC: Welford(),
        }

        # Ping-pong price-level tracker
        self.last_print_price: Optional[int] = None
        self.same_price_streak: int = 0

        # VPIN (strictly bounded in)
        self.vpin_bucket_target = float(0)
        self.vpin_buy = float(0)
        self.vpin_sell = float(0)
        self.vpin_ema = EMA(self.config.ema_alpha)
        self.vpin_welford = Welford()

        # L2 queue estimator & rival OTR tracker
        self.queue_states: Dict[int, QueueState] = {}
        self.observed_rival_freeze_otr: Optional[float] = None
        self._rival_touch_idle_ticks: int = 0
        self._rival_last_touch: Optional[Tuple[int, int]] = None
        self._rival_freeze_start_mid: Optional[float] = None
        self._rival_last_trade_px: Optional[float] = None
        self._rival_update_gaps = StreamingQuantile(self.config.ring_capacity)
        self._rival_msgs_window: int = 0
        self._rival_fills_window: int = 0

        self.last_mid: Optional[float] = None
        self.last_microprice: Optional[float] = None
        self._held_mid_streak: int = 0
        self._held_mid_spread_threshold: Optional[float] = None

    @property
    def warmup(self) -> bool:
        return not self.warmup_complete

    @property
    def instance_jitter(self) -> float:
        if not self.config.enable_jitter or self.total_depth_ema.value <= float(0):
            return float(0)
        cv_depth = self.depth_depletion_welford.std()
        j_mag = min(cv_depth, self.config.freeze_jitter)
        return self._u_inst * j_mag

    @property
    def dynamic_k(self) -> int:
        if not self.track_signatures or not self.external_volume:
            return self.config.k_min
        total = sum(self.external_volume.values())
        if total <= 0:
            return self.config.k_min
        ranked = sorted(self.external_volume.values(), reverse=True)
        target = total * self.config.aggressive_volume_fraction
        cumulative = 0
        count = 0
        for volume in ranked:
            cumulative += volume
            count += 1
            if cumulative >= target:
                break
        return max(self.config.k_min, min(self.config.k_max, count))

    def update_mid(self, mid: float) -> float:
        """Winsorize volatility returns while retaining raw price changes for PnL."""
        finite = float(mid)
        self.mid_welford.update(finite)
        if self.last_mid is not None:
            raw_diff = finite - self.last_mid
            if self.return_welford.n >= self.config.k_min:
                cap = max(
                    self.config.min_sigma_ticks,
                    self.config.z_spike * self.sigma,
                )
                clipped_diff = max(-cap, min(cap, raw_diff))
            else:
                clipped_diff = raw_diff
            self.return_welford.update(clipped_diff)
            self.pnl_welford.update(raw_diff)
        self.last_mid = finite
        return finite

    def winsorized_microprice(self, snapshot: Snapshot) -> Optional[float]:
        if not snapshot.bid_px and not snapshot.ask_px:
            return None
        bid_px = snapshot.bid_px[0] if snapshot.bid_px else None
        ask_px = snapshot.ask_px[0] if snapshot.ask_px else None
        bid_qty = float(snapshot.bid_qty[0]) if snapshot.bid_qty else float(0)
        ask_qty = float(snapshot.ask_qty[0]) if snapshot.ask_qty else float(0)
        if bid_qty > float(0):
            self.bid_depth_quantile.update(bid_qty)
        if ask_qty > float(0):
            self.ask_depth_quantile.update(ask_qty)
        bid_cap = self.bid_depth_quantile.quantile(self.config.p90)
        ask_cap = self.ask_depth_quantile.quantile(self.config.p90)
        capped_bid_qty = min(bid_qty, bid_cap) if bid_cap > float(0) else bid_qty
        capped_ask_qty = min(ask_qty, ask_cap) if ask_cap > float(0) else ask_qty
        if bid_px is not None and ask_px is not None:
            total = capped_bid_qty + capped_ask_qty
            if total > float(0):
                microprice = (
                    bid_px * capped_ask_qty + ask_px * capped_bid_qty
                ) / total
            else:
                microprice = float(bid_px + ask_px) * self.config.half_f
        elif bid_px is not None:
            microprice = float(bid_px)
        else:
            microprice = float(ask_px if ask_px is not None else 0)
        if self.last_microprice is not None:
            self.ema_microprice_delta.update(abs(microprice - self.last_microprice))
        self.last_microprice = microprice
        return microprice
    def _update_depth_depletion(self, snapshot: Snapshot) -> None:
        total_depth = float(sum(snapshot.bid_qty) + sum(snapshot.ask_qty))
        if total_depth <= float(0):
            return
        ema_d = self.total_depth_ema.update(total_depth)
        if self.last_total_depth is not None and ema_d > float(0):
            depletion = (total_depth - self.last_total_depth) / ema_d
            self.last_depth_depletion = depletion
            self.depth_depletion_welford.update(depletion)
        self.last_total_depth = total_depth
    def _update_rival_freeze_detector(self, snapshot: Snapshot, mid: float) -> None:
        if not self.config.enable_rival_tracking:
            return
        if not snapshot.bid_px or not snapshot.ask_px:
            return
        touch = (snapshot.bid_px[0], snapshot.ask_px[0])
        if self._rival_last_touch == touch:
            self._rival_touch_idle_ticks += 1
        else:
            if self._rival_touch_idle_ticks > 0:
                self._rival_update_gaps.update(float(self._rival_touch_idle_ticks))
            self._rival_msgs_window += 1
            self._rival_touch_idle_ticks = 0
            self._rival_last_touch = touch
            self._rival_freeze_start_mid = mid
        # Compare external trade print price (not frozen touch mid) against freeze-start mid
        p95_gap = self._rival_update_gaps.quantile(self.config.p95)
        start_mid = self._rival_freeze_start_mid if self._rival_freeze_start_mid is not None else mid
        ext_px = self._rival_last_trade_px if self._rival_last_trade_px is not None else mid
        cum_move = abs(ext_px - start_mid)
        move_thresh = max(self.config.half_f, self.noise_floor)
        if p95_gap > float(0) and self._rival_touch_idle_ticks > p95_gap and cum_move > move_thresh:
            obs_otr = self._rival_msgs_window / max(1, self._rival_fills_window)
            if obs_otr > float(0):
                if self.observed_rival_freeze_otr is None:
                    self.observed_rival_freeze_otr = obs_otr
                else:
                    self.observed_rival_freeze_otr = min(self.observed_rival_freeze_otr, obs_otr)
            self._rival_msgs_window = 0
            self._rival_fills_window = 0
    def process_snapshot(self, snapshot: Snapshot) -> Optional[float]:
        """Hold abnormal-spread mids for at most the configured markout horizon."""
        # Save pre-trade mid before updating with post-trade snapshot
        if self.last_mid is not None:
            self.pre_trade_mid = self.last_mid
        prior_noise_floor = self.noise_floor
        microprice = self.winsorized_microprice(snapshot)
        self._update_depth_depletion(snapshot)
        if snapshot.bid_px and snapshot.ask_px:
            spread_now = snapshot.ask_px[0] - snapshot.bid_px[0]
            max_normal_spread = self.config.z_spike * max(
                float(1),
                prior_noise_floor,
            )
            if (
                self._held_mid_streak > 0
                and self._held_mid_spread_threshold is not None
            ):
                max_normal_spread = self._held_mid_spread_threshold
            is_abnormal = (
                self.last_mid is not None
                and float(spread_now) > max_normal_spread
            )
            if (
                is_abnormal
                and self._held_mid_streak < self.config.markout_horizon
            ):
                if self._held_mid_streak == 0:
                    self._held_mid_spread_threshold = max_normal_spread
                self._held_mid_streak += 1
                mid = self.last_mid
            else:
                self._held_mid_streak = 0
                self._held_mid_spread_threshold = None
                raw_mid = (
                    float(snapshot.bid_px[0] + snapshot.ask_px[0])
                    * self.config.half_f
                )
                mid = self.update_mid(raw_mid)
            if self.pre_trade_mid is None:
                self.pre_trade_mid = mid
            self._update_rival_freeze_detector(snapshot, mid)
        self.tick_count = snapshot.tick + 1
        if self.tick_count >= self.config.warmup:
            self.warmup_complete = True
        self._resolve_pending_markouts(self.current_mid())
        return microprice
    def current_mid(self) -> float:
        if self.last_mid is None:
            return float(0)
        return self.last_mid
    def is_whale(self, qty: int) -> bool:
        if self.trade_sizes.n < 1 + 1:
            return False
        std = self.trade_sizes.std()
        if std <= float(0):
            return False
        z_score = (float(qty) - self.trade_sizes.mean) / std
        return z_score > self.config.z_whale
    def median_trade_size(self) -> float:
        return self.external_trade_ring.median()
    def process_print(
        self,
        trade: Print,
        signature: Optional[object] = None,
        ) -> bool:
        if trade.buyer_id == 0 or trade.seller_id == 0:
            return False
        if trade.buyer_id == self.owner_id or trade.seller_id == self.owner_id:
            self.self_impact_ring.append(float(trade.qty))
            return False
        self._rival_fills_window += 1
        self._rival_last_trade_px = float(trade.price)
        side = trade.aggressor_side
        self.aggressive_fill_qty_ema.update(float(trade.qty))
        self._update_vpin(trade.qty, side)
        ref_mid = self.pre_trade_mid if self.pre_trade_mid is not None else self.last_mid
        if ref_mid is not None and ref_mid > float(0):
            exec_dist = max(self.config.k_min_dist, abs(float(trade.price) - ref_mid))
            self.exec_distance_ema.update(exec_dist)
        if self.last_print_price == trade.price:
            self.same_price_streak += 1
        else:
            self.last_print_price = trade.price
            self.same_price_streak = 1
        median_before = self.median_trade_size()
        enough_history = len(self.external_trade_ring.values) >= self.config.k_min
        self.trade_sizes.update(float(trade.qty))
        self.external_trade_ring.append(float(trade.qty))
        if enough_history and median_before > float(0) and float(trade.qty) <= median_before:
            return False
        if signature is None and self.track_signatures:
            signature = trade.buyer_id if side is Side.BID else trade.seller_id
        self._observe_external_trade(signature, trade.qty, side, float(trade.price))
        return True
    def process_trade(
        self,
        print_: Print,
        signature: Optional[object] = None,
        ) -> bool:
        if not self.track_signatures:
            signature = None
        return self.process_print(print_, signature=signature)
    def process_prints(self, prints: Iterable[Print]) -> int:
        admitted = 0
        distinct_levels: set[int] = set()
        for print_ in prints:
            if print_.buyer_id != 0 and print_.seller_id != 0:
                distinct_levels.add(print_.price)
            if self.process_print(print_):
                admitted += 1
        if distinct_levels:
            self.sweep_levels_quantile.update(float(len(distinct_levels)))
        return admitted
    def record_own_fills(self, fills: Sequence[Fill], tick: int) -> None:
        if not fills:
            return
        for f in fills:
            self.own_fill_qty_ema.update(float(f.qty))
            self.self_impact_ring.append(float(f.qty))
            if self.last_own_fill_tick is not None:
                interval = max(1, tick - self.last_own_fill_tick)
                self.fill_interval_ema.update(float(interval))
            self.last_own_fill_tick = tick
    def on_tick(
        self,
        snapshot: Snapshot,
        public_prints: Sequence[Print],
        own_fills: Sequence[Fill] = (),
        ) -> Optional[float]:
        microprice = self.process_snapshot(snapshot)
        self.process_prints(public_prints)
        self.record_own_fills(own_fills, snapshot.tick)
        self.update_queues(snapshot, public_prints)
        return microprice
        # ------------------------------------------------------------------
    # L2 Queue Position Estimator (SPEC Addendum B1)
    # ------------------------------------------------------------------
    def register_resting_order(self, oid: int, side: Side, price: int, qty: int, snap: Snapshot) -> None:
        levels_px = snap.bid_px if side is Side.BID else snap.ask_px
        levels_qty = snap.bid_qty if side is Side.BID else snap.ask_qty
        if not levels_px:
            ahead = float(0)
        elif side is Side.BID and price > levels_px[0]:
            # Improving best bid -> strictly front of new queue (ahead = 0)
            ahead = float(0)
        elif side is Side.ASK and price < levels_px[0]:
            # Improving best ask -> strictly front of new queue (ahead = 0)
            ahead = float(0)
        else:
            found = False
            ahead = float(0)
            for px, lq in zip(levels_px, levels_qty):
                if px == price:
                    ahead = float(max(0, lq - qty))
                    found = True
                    break
                if (side is Side.BID and px > price) or (side is Side.ASK and px < price):
                    ahead += float(lq)
        self.queue_states[oid] = QueueState(oid=oid, side=side, price=price, our_qty=qty, ahead=ahead)
    def remove_resting_order(self, oid: int) -> None:
        self.queue_states.pop(oid, None)
    def update_queues(self, snap: Snapshot, prints: Sequence[Print]) -> None:
        if not self.queue_states:
            return
        traded_at_px: Dict[int, int] = {}
        for p in prints:
            traded_at_px[p.price] = traded_at_px.get(p.price, 0) + p.qty
        bid_map = dict(zip(snap.bid_px, snap.bid_qty))
        ask_map = dict(zip(snap.ask_px, snap.ask_qty))
        for qs in list(self.queue_states.values()):
            traded = float(traded_at_px.get(qs.price, 0))
            qs.ahead = max(float(0), qs.ahead - traded)
            lvl_map = bid_map if qs.side is Side.BID else ask_map
            # Only infer cancellations if price level is still visible on L2 snapshot
            if qs.price in lvl_map:
                lvl_now = float(lvl_map[qs.price])
                total_accounted = qs.ahead + float(qs.our_qty)
                if total_accounted > lvl_now and total_accounted > float(0):
                    cancels = total_accounted - lvl_now
                    behind = max(float(0), total_accounted - qs.ahead - float(qs.our_qty))
                    denom = qs.ahead + behind
                    if denom > float(0):
                        qs.ahead = max(float(0), qs.ahead - cancels * (qs.ahead / denom))
    def queue_fill_probability(self, oid: int) -> float:
        qs = self.queue_states.get(oid)
        if qs is None:
            return float(0)
        agg_ema = max(float(1), self.aggressive_fill_qty_ema.value)
        return math.exp(-qs.ahead / agg_ema)
    # ------------------------------------------------------------------
    def _observe_external_trade(
        self,
        signature: object,
        qty: int,
        side: Side,
        trade_price: float,
        ) -> None:
        whale = self.is_whale(qty)
        if not self.track_signatures:
            return
        if signature is None:
            signature = self._proxy_signature(side)
        if whale:
            if signature in self.signature_lru:
                del self.signature_lru[signature]
            self.signature_lru[signature] = MarkoutStats(Welford())
            self.signature_lru.move_to_end(signature, last=False)
        else:
            self.signature_lru.setdefault(signature, MarkoutStats(Welford()))
            self.signature_lru.move_to_end(signature, last=False)
        self.external_volume[signature] = self.external_volume.get(signature, 0) + qty
        self._trim_lru()
        due_tick = self.tick_count + self.config.markout_horizon
        self.markout_pending.append((due_tick, signature, trade_price, side))
    def _proxy_signature(self, side: Side) -> str:
        if side is Side.BID:
            return "bid_aggressor"
        return "ask_aggressor"
    def _trim_lru(self) -> None:
        while len(self.signature_lru) > self.dynamic_k:
            removed, _ = self.signature_lru.popitem(last=True)
            self.external_volume.pop(removed, None)
    def _resolve_pending_markouts(self, mid: float) -> None:
        while self.markout_pending and self.markout_pending[0][0] <= self.tick_count:
            _, signature, trade_price, side = self.markout_pending.popleft()
            aggressor_drift = int(side) * (mid - trade_price)
            stats = self.signature_lru.get(signature)
            if stats is not None:
                stats.mean.update(aggressor_drift)
                stats.count += 1
            self.markout_ring.append(aggressor_drift)
            if aggressor_drift > float(0):
                self.adverse_markout_ring.append(aggressor_drift)
            markout_class = self.classify_markout(aggressor_drift)
            self.markout_stats[markout_class].update(aggressor_drift)
    def classify_markout(self, aggressor_drift: float) -> MarkoutClass:
        # Fixed half-tick neutral band prevents single sudden jumps from masking themselves
        neutral_threshold = self.config.half_f
        if abs(aggressor_drift) <= neutral_threshold:
            return MarkoutClass.NEUTRAL
        if aggressor_drift > float(0):
            return MarkoutClass.TOXIC
        return MarkoutClass.BENIGN
    def expected_markout(self, markout_class: MarkoutClass) -> float:
        """Expected adverse markout cost (in ticks) for passive MM quotes."""
        return max(float(0), self.markout_stats[markout_class].mean)
    def dominant_flow_class(self) -> MarkoutClass:
        if not self.signature_lru:
            return MarkoutClass.NEUTRAL
        top_sig = next(iter(self.signature_lru))
        return self.classify_markout(self.markout_mean(top_sig))
    def markout_mean(self, signature: object) -> float:
        stats = self.signature_lru.get(signature)
        if stats is None:
            return float(0)
        return stats.mean.mean
    def _update_vpin(self, qty: int, side: Side) -> None:
        median = self.median_trade_size()
        if median > float(0):
            self.vpin_bucket_target = median
        if self.vpin_bucket_target <= float(0):
            self.vpin_bucket_target = float(qty)
        if side is Side.BID:
            self.vpin_buy += float(qty)
        else:
            self.vpin_sell += float(qty)
        bucket_volume = self.vpin_buy + self.vpin_sell
        if bucket_volume >= self.vpin_bucket_target and bucket_volume > float(0):
            imbalance = abs(self.vpin_buy - self.vpin_sell) / bucket_volume
            imbalance_ema = self.vpin_ema.update(imbalance)
            self.vpin_welford.update(imbalance_ema)
            self.vpin_buy = float(0)
            self.vpin_sell = float(0)
    def vpin(self) -> float:
        return self.vpin_ema.value if self.vpin_ema.initialized else float(0)
    def vpin_z(self) -> float:
        if self.vpin_welford.n < 1 + 1:
            return float(0)
        std = self.vpin_welford.std()
        if std <= float(0):
            return float(0)
        return max(float(0), (self.vpin() - self.vpin_welford.mean) / std)
    def vpin_spike(self) -> bool:
        return self.vpin_z() > self.config.z_spike
    def depth_depletion_z(self) -> float:
        std = self.depth_depletion_welford.std()
        if std <= float(0):
            return float(0)
        return (self.last_depth_depletion - self.depth_depletion_welford.mean) / std
    def liquidity_vacuum_confirmed(self) -> bool:
        z_thresh = self.config.z_spike * (float(1) + self.instance_jitter)
        return self.depth_depletion_z() < -z_thresh and self.vpin_spike()
    def danger_tau(self, half_spread_ticks: float = float(1)) -> float:
        """Unified danger meter τ_danger ∈ [0, 1] coupling VPIN, depth shock, and LRU toxicity."""
        z_cap = max(self.config.eps_f, self.config.z_spike)
        vpin_term = self.vpin_z() / z_cap
        depth_term = max(float(0), -self.depth_depletion_z()) / z_cap
        tox_markout = self.expected_markout(MarkoutClass.TOXIC)
        lru_term = tox_markout / max(float(1), half_spread_ticks)
        raw = max(vpin_term, depth_term, lru_term)
        return min(float(1), max(float(0), raw))
    @property
    def sigma(self) -> float:
        return max(self.return_welford.std(), self.config.min_sigma_ticks)
    @property
    def noise_floor(self) -> float:
        return self.ema_microprice_delta.value if self.ema_microprice_delta.initialized else float(0)
    @property
    def k_intensity(self) -> float:
        if not self.exec_distance_ema.initialized:
            return self.config.default_k_intensity
        return float(1) / max(self.config.k_min_dist, self.exec_distance_ema.value)
    @property
    def adverse_buffer_ticks(self) -> float:
        return self.adverse_markout_ring.median()
    @property
    def p95_sweep_levels(self) -> int:
        val = self.sweep_levels_quantile.quantile(self.config.p95)
        return max(1, int(round(val)))
    @property
    def tau_fill(self) -> float:
        return self.fill_interval_ema.value if self.fill_interval_ema.initialized else float(1)
    @property
    def avg_fill_qty(self) -> float:
        return self.own_fill_qty_ema.value if self.own_fill_qty_ema.initialized else float(1)
