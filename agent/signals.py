"""CP4 streaming market signals.

Every output is deterministic and this module never performs I/O.
"""
from __future__ import annotations

import math
from collections import OrderedDict, deque
from dataclasses import dataclass
from enum import Enum, auto
from typing import Deque, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from agent.config import Config
from engine.types import Print, Side, Snapshot


class MarkoutClass(Enum):
    BENIGN = auto()
    NEUTRAL = auto()
    TOXIC = auto()


class Welford:
    """Unweighted streaming mean and sample variance."""

    __slots__ = ("n", "mean", "m2")

    def __init__(self) -> None:
        self.n: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0

    def update(self, value: float) -> None:
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)

    def std(self) -> float:
        if self.n < 1 + 1:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / (self.n - 1)))


class EMA:
    __slots__ = ("alpha", "value", "initialized")

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("EMA alpha must be in (0, 1]")
        self.alpha = alpha
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> float:
        if not self.initialized:
            self.value = value
            self.initialized = True
        else:
            self.value = (self.alpha * value) + ((1.0 - self.alpha) * self.value)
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
            return 0.0
        ordered = sorted(self.values)
        count = len(ordered)
        if count % (1 + 1) == 0:
            middle = count // (1 + 1)
            return (ordered[middle - 1] + ordered[middle]) / (1.0 + 1.0)
        return ordered[count // (1 + 1)]


@dataclass(slots=True)
class MarkoutStats:
    mean: Welford
    count: int = 0


class StreamingQuantile:
    """Fixed-size histogram approximation suitable for quantiles in the hot path."""

    __slots__ = ("capacity", "bucket_count", "minimum", "maximum", "counts", "total")

    def __init__(
        self,
        capacity: Optional[int] = None,
        bucket_count: Optional[int] = None,
    ) -> None:
        defaults = Config()
        if capacity is None:
            capacity = defaults.ring_capacity
        if bucket_count is None:
            bucket_count = defaults.histogram_buckets
        if capacity < 1 or bucket_count < 1:
            raise ValueError("quantile dimensions must be positive")
        self.capacity = capacity
        self.bucket_count = bucket_count
        self.minimum: Optional[float] = None
        self.maximum: Optional[float] = None
        self.counts: np.ndarray = np.zeros(bucket_count, dtype=np.float64)
        self.total = 0

    def update(self, value: float) -> None:
        finite = float(value)
        if not math.isfinite(finite):
            return
        if self.minimum is None or finite < self.minimum:
            self.minimum = finite
        if self.maximum is None or finite > self.maximum:
            self.maximum = finite
        if self.total >= self.capacity:
            self._rescale()
        if self.minimum == self.maximum:
            index = 0
        else:
            index = int((finite - self.minimum) / (self.maximum - self.minimum)
                        * (self.bucket_count - 1))
            index = min(self.bucket_count - 1, max(0, index))
        self.counts[index] += 1.0
        self.total += 1

    def _rescale(self) -> None:
        self.counts.fill(0.0)
        self.total = 0

    def quantile(self, fraction: float) -> float:
        if self.minimum is None or self.maximum is None or self.total < 1:
            return 0.0
        target = fraction * self.total
        cumulative = 0.0
        for index in range(self.bucket_count):
            cumulative += self.counts[index]
            if cumulative >= target:
                if self.minimum == self.maximum:
                    return self.minimum
                return self.minimum + (
                    index / (self.bucket_count - 1)
                ) * (self.maximum - self.minimum)
        return self.maximum


@dataclass(frozen=True, slots=True)
class TradeObservation:
    signature: object
    qty: int
    aggressor_side: Side
    mid: float
    external: bool


class SignalEngine:
    """Streaming CP4 signal aggregator."""

    def __init__(
        self,
        owner_id: int = 0,
        config: Optional[Config] = None,
        track_signatures: bool = True,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        del rng
        self.owner_id = owner_id
        self.config = config or Config()
        self.track_signatures = track_signatures
        self.tick_count = 0
        self.warmup_complete = False
        self.bid_depth_quantile = StreamingQuantile(self.config.warmup)
        self.ask_depth_quantile = StreamingQuantile(self.config.warmup)
        self.trade_sizes = Welford()
        self.external_trade_ring = FixedRing(self.config.ring_capacity)
        self.self_impact_ring = FixedRing(self.config.ring_capacity)
        self.mid_welford = Welford()
        self.pnl_welford = Welford()
        self.ema_microprice_delta = EMA(self.config.ema_alpha)
        self.external_volume: Dict[object, int] = {}
        self.signature_lru: OrderedDict[object, MarkoutStats] = OrderedDict()
        self.markout_pending: Deque[Tuple[int, object, float, Side]] = deque()
        self.markout_ring = FixedRing(self.config.ring_capacity)
        self.markout_stats: Dict[MarkoutClass, Welford] = {
            MarkoutClass.BENIGN: Welford(),
            MarkoutClass.NEUTRAL: Welford(),
            MarkoutClass.TOXIC: Welford(),
        }
        self.vpin_bucket_target = 0.0
        self.vpin_buy = 0.0
        self.vpin_sell = 0.0
        self.vpin_ema = EMA(self.config.ema_alpha)
        self.vpin_welford = Welford()
        self.last_mid: Optional[float] = None
        self.last_microprice: Optional[float] = None

    @property
    def warmup(self) -> bool:
        return not self.warmup_complete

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
        finite = float(mid)
        self.mid_welford.update(finite)
        if self.last_mid is not None:
            self.pnl_welford.update(finite - self.last_mid)
        self.last_mid = finite
        return finite

    def winsorized_microprice(self, snapshot: Snapshot) -> Optional[float]:
        if not snapshot.bid_px and not snapshot.ask_px:
            return None
        bid_px = snapshot.bid_px[0] if snapshot.bid_px else None
        ask_px = snapshot.ask_px[0] if snapshot.ask_px else None
        bid_qty = float(snapshot.bid_qty[0]) if snapshot.bid_qty else 0.0
        ask_qty = float(snapshot.ask_qty[0]) if snapshot.ask_qty else 0.0
        if bid_qty > 0.0:
            self.bid_depth_quantile.update(bid_qty)
        if ask_qty > 0.0:
            self.ask_depth_quantile.update(ask_qty)
        bid_cap = self.bid_depth_quantile.quantile(self.config.p90)
        ask_cap = self.ask_depth_quantile.quantile(self.config.p90)
        capped_bid_qty = min(bid_qty, bid_cap) if bid_cap > 0.0 else bid_qty
        capped_ask_qty = min(ask_qty, ask_cap) if ask_cap > 0.0 else ask_qty
        if bid_px is not None and ask_px is not None:
            total = capped_bid_qty + capped_ask_qty
            if total > 0.0:
                microprice = (
                    bid_px * capped_ask_qty + ask_px * capped_bid_qty
                ) / total
            else:
                microprice = float(bid_px + ask_px) / (1.0 + 1.0)
        elif bid_px is not None:
            microprice = float(bid_px)
        else:
            microprice = float(ask_px if ask_px is not None else 0)
        if self.last_microprice is not None:
            self.ema_microprice_delta.update(abs(microprice - self.last_microprice))
        self.last_microprice = microprice
        return microprice

    def process_snapshot(self, snapshot: Snapshot) -> Optional[float]:
        microprice = self.winsorized_microprice(snapshot)
        if snapshot.bid_px and snapshot.ask_px:
            self.update_mid(
                float(snapshot.bid_px[0] + snapshot.ask_px[0]) / (1.0 + 1.0)
            )
        self.tick_count = snapshot.tick + 1
        if self.tick_count >= self.config.warmup:
            self.warmup_complete = True
        self._resolve_pending_markouts(self.current_mid())
        return microprice

    def current_mid(self) -> float:
        if self.last_mid is None:
            return 0.0
        return self.last_mid

    def is_whale(self, qty: int) -> bool:
        if self.trade_sizes.n < 1 + 1:
            return False
        std = self.trade_sizes.std()
        if std <= 0.0:
            return False
        z_score = (float(qty) - self.trade_sizes.mean) / std
        return z_score > self.config.z_whale

    def median_trade_size(self) -> float:
        if self.external_trade_ring.values:
            return self.external_trade_ring.median()
        return 0.0

    def process_print(
        self,
        trade: Print,
        signature: Optional[object] = None,
    ) -> bool:
        """Process one external public print.

        Returns True if admitted to signature tracking. IDs 0 are external-pipeline
        markers and are dropped. Agent-owned trades go only to the self-impact buffer.
        """
        if trade.buyer_id == 0 or trade.seller_id == 0:
            return False
        if trade.buyer_id == self.owner_id or trade.seller_id == self.owner_id:
            self.self_impact_ring.append(float(trade.qty))
            return False
        self.trade_sizes.update(float(trade.qty))
        median = self.median_trade_size()
        if median > 0.0 and float(trade.qty) <= median:
            return False
        self.external_trade_ring.append(float(trade.qty))
        side = trade.aggressor_side
        self._observe_external_trade(signature, trade.qty, side, float(trade.price))
        self._update_vpin(trade.qty, side)
        return True

    def process_trade(
        self,
        print_: Print,
        signature: Optional[object] = None,
    ) -> bool:
        if not self.track_signatures:
            signature = None
        if print_.buyer_id == 0 or print_.seller_id == 0:
            return False
        if print_.buyer_id == self.owner_id or print_.seller_id == self.owner_id:
            self.self_impact_ring.append(float(print_.qty))
            return False
        if not self.track_signatures:
            signature = None
        return self.process_print(print_, signature=signature)

    def process_prints(self, prints: Iterable[Print]) -> int:
        admitted = 0
        for print_ in prints:
            if self.process_print(print_):
                admitted += 1
        return admitted

    def on_tick(
        self,
        snapshot: Snapshot,
        public_prints: Sequence[Print],
    ) -> Optional[float]:
        microprice = self.process_snapshot(snapshot)
        self.process_prints(public_prints)
        return microprice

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
            self.signature_lru.move_to_end(signature, last=True)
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
            signed_markout = int(side) * (mid - trade_price)
            stats = self.signature_lru.get(signature)
            if stats is not None:
                stats.mean.update(signed_markout)
                stats.count += 1
            self.markout_ring.append(signed_markout)
            markout_class = self.classify_markout(signed_markout)
            self.markout_stats[markout_class].update(signed_markout)

    def classify_markout(self, signed_markout: float) -> MarkoutClass:
        neutral_threshold = abs(self.markout_ring.median())
        if abs(signed_markout) <= neutral_threshold:
            return MarkoutClass.NEUTRAL
        if signed_markout > 0.0:
            return MarkoutClass.BENIGN
        return MarkoutClass.TOXIC

    def expected_markout(self, markout_class: MarkoutClass) -> float:
        stats = self.markout_stats[markout_class]
        return stats.mean

    def markout_mean(self, signature: object) -> float:
        stats = self.signature_lru.get(signature)
        if stats is None:
            return 0.0
        return stats.mean.mean

    def _update_vpin(self, qty: int, side: Side) -> None:
        median = self.median_trade_size()
        if median > 0.0:
            self.vpin_bucket_target = median
        if self.vpin_bucket_target <= 0.0:
            self.vpin_bucket_target = float(qty)
        if side is Side.BID:
            self.vpin_buy += qty
        else:
            self.vpin_sell += qty
        bucket_volume = self.vpin_buy + self.vpin_sell
        if bucket_volume + 1.0 >= self.vpin_bucket_target:
            imbalance = abs(self.vpin_buy - self.vpin_sell) / max(
                self.vpin_bucket_target, 1.0
            )
            imbalance_ema = self.vpin_ema.update(imbalance)
            self.vpin_welford.update(imbalance_ema)
            self.vpin_buy = 0.0
            self.vpin_sell = 0.0

    def vpin(self) -> float:
        return self.vpin_ema.value if self.vpin_ema.initialized else 0.0

    def vpin_spike(self) -> bool:
        if self.vpin_welford.n < 1 + 1:
            return False
        mu = self.vpin_welford.mean
        sigma = self.vpin_welford.std()
        return self.vpin() > mu + self.config.z_spike * sigma

    def rolling_sigma(self) -> float:
        return self.mid_welford.std()

    @property
    def sigma(self) -> float:
        return self.rolling_sigma()

