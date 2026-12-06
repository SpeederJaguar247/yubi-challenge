import numpy as np

from src.agent.config import Config
from src.agent.signals import SignalEngine
from src.engine.types import Snapshot


def test_mid_return_outlier_is_clipped_but_raw_pnl_return_is_kept() -> None:
    config = Config(warmup=1)
    signals = SignalEngine(
        config=config,
        track_signatures=False,
        rng=np.random.default_rng(0),
    )

    for mid in (100.0, 100.0, 100.0, 100.0):
        signals.update_mid(mid)
    signals.update_mid(200.0)

    assert signals.return_welford.n == config.k_min + 1
    assert signals.sigma < 0.01
    assert signals.pnl_welford.std() > 1.0


def test_persistent_abnormal_spread_releases_mid_after_markout_horizon() -> None:
    config = Config(warmup=1)
    signals = SignalEngine(
        config=config,
        track_signatures=False,
        rng=np.random.default_rng(0),
    )
    signals.process_snapshot(Snapshot(0, (99,), (1,), (101,), (1,)))

    for tick in range(1, config.markout_horizon + 1):
        signals.process_snapshot(
            Snapshot(tick, (195,), (1,), (205,), (1,))
        )
        assert signals.last_mid == 100.0

    signals.process_snapshot(
        Snapshot(config.markout_horizon + 1, (195,), (1,), (205,), (1,))
    )
    assert signals.last_mid == 200.0
