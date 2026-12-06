"""CP4 telemetry tests."""
from __future__ import annotations

from src.telemetry import TelemetryRing


def test_ring_stores_raw_rows_and_caps() -> None:
    telemetry = TelemetryRing(capacity=2)
    telemetry.record(1, 99, 101, 0, 0.0, "warmup")
    telemetry.record(2, 98, 102, -1, -3.5, "harvester")
    telemetry.record(3, 97, 103, 1, 4.5, "counter")
    rows = telemetry.snapshot()
    assert len(rows) == 2
    assert rows[0] == (2, 98, 102, -1, -3.5, "harvester")
    assert rows[1] == (3, 97, 103, 1, 4.5, "counter")
    telemetry.close()


def test_async_sink_flushes_numeric_rows() -> None:
    flushed = []
    telemetry = TelemetryRing(capacity=8, sink=lambda row: flushed.append(row))
    telemetry.record(4, 100, 102, 0, 1.25, "harvester")
    assert telemetry.flush() == 1
    assert flushed == [(4, 100, 102, 0, 1.25, "harvester")]
    telemetry.close()
