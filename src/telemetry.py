"""Lock-free deque telemetry ring with an asynchronous numeric tuple sink."""
from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Deque, Optional, Tuple

from src.agent.config import Config


TelemetryRow = Tuple[int, int, int, int, float, str]


class TelemetryRing:
    """Raw numeric telemetry ring; no simulator state or hot-path I/O."""

    def __init__(
        self,
        capacity: Optional[int] = None,
        sink: Optional[Callable[[TelemetryRow], None]] = None,
    ) -> None:
        if capacity is None:
            capacity = Config().ring_capacity
        if capacity < 1:
            raise ValueError("telemetry capacity must be positive")
        self._rows: Deque[TelemetryRow] = deque(maxlen=capacity)
        self._sink = sink
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(
            target=self._run,
            name="yubi-telemetry",
            daemon=True,
        )
        self._thread.start()

    def record(
        self,
        tick: int,
        bid: int,
        ask: int,
        inv: int,
        mtm_pnl: float,
        mode: str,
    ) -> None:
        self._rows.append((tick, bid, ask, inv, mtm_pnl, mode))
        self._wake.set()

    def snapshot(self) -> Tuple[TelemetryRow, ...]:
        return tuple(self._rows)

    def flush(self) -> int:
        if self._sink is None:
            return 0
        count = 0
        while self._rows:
            try:
                row = self._rows.popleft()
            except IndexError:
                break
            self._sink(row)
            count += 1
        return count

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join()

    def stop(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self._rows)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            self._wake.clear()
            self.flush()
